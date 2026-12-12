"""Evaluate independent labels and learned probes on issuer-disjoint later calls."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import sparse_encode
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from cpu_events import GPU, OUTPUT
from narrative.economic_taxonomy import LABELS
from rebuild_common import legacy


QA_LABELS = {"answer_quality": ("direct", "partial", "evasive", "no_recorded_reply", "unclear"),
             "substantive_evidence": ("yes", "no")}


def load_labels(path, index, labels=LABELS, key="example_id"):
    frame = pd.read_json(path, lines=True) if path.suffix == ".jsonl" else pd.read_csv(path)
    if not {key, *labels}.issubset(frame):
        raise ValueError(f"{path} must include {key} and every label")
    frame = frame.set_index(key, verify_integrity=True)
    if not frame.index.symmetric_difference(index).empty:
        raise ValueError(f"{path} must contain exactly one label row per review ID")
    for name, choices in labels.items():
        if not frame[name].isin(choices).all():
            raise ValueError(f"Incomplete or invalid {name} labels in {path}; use {choices}")
    frame = frame.loc[index, list(labels)]
    if "is_ai" in frame:
        unrelated = frame.is_ai.eq("no")
        for name in labels:
            if name == "is_ai":
                continue
            expected = "no" if labels[name] == ("yes", "no") else "none"
            if (frame.loc[unrelated, name] != expected).any() or (
                    labels[name][-1] == "none" and frame.loc[~unrelated, name].eq("none").any()):
                raise ValueError(f"Inconsistent AI applicability for {name} in {path}")
    return frame


def chunk_representations(index, rebuild):
    vectors = np.empty((len(index), 768), dtype=np.float32)
    for shard, positions in index.groupby("chunk_shard").indices.items():
        with np.load(GPU / shard, allow_pickle=False) as data:
            chunk_rows = index.chunk_row.iloc[positions].to_numpy()
            owners = data["chunk_section_index"][chunk_rows] // 2
            if not np.array_equal(data["event_id"][owners], index.event_id.iloc[positions]):
                raise ValueError("Annotation mapping does not match GPU chunk owner")
            vectors[positions] = data["chunk_vectors"][chunk_rows]
    with np.load(rebuild / "narrative_dictionary.npz", allow_pickle=False) as states:
        b3 = sparse_encode(vectors - states["b3_center"], states["b3_dictionary"],
                           algorithm="lasso_cd", alpha=.1, max_iter=200)
        reduced = (vectors - states["B5_center"]) @ states["B5_pca"].T / states["B5_scale"]
        b5 = legacy("04_sparse_narrative_sae").TopK.select(
            reduced @ states["B5_encoder"] + states["B5_bias"], 8)
    return {"BGE_logistic": vectors, "B3_logistic": b3, "B5_logistic": b5}


def agreement(a, b, keys, labels):
    rows = []
    for key in keys:
        observed = a[key] == b[key]
        kappa = cohen_kappa_score(a[key], b[key], labels=labels[key]) if pd.concat(
            [a[key], b[key]]).nunique() > 1 else np.nan
        rows.append({"label": key, "n": len(a), "agreement": observed.mean(), "kappa": kappa})
    return pd.DataFrame(rows)


def qa_annotation(output):
    pairs = pd.read_parquet(output / "qa_pairs.parquet")
    pairs["pair_id"] = pairs.event_id + "/" + pairs.question_turn.astype(str)
    columns = ["pair_id", "question", "answer"]
    design = pairs.sample(n=min(100, len(pairs)), random_state=20261209).set_index("pair_id")
    design.to_parquet(output / "qa_annotation_index.parquet")
    for name in ("qa_annotator_a", "qa_annotator_b", "qa_adjudicated"):
        design.reset_index()[columns].assign(**{key: "" for key in QA_LABELS}).to_csv(
            output / f"{name}.csv", index=False)


def evaluate(output, rebuild, first, second, gold, llm):
    index = pd.read_parquet(output / "annotation_index.parquet").set_index("example_id", verify_integrity=True)
    a, b, y = [load_labels(path, index.index) for path in (first, second, gold)]
    train = index.annotation_split.eq("development")
    test = index.annotation_split.eq("holdout")
    if set(index.loc[train, "issuer_id"]) & set(index.loc[test, "issuer_id"]):
        raise ValueError("Annotation issuers overlap across development and holdout")
    agreement(a, b, LABELS, LABELS).to_csv(output / "annotation_agreement.csv", index=False)
    rules = pd.read_parquet(output / "ai_candidates.parquet", columns=["example_id", *(
        f"rule_{key}" for key in LABELS)]).set_index("example_id").reindex(index.index)
    predictions = {
        "keyword": rules.rule_is_ai.fillna("no").to_frame("is_ai"),
        "keyword_or_semantic": index.sampling_stratum.ne("background").map(
            {True: "yes", False: "no"}).to_frame("is_ai"),
        "rules": pd.DataFrame({key: rules[f"rule_{key}"].fillna(
            "no" if choices == ("yes", "no") else "none") for key, choices in LABELS.items()}),
    }
    if llm:
        predictions["LLM"] = load_labels(llm, index.index)
    representations = chunk_representations(index, rebuild)
    for name, design in representations.items():
        columns = {}
        for key in LABELS:
            if y.loc[train, key].nunique() < 2:
                continue
            # Weights reflect retrieval strata; normalize them to have mean one.
            weights = index.sampling_weight[train]
            model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))
            model.fit(design[train], y.loc[train, key],
                      logisticregression__sample_weight=weights / weights.mean())
            columns[key] = model.predict(design[test])
        predictions[name] = pd.DataFrame(columns, index=index.index[test])
    strata = index.loc[test].assign(year=index.date[test].dt.year,
                                   length_band=pd.cut(index.word_count[test], [0, 15, 30, np.inf]))
    cohorts = [("overall", "all", strata)]
    for field in ("year", "sector", "length_band"):
        cohorts.extend((field, str(label), cohort) for label, cohort in strata.groupby(field, observed=True))
    scores = []
    for name, prediction in predictions.items():
        for kind, label, cohort in cohorts:
            for key in prediction:
                actual = y.loc[cohort.index, key]
                pred = prediction.loc[cohort.index, key]
                classes = sorted(set(actual) | set(pred))
                for weighting, w in (("unweighted", None), ("sampling", cohort.sampling_weight)):
                    values = {method: fn(actual, pred, labels=classes, average="macro",
                                         sample_weight=w, zero_division=0)
                              for method, fn in (("macro_f1", f1_score), ("macro_precision", precision_score),
                                                 ("macro_recall", recall_score))}
                    if LABELS[key] == ("yes", "no"):
                        values["positive_precision"] = precision_score(actual, pred, average="binary",
                                                                        pos_label="yes", sample_weight=w,
                                                                        zero_division=0)
                        values["positive_recall"] = recall_score(actual, pred, average="binary",
                                                                  pos_label="yes", sample_weight=w,
                                                                  zero_division=0)
                    scores.append({"method": name, "label": key, "slice": kind, "group": label, "n": len(cohort),
                                   "classes_observed": len(classes), "weighting": weighting, **values})
    pd.DataFrame(scores).to_csv(output / "measurement_ablation.csv", index=False)
    atoms = []
    for key in ("is_ai", "opportunity", "adoption", "risk"):
        truth = y.loc[test, key].eq("yes")
        for atom, column in enumerate(representations["B5_logistic"][test].T):
            rho = spearmanr(column, truth).statistic if np.ptp(column) and truth.nunique() > 1 else np.nan
            atoms.append({"label": key, "b5_atom": atom, "spearman_rho": rho, "n": len(truth)})
    pd.DataFrame(atoms).to_csv(output / "b5_atom_associations.csv", index=False)


def evaluate_qa(output, first, second, gold):
    design = pd.read_parquet(output / "qa_annotation_index.parquet")
    a, b, y = [load_labels(path, design.index, QA_LABELS, "pair_id") for path in (first, second, gold)]
    agreement(a, b, QA_LABELS, QA_LABELS).to_csv(output / "qa_annotation_agreement.csv", index=False)
    answers = [
        ("evidence", y.substantive_evidence.eq("yes"), design.verified_proxy.eq(1), np.ones(len(design), bool)),
        ("evasion", y.answer_quality.isin(["partial", "evasive"]), design.evasion_proxy.eq(1),
         y.answer_quality.isin(["direct", "partial", "evasive"])),
    ]
    rows = []
    for name, actual, forecast, mask in answers:
        rows.append({"proxy": name, "n": int(mask.sum()), "positives": int(actual[mask].sum()),
                     "precision": precision_score(actual[mask], forecast[mask], zero_division=0),
                     "recall": recall_score(actual[mask], forecast[mask], zero_division=0),
                     "f1": f1_score(actual[mask], forecast[mask], zero_division=0)})
    pd.DataFrame(rows).to_csv(output / "qa_annotation_metrics.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", type=Path, default=OUTPUT / "rebuild")
    parser.add_argument("--output", type=Path, default=OUTPUT / "semantic-diagnostics")
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--llm", type=Path)
    parser.add_argument("--qa", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if args.qa:
            if args.llm:
                parser.error("--llm is for sentence labels")
            evaluate_qa(args.output, args.first, args.second, args.gold)
        else:
            evaluate(args.output, args.rebuild, args.first, args.second, args.gold, args.llm)


if __name__ == "__main__":
    main()
