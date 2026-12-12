"""Score measurement-only holdouts and retain the provenance of each reference label."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.proportion import proportion_confint
from threadpoolctl import threadpool_limits

from cpu_events import OUTPUT
from narrative.annotation_validation import chunk_representations
from narrative.economic_taxonomy import LABELS
from narrative.local_annotation import QA_LABELS


QUALIFIED_TARGETS = ("is_ai", "is_ai_question", "substantive_evidence")
# Fixed before inspecting holdout results. This is a promotion screen, not a claim of power.
GATES = {"min_positive": 12, "min_negative": 12, "precision": .80, "recall": .75}
PRIMARY = "text_tfidf"


def text_model():
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1,
                                        token_pattern=r"(?u)\b\w[\w-]+\b"),
                         LogisticRegression(C=2, max_iter=1000, class_weight="balanced", random_state=42))


def model_text(frame, kind):
    if kind == "sentence":
        return frame.text
    return "[QUESTION] " + frame.question.fillna("") + " [ANSWER] " + frame.answer.fillna("")


def label_mask(frame, field, split, provenance):
    present = frame[field].notna() & frame.annotation_split.eq(split)
    if provenance == "human":
        present &= frame[f"{field}_source"].str.startswith("human")
    if field in ("answer_quality", "substantive_evidence"):
        present &= frame.is_ai_question.eq("yes")
    return present


def baseline_sentence(frame, source):
    cols = ["example_id", *[f"rule_{key}" for key in LABELS]]
    rules = pd.read_parquet(source / "ai_candidates.parquet", columns=cols).set_index(
        "example_id", verify_integrity=True).reindex(frame.example_id)
    return {
        "keyword": {"is_ai": np.where(frame.keyword, "yes", "no")},
        "keyword_or_bge_retrieval": {"is_ai": np.where(frame.sampling_stratum.ne("background"), "yes", "no")},
        "rules": {key: rules[f"rule_{key}"].fillna("no" if choices == ("yes", "no") else "none").to_numpy()
                  for key, choices in LABELS.items()},
    }


def reference_counts(frame, field, mask, partial, prediction=None):
    n = int(mask.sum())
    base = {"n": n, "in_frame": int(partial.sum()), "coverage": n / max(1, partial.sum()),
            "human_n": int((mask & frame[f"{field}_source"].str.startswith("human")).sum())}
    if not n or prediction is None:
        return base
    actual = frame.loc[mask, field].to_numpy()
    estimate = prediction[mask]
    levels = sorted(set(actual) | set(estimate))
    out = {**base, "label_classes": len(levels),
           "macro_f1": f1_score(actual, estimate, average="macro", labels=levels, zero_division=0),
           "macro_precision": precision_score(actual, estimate, average="macro", labels=levels, zero_division=0),
           "macro_recall": recall_score(actual, estimate, average="macro", labels=levels, zero_division=0)}
    if field in {*QUALIFIED_TARGETS, "opportunity", "adoption", "risk"}:
        real, pred = actual == "yes", estimate == "yes"
        tp = int((real & pred).sum())
        for metric, total in (("positive_precision", int(pred.sum())), ("positive_recall", int(real.sum()))):
            value = tp / total if total else np.nan
            interval = proportion_confint(tp, total, method="wilson") if total else (np.nan, np.nan)
            out.update({metric: value, f"{metric}_low": interval[0], f"{metric}_high": interval[1]})
        out.update(actual_positive=int(real.sum()), actual_negative=n - int(real.sum()), predicted_positive=int(pred.sum()))
        if "sampling_weight" in frame:
            weights = frame.loc[mask, "sampling_weight"].to_numpy()
            out["weighted_precision"] = precision_score(real, pred, sample_weight=weights, zero_division=0)
            out["weighted_recall"] = recall_score(real, pred, sample_weight=weights, zero_division=0)
    return out


def prepare_models(frame, kind, taxonomy, source, rebuild):
    texts = model_text(frame, kind)
    if kind == "sentence":
        design = chunk_representations(frame, rebuild)
        baselines = baseline_sentence(frame, source)
    else:
        design = {}
        baselines = {"qa_rules": {
            "is_ai_question": np.full(len(frame), "yes"),
            "substantive_evidence": np.where(frame.verified_proxy.eq(1), "yes", "no"),
            "answer_quality": frame.quality_proxy.map({"no_recorded_reply": "no_recorded_reply",
                                                      "explicit_deferral": "evasive",
                                                      "partial_explicit_deferral": "partial"}).fillna("unclear").to_numpy(),
        }}
    outputs = {method: values.copy() for method, values in baselines.items()}
    outputs[PRIMARY] = {}
    for name in design:
        outputs[name] = {}
    for field in taxonomy:
        subset = label_mask(frame, field, "development", "mixed")
        truth = frame.loc[subset, field]
        if truth.nunique() < 2:
            continue
        outputs[PRIMARY][field] = text_model().fit(texts[subset], truth).predict(texts)
        if kind == "sentence" and field == "is_ai":
            outputs[PRIMARY][field][frame.sampling_stratum.eq("background")] = "no"
        for name, vectors in design.items():
            clf = make_pipeline(StandardScaler(),
                                LogisticRegression(C=1, max_iter=1000, class_weight="balanced", random_state=42))
            outputs[name][field] = clf.fit(vectors[subset], truth).predict(vectors)
    return outputs


def evaluate(root, source, rebuild):
    rows = []
    gates = []
    for kind, taxonomy, key in (("sentence", LABELS, "example_id"), ("qa", QA_LABELS, "pair_id")):
        frame = pd.read_parquet(root / f"{kind}_reference.parquet")
        dev = frame.annotation_split.eq("development")
        test = frame.annotation_split.eq("holdout")
        if set(frame.issuer_id[dev]) & set(frame.issuer_id[test]):
            raise ValueError(f"Issuers overlap across {kind} splits")
        predictions = prepare_models(frame, kind, taxonomy, source, rebuild)
        for field in taxonomy:
            scores = predictions.get(PRIMARY, {}).get(field)
            subsets = [("overall", test)]
            if field not in ("is_ai", "is_ai_question") and kind == "sentence":
                subsets.append(("ai_target", test & frame.is_ai.eq("yes")))
            if kind == "sentence":
                subsets.extend((str(value), test & frame.sampling_stratum.eq(value))
                               for value in frame.sampling_stratum.unique())
                for key, grouping in (("year", frame.date.dt.year), ("sector", frame.sector),
                                      ("role", frame.role), ("length_band", pd.cut(frame.word_count, [0, 15, 30, np.inf]))):
                    subsets.extend((f"{key}/{value}", test & grouping.eq(value)) for value in grouping.dropna().unique())

            for provenance in ("mixed", "human", "human_independent_audit"):
                mask = label_mask(frame, field, "holdout", "human" if provenance.startswith("human") else "mixed")
                if provenance == "human_independent_audit":
                    mask &= frame.independent_human_audit
                for cohort, partial in subsets:
                    for method, estimates in predictions.items():
                        pred = estimates.get(field)
                        if pred is None:
                            continue
                        rows.append({"kind": kind, "field": field, "method": method, "provenance": provenance,
                                     "cohort": cohort,
                                     **reference_counts(frame, field, mask & partial, partial, pred)})
                if field not in QUALIFIED_TARGETS or provenance != "human_independent_audit":
                    continue
                result = reference_counts(frame, field, mask, test, scores)
                audit = test & frame.independent_human_audit
                eligible = audit & (frame.is_ai_question.eq("yes") if field == "substantive_evidence" else True)
                ai_status_covered = (frame.loc[audit, "is_ai_question_source"].str.startswith("human").all()
                                     if field == "substantive_evidence" else True)
                complete = int(mask.sum()) == int(eligible.sum()) and eligible.any() and ai_status_covered
                passed = (complete and result.get("actual_positive", 0) >= GATES["min_positive"]
                          and result.get("actual_negative", 0) >= GATES["min_negative"]
                          and result.get("positive_precision", 0) >= GATES["precision"]
                          and result.get("positive_recall", 0) >= GATES["recall"])
                gates.append({"field": field, "method": PRIMARY, "passed": bool(passed),
                              "eligible_holdout": int(eligible.sum()), "human_labeled": int(mask.sum()),
                              "reason": "passed" if passed else (
                                  "holdout_human_reference_incomplete" if not complete else "threshold_or_support")})
    out = pd.DataFrame(rows)
    out.to_csv(root / "holdout_metrics.csv", index=False)
    fingerprints = {}
    for kind in ("sentence", "qa"):
        with (root / f"{kind}_reference.parquet").open("rb") as file:
            fingerprints[kind] = file_digest(file, "sha256").hexdigest()
    receipt = {"thresholds": GATES, "decisions": gates, "reference_sha256": fingerprints}
    (root / "measurement_gate.json").write_text(json.dumps(receipt, indent=2) + "\n")
    view = out.loc[out.field.isin(QUALIFIED_TARGETS) & out.cohort.eq("overall") & out.n.gt(0),
                   ["kind", "field", "method", "provenance", "n", "coverage", "macro_f1",
                    "positive_precision", "positive_recall"]]
    print(view.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT / "annotation-review")
    parser.add_argument("--source", type=Path, default=OUTPUT / "semantic-diagnostics")
    parser.add_argument("--rebuild", type=Path, default=OUTPUT / "rebuild")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        evaluate(args.output, args.source, args.rebuild)
