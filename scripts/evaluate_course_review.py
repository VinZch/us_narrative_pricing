"""Score human-adjudicated E1 records after independent review and development."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, cohen_kappa_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cpu_events import GPU
from experiments.course_measurement import NARROW
from experiments.narrative_measurement import FORM
from rebuild_common import OUT, SEED


def bge_blocks(frame):
    vectors = np.empty((len(frame), 768), dtype=np.float32)
    for shard, group in frame.groupby("chunk_shard"):
        with np.load(GPU / shard, allow_pickle=False) as z:
            vectors[group.index] = z["chunk_vectors"][group.chunk_row.to_numpy(dtype=int)]
    return vectors


def scores(train, test, y):
    tfidf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LogisticRegression())
    tfidf.fit(train.text, y)
    result = {"dictionary_sentence": test.text.str.contains(NARROW).astype(float).to_numpy(),
              "tfidf_sentence": tfidf.predict_proba(test.text)[:, 1]}
    a, b = bge_blocks(train), bge_blocks(test)
    with np.load(OUT / "narrative_dictionary.npz", allow_pickle=False) as enc:
        parameters = [enc["B5_" + name] for name in ("center", "pca", "scale", "encoder", "bias")]
    center, pca, scale, encoder, bias = parameters
    for method, x, z in [("bge_block", a, b), ("sae_block",
            FORM.TopK.select(((a - center) @ pca.T / scale) @ encoder + bias, 8),
            FORM.TopK.select(((b - center) @ pca.T / scale) @ encoder + bias, 8))]:
        model = make_pipeline(StandardScaler(), LogisticRegression()).fit(x, y)
        result[method] = model.predict_proba(z)[:, 1]
    return result


def metrics(y, s, weights):
    tp = weights[(s >= .5) & (y == 1)].sum()
    fp = weights[(s >= .5) & (y == 0)].sum()
    fn = weights[(s < .5) & (y == 1)].sum()
    p, r = tp / max(tp + fp, np.finfo(float).eps), tp / max(tp + fn, np.finfo(float).eps)
    return [p, r, 2 * p * r / max(p + r, np.finfo(float).eps), average_precision_score(y, s, sample_weight=weights)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review_dir", type=Path)
    parser.add_argument("--development", required=True, type=Path)
    parser.add_argument("--reviewer-a", required=True, type=Path)
    parser.add_argument("--reviewer-b", required=True, type=Path)
    parser.add_argument("--adjudication", type=Path, help="review_id, human_is_ai, quote_or_reason for discordant rows")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    folder = args.review_dir
    keys = pd.read_csv(folder / "internal_key.csv", dtype={"review_id": str, "issuer_id": str})
    y = "human_is_ai"
    labels = {}
    for method, file, reference in [("development", args.development, "development_20"),
                                    ("a", args.reviewer_a, "reviewer_a"), ("b", args.reviewer_b, "reviewer_b")]:
        entered = pd.read_csv(file, dtype={"review_id": str})[["review_id", y]]
        allowed = pd.read_csv(folder / (reference + ".csv"), dtype={"review_id": str})
        assert entered.review_id.is_unique and entered.review_id.isin(allowed.review_id).all()
        labels[method] = allowed.drop(columns=y).merge(entered, on="review_id", validate="one_to_one", how="left")
    overlap = labels["a"].merge(labels["b"][["review_id", y]], on="review_id", suffixes=("_a", "_b"))
    eligible = overlap[y + "_a"].isin(["yes", "no"]) & overlap[y + "_b"].isin(["yes", "no"])
    agreed = overlap.loc[eligible]
    assert not agreed.empty, "At least one usable independently repeated judgment is needed"
    aa, bb = agreed[y + "_a"], agreed[y + "_b"]
    args.output.mkdir(parents=True, exist_ok=True)
    matrix = confusion_matrix(aa, bb, labels=["no", "yes"])
    pd.DataFrame(matrix, index=["no", "yes"], columns=["no", "yes"]).to_csv(args.output / "agreement_matrix.csv")
    pd.Series({"reviewed_twice": len(overlap), "usable_twice": len(agreed), "agreement": (aa == bb).mean(),
               "cohen_kappa": cohen_kappa_score(aa, bb, labels=["no", "yes"])}).to_csv(args.output / "agreement.csv")
    disagreements = agreed.loc[aa.ne(bb)]
    test = keys.merge(labels["a"][["review_id", "text", "role", y]], on="review_id", validate="one_to_one")
    mask = test.review_id.isin(disagreements.review_id)
    test.loc[mask, y] = None
    if args.adjudication:
        adjudicated = pd.read_csv(args.adjudication, dtype={"review_id": str})
        assert adjudicated.review_id.is_unique and adjudicated.review_id.isin(disagreements.review_id).all()
        assert adjudicated.quote_or_reason.fillna("").str.strip().ne("").all()
        test.loc[mask, y] = test.loc[mask, "review_id"].map(adjudicated.set_index("review_id")[y])
    train = labels["development"].merge(pd.read_csv(folder / "development_key.csv", dtype={"review_id": str}),
                                         on="review_id", validate="one_to_one")
    train = train.loc[train[y].isin(["yes", "no"])].reset_index(drop=True)
    assert train[y].nunique() == 2, "Development set needs both classes"
    test.to_csv(args.output / "adjudicated_support.csv", index=False)
    test = test.loc[test[y].isin(["yes", "no"])].reset_index(drop=True)
    if test.empty:
        return
    predictions = scores(train, test, train[y].eq("yes").astype(int))
    rng = np.random.default_rng(SEED)
    results = []
    groups = [
        ("original_prepared", test.review_batch.eq("original_114") & test.role.eq("prepared"), False),
        ("original_all", test.review_batch.eq("original_114"), False),
        ("supplement_design_weighted", test.review_batch.eq("supplement_prepared"), True),
    ]
    for key, subgroup in test.loc[test.review_batch.eq("supplement_prepared")].groupby("review_stratum"):
        groups.append(("supplement/" + key, test.index.isin(subgroup.index), False))
    for name, mask, weighted in groups:
        sub = test.loc[mask]
        actual = sub[y].eq("yes").to_numpy(dtype=int)
        if len(np.unique(actual)) < 2:
            continue
        w = 1 / sub.inclusion_probability.to_numpy() if weighted else np.ones(len(sub))
        blocks = list(sub.reset_index(drop=True).groupby("issuer_id").indices.values())
        draws = [np.concatenate([blocks[j] for j in rng.integers(len(blocks), size=len(blocks))])
                 for _ in range(1000)]
        for method, s in predictions.items():
            p = s[mask]
            values = metrics(actual, p, w)
            rows = [metrics(actual[ix], p[ix], w[ix]) for ix in draws if len(np.unique(actual[ix])) == 2]
            row = {"sample": name, "method": method, "n": len(sub), "positive": int(actual.sum()),
                   "negative": int((1 - actual).sum()), "bootstrap_retained": len(rows)}
            for i, label in enumerate(("precision", "recall", "f1", "ap")):
                low, high = np.quantile(np.array(rows)[:, i], [.025, .975]) if rows else (np.nan, np.nan)
                row.update({label: values[i], label + "_lo": low, label + "_hi": high})
            row["refit_gate"] = (min(row["positive"], row["negative"]) >= 12 and
                                 row["precision"] >= .80 and row["recall"] >= .75)
            results.append(row)
    pd.DataFrame(results).to_csv(args.output / "probe_metrics.csv", index=False)


if __name__ == "__main__":
    main()
