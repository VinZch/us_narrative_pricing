"""Run and verify the narrative formation, diffusion, and pricing pipeline."""

import argparse
from hashlib import file_digest
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from filelock import FileLock
import numpy as np
import pandas as pd

from cpu_events import CACHE, GPU, MARKET, ROOT
from rebuild_common import BENCHMARK_CUTOFF, ENCODER_CUTOFF, HORIZONS, OUT, OUTCOMES, legacy, path_column

TARGET = "cpu_manifest.json"
STAGES = [
    ("verify_gpu_outputs", ()),
    ("03_fetch_market", ("--only", "ff6")),
    ("04_sparse_narrative_sae", ()),
    ("06_build_panel", ("--prepare-only",)),
    ("05_network_diffusion", ()),
    ("06_build_panel", ("--assemble-only",)),
    ("07_causal_models", ()),
    ("08_robustness_plots", ()),
]
REQUIRED = [
    "blp_gates", "chatgpt_repricing", "clan", "crossfit_folds", "dynamic_response", "figure_layout",
    "forward_text_folds", "forward_text_gain", "forward_text_tuning", "hawkes_parameters",
    "hawkes_rolling_fits", "model_matrix",
    "narrative_atoms", "network_comparison", "peer_quarter_permutation", "representation_comparison",
    "rd_support_by_sector", "robustness_matrix", "sample_funnel", "text_prepared_qa", "text_quintiles", "topic_quarters",
    "treatment_scaling", "treeshap", "treeshap_interactions",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def datafiles(panel):
    gpu_run = json.loads((GPU / "gpu_run.json").read_text())
    sources = [GPU / n for n in ["gpu_run.json", "aligned_events.parquet", "embeddings_bge.npz",
                                  "sentiment_finbert.parquet", "transcript_sections.parquet",
                                  *gpu_run["chunk_shards"]]]
    sources.extend(MARKET / (n + ".parquet") for n in ["ff3", "ff5_mom", "issuer_metadata", "prices"])
    sources.extend(CACHE / n for n in ["ff3.zip", "ff5.zip", "momentum.zip", "loughran_mcdonald.csv"]
                   if (CACHE / n).exists())
    sources.extend([ROOT / "data/cache/bge-tokenizer/tokenizer.json",
                    ROOT / "data/raw/transcripts_2021_2025.parquet"])
    xbrl = [CACHE / "facts" / f"CIK{cik}.json" for cik in sorted(panel.cik.dropna().unique())]
    return sources + [path for path in xbrl if path.is_file()]


def check_return_formulas(p):
    module = legacy("06_build_panel")
    market = module.EventReturns()
    sample = p.sample(min(25, len(p)), random_state=123)
    for row in sample.itertuples():
        for model, prefix in [("ff6", ""), ("ff3", "ff3_")]:
            t = market.positions[row.event_date]
            factors, rf = market.arrays[model]
            rt = market.yields[row.symbol]
            train = np.arange(max(0, t - 250), t - 29)
            train = train[np.isfinite(rt[train])]
            x = factors[train]
            z = rt[train] - rf[train]
            # Centering the estimation regression yields beta independently of the intercept code path.
            beta = np.linalg.lstsq(x - x.mean(0), z - z.mean(), rcond=None)[0]
            for name, (a, b) in module.WINDOWS.items():
                i = np.arange(t + a, t + b + 1)
                normal = rf[i] + factors[i] @ beta
                ar = rt[i] - normal
                expected = (np.prod(1 + rt[i]) - np.prod(1 + normal)) if name.startswith("bhar") else ar.sum()
                require(np.isclose(expected, getattr(row, prefix + name), atol=1e-12, equal_nan=True),
                        f"CAR/BHAR mismatch for {row.event_id} in {model}/{name}")


def check_rd_support(p, tables):
    missing = p.rd_prior.isna()
    require(p.rd_missing_prior.eq(missing).all() and p.rd_prior_filled.eq(p.rd_prior.fillna(0)).all(),
            "R&D fill or missingness indicator differs from measured values")
    require(p.loc[missing, "t_wash_observed_rd"].isna().all(),
            "Original-score sensitivity contains calls with missing R&D")
    for quarter, current in p.groupby("quarter"):
        earlier = p.loc[p.quarter.lt(quarter) & ~missing]
        if earlier.empty:
            require(current.rd_reference_prior.isna().all(), "R&D reference has no prior history")
            continue
        for sector, block in current.groupby("sector"):
            sector_history = earlier.loc[earlier.sector.eq(sector)]
            supported = len(sector_history) >= 20 and sector_history.issuer_id.nunique() >= 5
            reference = sector_history.rd_prior if supported else earlier.rd_prior
            require(np.allclose(block.rd_reference_prior, max(.001, reference.median())),
                    f"R&D reference differs for {quarter}/{sector}")
    oos = p.loc[p.pricing_oos]
    eligible = oos[["t_ai", "t_subst", "t_wash", *OUTCOMES]].notna().all(axis=1)
    original = eligible & oos.t_wash_observed_rd.notna()
    calibrated = tables["treatment_scaling"].query("feature == 'raw_wash'").quarter
    components_available = oos[["z_mismatch", "z_qa_gap", "z_peer_wash"]].notna().all(axis=1)
    require(oos.t_wash.notna().eq(components_available & oos.quarter.isin(calibrated)).all(),
            "Wash score support differs from its calibrated components")
    counts = tables["rd_support_by_sector"].set_index("sector").sort_index()
    grouped = oos.assign(eligible=eligible, original=original).groupby("sector")
    require(counts.common.equals(grouped.eligible.sum()) and
            counts.common_observed_rd.equals(grouped.original.sum()), "R&D support counts do not reconcile")
    sensitivity = tables["robustness_matrix"].query("specification == 'supplement_original_observed_rd'")
    require(len(sensitivity) == len(OUTCOMES) and set(sensitivity.outcome) == set(OUTCOMES)
            and sensitivity.n.eq(original.sum()).all(),
            "Observed-R&D sensitivity is incomplete")


def check_forward_text(tables, rep_keys, output):
    folds = tables["forward_text_folds"].set_index("quarter")
    require(folds.last_fit_label.lt(folds.first_score_date).all(), "Forward text training sampled unrealized returns")
    require(folds.n_inner_folds.eq(3).all(), "Missing inner validation folds")
    for step in range(1, 4):
        first = folds[f"inner_{step}_first_score"]
        require(first.ge(BENCHMARK_CUTOFF.date().isoformat()).all()
                and folds[f"inner_{step}_last_fit_label"].lt(first).all(),
                "Inner validation precedes the encoder freeze or uses unrealized return labels")
        require(folds[f"inner_{step}_last_validation_label"].lt(folds.first_score_date).all(),
                "Outer validation leakage in ridge tuning")
    tuning = tables["forward_text_tuning"]
    arms = rep_keys | {"B5_prepared", "B5_qa", "B3_single_ai"}
    require(set(tuning.model) == arms | {"financial_baseline"} and set(tuning.quarter) == set(folds.index),
            "Ridge tuning does not cover all arms and outer folds")
    for _, grid in tuning.groupby(["quarter", "model"]):
        selected = grid.loc[grid.selected]
        require(len(grid) == 9 and grid.alpha.nunique() == 9 and grid.alpha.max() == 100_000
                and len(selected) == 1 and selected.validation_mse.iat[0] == grid.validation_mse.min(),
                "Incomplete ridge grid or invalid alpha selection")
    require(tuning.groupby("quarter").model.nunique().eq(len(arms) + 1).all(),
            "At least one quarter is missing a ridge arm")
    scores = pd.read_parquet(output / "forward_text_scores.parquet")
    scored = scores.loc[scores.baseline_return.notna()]
    require(scored.groupby("quarter").size().equals(folds.n_test), "Outer scoring counts do not reconcile")
    gains = tables["forward_text_gain"]
    require(set(gains.model) == arms and gains.n.eq(len(scored)).all()
            and np.allclose(gains.incremental_r2, gains.text_r2 - gains.baseline_r2),
            "Forward gains do not reconcile with the evaluation panel")


def validate(output):
    tdir = output / "tables"
    t = {name: pd.read_csv(tdir / f"{name}.csv") for name in REQUIRED}
    p = pd.read_parquet(output / "panel.parquet")
    old = pd.read_parquet(output / "events_audit.parquet", columns=["event_id", "filter"])
    manifest = json.loads((GPU / "gpu_run.json").read_text())
    require(len(old) == manifest["calls"] and p.event_id.is_unique
            and not p.duplicated(["issuer_id", "local_call_date"]).any(), "Invalid panel joins")
    require(p.pricing_oos.eq(p.local_call_date.ge(ENCODER_CUTOFF)).all(), "Encoder freeze violated")
    require(p[list(map(path_column, HORIZONS))].notna().all().all(), "Incomplete return paths")
    check_return_formulas(p)

    with np.load(output / "representations.npz", allow_pickle=False) as data:
        rep_keys = set(data.files) - {"event_id"}
        require(len(data["event_id"]) == len(old) and set(data["event_id"]) == set(old.event_id),
                "Representations do not cover the handoff")
        require({"B1", "B2", "B2_dense", "B3", "B4", "B5"}.issubset(rep_keys), "Missing representation arms")
        require(all(np.isfinite(data[key]).all() for key in rep_keys), "Nonfinite representation arm")
    metrics = t["representation_comparison"]
    require(len(metrics[metrics.model.str.startswith("B4")]) == 9, "Wrong SAE grid size")
    require(t["narrative_atoms"].groupby("representation").size().eq(128).all(),
            "Atom audit lacks configured width")
    excerpts = pd.read_parquet(tdir / "atom_top20_text.parquet", columns=["representation", "event_id"])
    e = pd.read_parquet(GPU / "aligned_events.parquet", columns=["event_id", "call_date"])
    labeled = excerpts.merge(e, on="event_id", validate="many_to_one")
    early = labeled.loc[labeled.representation.eq("B5"), "call_date"]
    require(len(labeled) == len(excerpts) and early.lt(ENCODER_CUTOFF).all(), "Atom evidence leaks future text")

    edges = pd.read_parquet(output / "peer_edges.parquet")
    edge_q = pd.PeriodIndex(edges.quarter, freq="Q").start_time
    require((edges.from_asof < edge_q).all() and (edges.to_asof < edge_q).all(), "Network sees current/future quarter")
    require(edges.from_issuer.ne(edges.to_issuer).all() and edges.similarity.ge(.20).all(), "Invalid peer edges")
    weight = edges.groupby(["quarter", "from_issuer"]).weight.agg(["count", "sum"])
    require(weight["count"].le(10).all() and np.allclose(weight["sum"], 1), "Peer weights are not normalized")
    rolling = t["hawkes_rolling_fits"]
    require((pd.to_datetime(rolling.last_fit_date) < pd.PeriodIndex(rolling.quarter, freq="Q").start_time).all(),
            "Rolling Hawkes sees the current quarter")
    decomposition = p[["pioneer_mark", "herding_mark", "self_mark", "strength"]].dropna()
    require(len(decomposition) > 0 and np.allclose(decomposition.iloc[:, :3].sum(1), decomposition.strength),
            "Narrative decomposition does not reconcile")
    require(t["hawkes_parameters"][["phase", "half_life"]].drop_duplicates().shape[0] == 9,
            "Missing Hawkes phase/decay arms")
    scaling = t["treatment_scaling"]
    require(scaling.prior_max_quarter.lt(scaling.quarter).all(), "Scaling uses future observations")
    check_rd_support(p, t)

    residual = pd.read_parquet(output / "pricing_scores.parquet")
    expected = p.loc[p.pricing_oos].dropna(subset=["t_ai", "t_subst", "t_wash", *OUTCOMES])
    require(set(residual.event_id) == set(expected.event_id) and len(residual) == len(expected),
            "Common treatment sample does not reconcile")
    model = t["model_matrix"]
    require(len(model) == 54 and model.groupby(["outcome", "treatment"]).model.nunique().eq(6).all()
            and model.n.eq(len(expected)).all(), "Model matrix is incomplete")
    require(np.isfinite(model[["estimate", "se"]]).all().all(), "Core model estimates or SEs missing")
    unit = p.set_index("event_id").loc[residual.event_id].reset_index()
    rebuilt = list(legacy("07_causal_models").holdout(unit))
    require(all(residual.fold.iloc[test].eq(i).all() for i, (_, test) in enumerate(rebuilt, 1)),
            "Fold assignment differs from the purged split")
    check_forward_text(t, rep_keys, output)
    require(t["text_quintiles"].query("model == 'B5' and group == 'Q5-Q1'").shape[0] == 4,
            "Missing SUE.txt portfolios")
    gates = t["blp_gates"]
    require(len(gates) == 63 and gates.groupby(["outcome", "treatment"]).group.nunique().eq(7).all(),
            "BLP/GATES cells are incomplete")
    require(t["clan"].feature.nunique() >= 5, "CLAN evidence missing")
    shap = t["treeshap"]
    require(len(shap) >= 500 and np.allclose(shap.tree_average, shap.reconstructed, atol=1e-5),
            "TreeSHAP fails the additivity test")
    require(len(t["dynamic_response"]) == 142 and set(t["dynamic_response"].horizon) == set(HORIZONS),
            "Local projection output is incomplete")
    require(t["robustness_matrix"].specification.str.match(r"^\d{2}_").sum() == 30,
            "Expected 10 robustness tests for each of three treatments")
    require(t["peer_quarter_permutation"].groupby("treatment").size().ge(499).all(),
            "Insufficient permutation draws")

    folder = output / "figures"
    pdfs = list(folder.glob("figure_[1-8]_*.pdf"))
    pngs = list(folder.glob("figure_[1-8]_*.png"))
    require({p.stem for p in pdfs} == {p.stem for p in pngs} and len(pdfs) == 8,
            "Expected eight figures in both formats")
    from PIL import Image
    for image in pngs:
        with Image.open(image) as png:
            require(png.width >= 3000 and png.height >= 1100 and png.info["dpi"][0] >= 449,
                    f"Unexpected PNG size: {image.name}")
    for pdf in pdfs:
        require(pdf.read_bytes().startswith(b"%PDF-"), f"Invalid PDF: {pdf.name}")
    require(t["figure_layout"].figure.nunique() == 8, "Missing geometry audit")
    return {"calls": manifest["calls"], "bge_chunks": manifest["bge_chunks"], "market_events": len(p),
            "pricing_common_n": len(expected), "network_edges": len(edges),
            "representation_arms": len(rep_keys), "pricing_estimates": len(model),
            "robustness_estimates": len(t["robustness_matrix"]), "figures_pdf_png": len(pdfs)}


def file_map(paths, relative):
    return {str(path.relative_to(relative)): {"bytes": path.stat().st_size, "sha256": sha(path)}
            for path in sorted(paths)}


def receipt(output, durations=None):
    structure = validate(output)
    panel = pd.read_parquet(output / "panel.parquet", columns=["cik"])
    code = [*ROOT.glob("src/*.py"), ROOT / "requirements-cpu.txt", ROOT / "run_rebuild.sh"]
    artifacts = [path for path in output.rglob("*") if path.is_file() and path.name != TARGET]
    return {"status": "PASS", "checks": structure, "python": platform.python_version(),
            "software": {n: metadata.version(n) for n in ["numpy", "pandas", "scikit-learn", "shap", "econml",
                                                          "lightgbm", "matplotlib", "exchange-calendars"]},
            "stage_seconds": durations or {}, "inputs": file_map(datafiles(panel), ROOT),
            "source": file_map(code, ROOT), "artifacts": file_map(artifacts, output)}


def publish(staged, destination):
    """Publish only an independently validated staging directory."""
    if destination.exists():
        backup = staged.parent / "previous"
        destination.replace(backup)
        try:
            staged.replace(destination)
        except BaseException:
            backup.replace(destination)
            raise
    else:
        staged.replace(destination)


def run(offline, destination):
    logs = ROOT / "logs/rebuild"
    logs.mkdir(exist_ok=True, parents=True)
    destination.parent.mkdir(exist_ok=True, parents=True)
    with FileLock(str(destination.parent / f".{destination.name}.lock")), TemporaryDirectory(
            prefix=f".{destination.name}-staging-", dir=destination.parent) as work:
        target = Path(work) / "result"
        env = dict(os.environ, NARRATIVE_REBUILD_OUTPUT=str(target), OPENBLAS_NUM_THREADS="4",
                   PYTHONWARNINGS="default")
        durations = {}
        if offline:
            required = [MARKET / "issuer_metadata.parquet", MARKET / "prices.parquet",
                        ROOT / "data/cache/bge-tokenizer/tokenizer.json"]
            for path in required:
                require(path.is_file(), f"Offline input missing: {path}")
        for i, (stage, flags) in enumerate(STAGES, 1):
            stamp = perf_counter()
            label = f"{i:02d}_{stage}"
            print(f"[{i}/{len(STAGES)}] {stage} {' '.join(flags)}", flush=True)
            off = ["--offline"] if offline and stage in ("03_fetch_market", "04_sparse_narrative_sae") else []
            with (logs / f"{label}.log").open("w") as log:
                with subprocess.Popen([sys.executable, "-u", ROOT / f"src/{stage}.py", *flags, *off],
                                      env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
                    for line in proc.stdout:
                        log.write(line)
                        print(line, end="", flush=True)
                    if proc.wait():
                        raise SystemExit(proc.returncode)
            durations[label] = round(perf_counter() - stamp, 2)
        checked = receipt(target, durations)
        (target / TARGET).write_text(json.dumps(checked, ensure_ascii=False, indent=2) + "\n")
        publish(target, destination)
        print(f"PASS: {checked['checks']}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--output", type=Path, default=OUT)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify", action="store_true", help="Validate and compare the published checksum manifest")
    modes.add_argument("--seal", action="store_true", help="Validate an existing run and write its checksum manifest")
    args = parser.parse_args(argv)
    dest = args.output.resolve()
    if args.verify:
        old = json.loads((dest / TARGET).read_text())
        fresh = receipt(dest)
        for field in ("checks", "inputs", "source", "artifacts"):
            require(old[field] == fresh[field], f"Checksum or structure drift: {field}")
        print(f"PASS: {fresh['checks']}")
    elif args.seal:
        fresh = receipt(dest)
        (dest / TARGET).write_text(json.dumps(fresh, ensure_ascii=False, indent=2) + "\n")
        print(f"PASS: {fresh['checks']}")
    else:
        run(args.offline, dest)


if __name__ == "__main__":
    main()
