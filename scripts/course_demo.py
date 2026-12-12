"""Recreate the key course tables, figures, and event card from frozen derived inputs."""

import argparse
import json
from pathlib import Path
import re
import textwrap

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load(folder, name):
    return pd.read_csv(folder / "tables" / (name + ".csv"))


def graphics(folder, charts):
    charts.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "axes.titleweight": "bold",
                         "axes.grid": True, "grid.alpha": .18})
    colors = ["#39617d", "#af7146", "#277565"]

    def export(fig, file):
        fig.savefig(charts / (file + ".png"), dpi=180, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.4, 3.2))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    for pos, label in [((.12, .58), "9,350 raw calls\n9,210 GPU aligned"), ((.375, .58), "9,045 retained"),
                       ((.76, .82), "Measurement\n6,962 calls -> 6,361 pairs"),
                       ((.76, .54), "Formation\n6,345 pool -> 4,858 scored"),
                       ((.76, .24), "Market\n8,548 matched\n6,622 legacy | 2,762 new holdout")]:
        ax.text(*pos, label, ha="center", va="center",
                bbox={"facecolor": "#eef4f6", "edgecolor": "#9ab2bf", "boxstyle": "round,pad=.55"})
    ax.annotate("", (.28, .58), (.22, .58), arrowprops={"arrowstyle": "->", "color": colors[0]})
    for y in (.82, .54, .24):
        ax.annotate("", (.58, y), (.46, .58), arrowprops={"arrowstyle": "->", "color": colors[0]})
    export(fig, "01_sample_branches")

    fig, ax = plt.subplots(figsize=(8.8, 3.6))
    atoms = load(folder, "sae_atom_audit")
    ax.bar(atoms.atom.astype(str), atoms.ai_weight, color=colors[0], label="Frozen weight")
    ax.set(ylim=(0, .8), ylabel="AI evidence weight", xlabel="B5 atom",
           title="BGE 768 → PCA 48 → SAE 128, Top-8 per block")
    for i, r in enumerate(atoms.itertuples()):
        ax.text(i, r.ai_weight + .033, f"{r.top20_ai:.0f}/{r.top20_count:.0f} reference blocks",
                ha="center", fontsize=9)
    export(fig, "02_atoms")

    fig, ax = plt.subplots(figsize=(8.8, 3.5))
    correlations = load(folder, "indicator_correlations").query("measure == 'keyword' and other == 'sae'").set_index(
        "comparison").loc[["between_issuer_means", "consecutive_fiscal_quarter_change"]]
    positions = np.arange(len(correlations))
    ax.bar(positions - .17, correlations.pearson, width=.34, label="Pearson", color=colors[0])
    ax.bar(positions + .17, correlations.spearman, width=.34, label="Spearman", color=colors[1])
    ax.set(xticks=positions, xticklabels=[f"Firm means (n={correlations.n.iloc[0]:,})",
                                          f"Fiscal-quarter changes (n={correlations.n.iloc[1]:,})"],
           ylim=(0, 1), ylabel="Correlation", title="Cross-firm levels and within-firm changes")
    ax.legend(frameon=False)
    export(fig, "03_measurement")

    state = load(folder, "state_rates")
    fig, ax = plt.subplots(figsize=(9.4, 4.1))
    for k, g in state.loc[state.period.ne("all")].groupby("state"):
        positions = np.arange(len(g))
        ax.errorbar(positions[:-1], 100 * g.hit_rate.iloc[:-1],
                    yerr=100 * np.array([g.hit_rate - g.ci_low, g.ci_high - g.hit_rate])[:, :-1],
                    marker="o", label=f"S{k} (n={g.n.sum():,})", color=colors[k], capsize=2)
        ax.errorbar(positions[-1], g.hit_rate.iloc[-1] * 100,
                    yerr=100 * np.array([[g.hit_rate.iloc[-1] - g.ci_low.iloc[-1]],
                                        [g.ci_high.iloc[-1] - g.hit_rate.iloc[-1]]]),
                    marker="o", mfc="white", color=colors[k], capsize=2)
    ax.set(xticks=positions, xticklabels=g.period, ylabel="Observed mention rate (%)", ylim=(0, 100),
           title="Mention rates by the prior four calls")
    ax.legend(loc="center right", frameon=False)
    export(fig, "04_state")

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.4, 4))
    reli = load(folder, "calibration").query("model in ['F2','F3','F5']")
    ax.plot([0, 1], [0, 1], color="#999999", linestyle="--")
    for i, (model, g) in enumerate(reli.groupby("model")):
        ax.plot(g.mean_prediction, g.observed_rate, marker="o", markersize=3, label=model, color=colors[i])
    ax.legend(frameon=False)
    ax.set(xlabel="Mean predicted probability", ylabel="Observed frequency", title="Calibration")
    contrasts = load(folder, "formation_contrasts")
    bx.axvline(0, color="#939393", linewidth=1)
    for i, row in enumerate(contrasts.itertuples()):
        bx.errorbar(row.estimate, i, [[row.estimate - row.ci_low], [row.ci_high - row.estimate]],
                    fmt="o", capsize=3, color=colors[0])
    bx.set(yticks=range(len(contrasts)), yticklabels=contrasts.baseline + " → " + contrasts.model,
           xlabel="Paired Brier improvement", title="Quarterly out-of-fold comparisons")
    bx.invert_yaxis()
    fig.tight_layout(w_pad=2.2)
    export(fig, "05_calibration")

    placebos = load(folder, "network_placebo")
    fig, ax = plt.subplots(figsize=(8.8, 3.8))
    for i, (method, group) in enumerate(placebos.groupby("method")):
        ax.hist(group.brier_gain, bins=20, histtype="step", linewidth=2, color=colors[i], label=f"{method} (n={len(group)})")
    ax.axvline(placebos.real_gain.iloc[0], label="Frozen BGE graph", color=colors[2], linewidth=2)
    ax.axvline(0, color="#999999", linestyle=":")
    ax.set(xlabel="K1 − K2 Brier score", ylabel="Random graphs", title="Business peers and randomized controls")
    ax.legend(frameon=False)
    export(fig, "06_network")

    fig, ax = plt.subplots(figsize=(8.8, 3.7))
    idx = ["car_0_1", "bhar_2_20", "bhar_2_60"]
    obs = load(folder, "pricing_associations").query("specification == 'strict' and term == 'occurrence'").set_index(
        "outcome").loc[idx]
    ax.axvline(0, color="#999999", linewidth=1)
    ax.errorbar(100 * obs.estimate, [0, 1, 2],
                xerr=100 * np.array([obs.estimate - obs.ci_low, obs.ci_high - obs.estimate]), fmt="o",
                capsize=4, color=colors[0])
    ax.set(yticks=[0, 1, 2], yticklabels=["CAR [0,+1]", "BHAR [+2,+20]", "BHAR [+2,+60]"],
           xlabel="Return percentage points per SD", title="Occurrence surprise and market response", ylim=(-.4, 2.4))
    ax.invert_yaxis()
    export(fig, "07_market")

    fig, ax = plt.subplots(figsize=(9, 3.6))
    influence = load(folder, "weekly_influence")
    for i, (batch, group) in enumerate(influence.groupby("batch")):
        date = pd.to_datetime(group.unit.str.split("/").str[0])
        ax.plot(date, 100 * group.delta_r2_excluded, color=colors[i], label=batch, marker=".", markersize=3)
    ax.axhline(0, color="#999999", linewidth=1)
    ax.set(ylabel="B5 ΔR² (percentage points)", title="Omit one event week using fixed predictions")
    ax.legend(frameon=False)
    export(fig, "08_weekly")


def demo(data, output):
    output.mkdir(parents=True, exist_ok=True)
    card = json.loads((data / "research_card.json").read_text())
    keys = ["event_id", "company", "reporting_period", "call_date", "source_prepared", "source_qa"]
    print("1. SOURCE / FROZEN CALL EXCERPTS")
    for col in keys[:4]:
        print(f"{col}: {card[col]}")
    for role, col in [("PREPARED", "source_prepared"), ("Q&A", "source_qa")]:
        print(f"[{role}]")
        print(textwrap.fill(card.get(col, card["prepared_quote" if role == "PREPARED" else "qa_quote"]).replace("\n", " ")[:210], 90))
    print("\n2. MEASUREMENT / SENTENCE + FROZEN BLOCK")
    pattern = load(data, "dictionary_rules").set_index("rule").at["frozen_narrow", "regex"]
    assert re.search(pattern, card["prepared_quote"], re.I)
    print(textwrap.fill(card["prepared_quote"], 90))
    print(f"narrow = 1 | sentence intensity = {card['keyword_per_1000']:.3f} per 1,000 sentences")
    print(f"BGE = {card['quote_block_dims']} dimensions | frozen prepared SAE score = {card['sae_event']:.4f}")
    print(f"block ID = {card['quote_block_shard'].split('/')[-1]} / row {card['quote_block_row']}")
    print("\n3. FORMATION / SCORE THE SAME EVENT")
    history = card["prior_calls_oldest_first"]
    state = "S2" if history[-1] == "1" else "S1" if "1" in history else "S0"
    assert state == card["state"]
    print(f"last four = {' / '.join(history)} | state = {state} | training cutoff = {card['fit_cutoff']}")
    if (data / "state_predictions.parquet").is_file():
        events = pd.read_parquet(data / "state_predictions.parquet")
        events = events.loc[events.quarter.ge("2023Q1") & events.target.eq("occurrence")].copy()
    else:
        events = pd.read_parquet(data / "formation_demo.parquet")
    events["squared_error"] = (events.prediction - events.actual) ** 2
    scores = events.groupby("model").squared_error.agg(["size", "mean"]).rename(columns={"mean": "brier"})
    if (data / "tables" / "formation_metrics.csv").is_file():
        reference = load(data, "formation_metrics").query("sample == 'all'").set_index("model")
        np.testing.assert_allclose(scores.brier, reference.loc[scores.index, "brier"], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(scores["size"], reference.loc[scores.index, "n"])
    scores.to_csv(output / "demo_brier.csv")
    print(scores.loc[["F0", "F1", "F2", "F3", "F4", "F5"]].to_string(float_format=lambda x: f"{x:.6f}"))
    print("\n4. PEERS / PRIOR OBSERVATIONS ONLY")
    print(f"latest peer = {card['peer_last']} | n = {card['peer_count']} | weighted hit = {card['peer_hit']:.4f}")
    for edge in card.get("peer_edges", [])[:4]:
        print(f"{edge['symbol']:>6}  latest {edge['peer_date']}  graph weight {edge['weight']:.4f}")
    p = load(data, "peer_ablation").query("family == 'all' and baseline == 'K1' and model == 'K2'").iloc[0]
    print(f"K2 gain = {p.estimate:+.6f} | 95% CI [{p.ci_low:+.6f}, {p.ci_high:+.6f}]")
    print("\n5. MARKET / EVENT DATES AND SURPRISE")
    signal = card["hit"] - card["probability"]
    assert np.isclose(signal, card["signal"])
    print(f"D = {card['hit']} | F3 p = {card['probability']:.6f} | D - p = {signal:.6f}")
    print(f"market day 0 = {card['market_day_zero']} | day +1 = {card['end_0_1']} | CAR = {100 * card['car_0_1']:+.3f}%")
    graphics(data, output)
    print(f"Charts generated in {output.name}: {', '.join(p.name for p in sorted(output.glob('*.png')))}")
    print("\n6. RESEARCH CARD / TRACE BACK TO TRANSCRIPT")
    print(f"{card['company']} | {card['reporting_period']} | {card['event_id']}")
    print(textwrap.fill(card["qa_quote"], 90))
    print(card["qa_time"])
    (output / "event_card.json").write_text(json.dumps(card, ensure_ascii=False, indent=2) + "\n")
    print("Saved event_card.json; reproduced Brier, checked state and surprise.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    demo(args.data, args.output)


if __name__ == "__main__":
    main()
