"""Paths and immutable design constants shared by the rebuilt CPU workflow."""

from importlib import import_module
import os
from pathlib import Path

import pandas as pd

from cpu_events import ROOT

OUT = Path(os.environ.get("NARRATIVE_REBUILD_OUTPUT", ROOT / "outputs/rebuild")).resolve()
TABLE = OUT / "tables"
FIG = OUT / "figures"
SEED = 20261209
ENCODER_CUTOFF = pd.Timestamp("2022-01-01")
BENCHMARK_CUTOFF = pd.Timestamp("2023-01-01")
RELEASE = pd.Timestamp("2022-11-30")
HALF_LIVES = (15, 30, 60)
HORIZONS = tuple(range(-10, 61))
OUTCOMES = ("car_0_1", "bhar_2_20", "bhar_2_60")


def legacy(stage):
    return import_module(stage)


def save_table(frame, name):
    TABLE.mkdir(parents=True, exist_ok=True)
    target = TABLE / f"{name}.csv"
    temporary = target.with_suffix(".csv.part")
    frame.to_csv(temporary, index=False)
    temporary.replace(target)


def path_column(horizon):
    return f"dyn_{horizon:+d}"
