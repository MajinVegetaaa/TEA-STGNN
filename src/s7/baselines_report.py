"""S7 baselines report: the final model (V3, Plan A) against every baseline over the three forecast years.

Models (DECISIONS 2026-12-01):
  our STGNN       Plan A V0, V1, V1_shared4, V2, V3 (V3 = final model)       results/s7_ablation/planA, step4, s6
                  post-hoc: V2_shared4, V3_shared4 (no academic-similarity relation)
  published       MTGNN, GCN + LSTM, T-GCN, A3T-GCN, GConvGRU, Graph WaveNet, each as designed: level label,
                  no anchor (setup "level")                                      results/s7_ablation/level
  fixed           persistence, shrinkage, tree, tree/shrinkage benchmark (honest bar), S1c tabular bar
Every model is chosen on the year before each origin (2022, 2023, 2024) and scored on the same schools per origin and
target (rows present in every model's forecasts). Score = MAE / persistence MAE; macro = mean over the 10 targets;
models are ranked by the mean of the three yearly macro scores. Seeded models: mean (and SD) over 5 seeds.
Contrasts: V3 minus each other model, and each shared-four version minus its full-relation version, paired bootstrap of the macro difference on seed-averaged forecasts (2000, seed
0), per origin. POST-TEST: 2024 was seen in S6; the final model and the S6 result are unchanged.

    .venv-expanded/bin/python src/s7/baselines_report.py
Writes results/s7_baselines/{summary,per_target,per_target_wide,contrasts}.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src/s7"), str(ROOT / "src/s6")]
from ablation_report import origin_tables  # noqa: E402
from ablation_run import LIBRARY, ORIGINS, SHARED4, STGNN, done  # noqa: E402
from report import bootstrap  # noqa: E402

OUT = ROOT / "results/s7_baselines"
RUNS = [("planA", m) for m in STGNN + SHARED4] + [("level", m) for m in LIBRARY + ["mtgnn"]]
FINAL = "planA:v3"
NAMES = {"planA:v0": "V0", "planA:v1": "V1", "planA:v1s4": "V1_shared4", "planA:v2": "V2", "planA:v3": "V3 (final)",
         "planA:v2s4": "V2_shared4 (post-hoc)", "planA:v3s4": "V3_shared4 (post-hoc)",
         "level:mtgnn": "MTGNN", "level:gcn_lstm": "GCN+LSTM", "level:tgcn": "T-GCN", "level:a3tgcn": "A3T-GCN",
         "level:gconvgru": "GConvGRU", "level:graphwavenet": "Graph WaveNet", "persistence": "Persistence",
         "shrinkage": "Shrinkage", "tree": "Tree", "honest_bar": "Tree/shrinkage benchmark",
         "s1c_bar": "Selected tabular benchmark"}


def main() -> None:
    missing = [(s, m, o) for s, m in RUNS for o in ORIGINS if not done(s, m, o)]
    if missing:
        raise SystemExit(f"{len(missing)} runs are not complete, e.g. {missing[:3]}")
    long, aligned = [], {}
    for origin in ORIGINS:
        frame, aligned[origin] = origin_tables(origin, RUNS)
        long.append(frame)
    long = pd.concat(long, ignore_index=True)
    long = long[long.model.isin(NAMES)].assign(name=lambda d: d.model.map(NAMES))
    per_target = (long.groupby(["origin", "name", "target"])
                  .agg(n=("n", "first"), mae=("mae", "mean"), ratio=("ratio", "mean"),
                       persistence_mae=("persistence_mae", "first")).reset_index())
    summary = per_target.groupby(["origin", "name"]).ratio.mean().unstack(0)
    summary.columns = [f"y{c}" for c in summary.columns]
    sd = long[long.seed.notna()].groupby(["origin", "name", "seed"]).ratio.mean().groupby(["origin", "name"]).std()
    for o, col in sd.unstack(0).items():
        summary[f"sd{o}"] = col
    summary["mean_3yr"] = summary[[f"y{o}" for o in ORIGINS]].mean(axis=1, skipna=False)
    summary = summary.sort_values("mean_3yr").reset_index()
    wide = per_target.pivot_table(index=["name", "target"], columns="origin", values=["mae", "ratio"])
    wide.columns = [f"{v}_{o}" for v, o in wide.columns]
    wide["ratio_mean_3yr"] = wide[[f"ratio_{o}" for o in ORIGINS]].mean(axis=1)
    contrasts = []
    for other in NAMES:
        if other == FINAL:
            continue
        for origin in ORIGINS:
            _, m = bootstrap(aligned[origin], FINAL, other, 2000, 0)
            contrasts.append({"origin": origin, **m, "model": NAMES[FINAL], "versus": NAMES[other]})
    for a, b in (("planA:v1s4", "planA:v1"), ("planA:v2s4", "planA:v2"), ("planA:v3s4", "planA:v3")):
        for origin in ORIGINS:     # effect of dropping the academic-similarity relation, per version
            _, m = bootstrap(aligned[origin], a, b, 2000, 0)
            contrasts.append({"origin": origin, **m, "model": NAMES[a], "versus": NAMES[b]})
    contrasts = pd.DataFrame(contrasts)
    OUT.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT / "summary.csv", index=False)
    per_target.to_csv(OUT / "per_target.csv", index=False)
    wide.reset_index().to_csv(OUT / "per_target_wide.csv", index=False)
    contrasts.to_csv(OUT / "contrasts.csv", index=False)
    pd.set_option("display.width", 200)
    print(summary.round(3).to_string(index=False))
    print("\nV3 minus each model (negative favours V3):")
    print(contrasts.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
