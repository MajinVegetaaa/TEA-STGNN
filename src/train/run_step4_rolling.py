"""Step 4: rolling-origin STGNN runs with nested selection (no year is used to choose settings and then scored).

For each origin s in ORIGINS and each model (V0 / V1_original, shrinkage anchor as adopted in Step 1):
  1. tuning: train on label years < s-1, choose hidden/dropout/epoch on year s-1 (budget B grid, seed 0, patience);
     the shrinkage anchor is fitted on label years < s-1.
  2. scoring: refit on label years < s with the chosen settings for 5 seeds (anchor fitted on label years < s),
     forecast year s.
Origin 2021 is not run: its tuning fit would have a single label year (2019) and no 3-year average for the anchor.
Uses the 2018-2023 validation bundle only; 2024 is never loaded.

    .venv-expanded/bin/python src/train/run_step4_rolling.py --model v0 --device cpu
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src/train"), str(ROOT / "src/models")]
import run_s5_round2 as runner  # noqa: E402
from data_s5_round2 import load_validation_bundle  # noqa: E402

ORIGINS = [2022, 2023]
MODELS = {"v0": ("v0_temporal", "none"), "v1": ("v1_original", "target_specific"),
          "v1s4": ("v3_single_shared", "shared_four"),    # V1 on the four shared relations ("V1_shared4_single")
          "v2": ("v2_original", "target_specific"),       # V1 + zero-initialised per-target gate
          "v3": ("v3_planned", "union_targets"),          # V2 as one model for all 10 targets (roadmap v3)
          # post-hoc (DECISIONS 2026-12-01): V2 and V3 on the four shared relations, no academic similarity
          "v2s4": ("v2_original", "shared_four"), "v3s4": ("v3_planned", "shared_four"),
          "mtgnn": ("mtgnn", "target_specific"),          # MTGNN: no anchor; change (S4/S6) or level label
          # Published baselines (PyG Temporal re-implementations and Graph WaveNet), one combined graph of the
          # target's relations, no anchor, level label as published (S7 baselines, DECISIONS 2026-12-01)
          "gcn_lstm": ("gcn_lstm", "target_specific"), "tgcn": ("tgcn", "target_specific"),
          "a3tgcn": ("a3tgcn", "target_specific"), "gconvgru": ("gconvgru", "target_specific"),
          "graphwavenet": ("graphwavenet", "target_specific")}
NO_DROPOUT = {"gcn_lstm", "tgcn", "a3tgcn", "gconvgru"}   # these Phase 5 cells have no dropout layer
MULTI_TASK = {"v3", "v3s4"}                                       # one fit (and one setting choice) for all targets
BUNDLE = ROOT / "data/graph_v2/pyg/s5_validation"
OUT = ROOT / "results/step4"
OUTS = {"change": OUT, "change_relative": ROOT / "results/step4_relative"}   # the second is the post-hoc plan A


def view(panel, through: int):
    """The panel with training years < `through`, so `val_index` points at `through` (later years unused)."""
    v = SimpleNamespace(**{k: getattr(panel, k) for k in ("years", "snapshots", "targets", "feature_names",
                                                         "campus_ids", "fingerprint")})
    v.split = dict(panel.split, train_years=[y for y in panel.years if y < through], val_years=[through])
    v.val_index = panel.years.index(through)
    v.relations = panel.relations
    return v


def anchor_for(panel, y, lag, scaler, through: int, locked: dict | None = None):
    anchor, coef = runner.shrinkage_anchor(view(panel, through), y, lag, scaler, locked)
    return anchor, coef


def run(model: str, device: str, origins: list[int], target_mode: str = "change", *, panel=None, scaler=None,
        out_root: Path | None = None, tune_only: bool = False, locked: dict | None = None,
        use_anchor: bool = True, model_args: dict | None = None, locked_shrinkage: dict | None = None) -> None:
    """Nested tune-then-score at each origin.

    tune_only: run only the tuning stage (choose settings on s-1) and stop; used to lock S6 settings for 2024
    from the 2018-2023 bundle. locked: per-target settings {"hidden", "dropout", "epochs"} that replace tuning
    (S6 scoring). panel/scaler/out_root default to the 2018-2023 validation bundle and the Step 4 folders.
    """
    variant, policy = MODELS[model]
    if panel is None:
        panel = load_validation_bundle(BUNDLE)
        scaler = json.loads((BUNDLE / "metadata.json").read_text())["scaler"]
    out_root = out_root or OUTS[target_mode]
    budget = yaml.safe_load((ROOT / "configs/budget.yaml").read_text())
    if variant in runner.BASELINE_VARIANTS and (use_anchor or target_mode not in {"change", "level"}):
        raise ValueError(f"{variant} is a published baseline: no anchor, change or level label")
    if target_mode == "level" and variant not in runner.BASELINE_VARIANTS:
        raise ValueError("the level label is for the published baselines only")
    runner.cfg_model_args = dict(model_args or {})
    runner.campus_ids = panel.campus_ids
    y, lag, mask = runner._target_tensors(panel, device)
    grid = [{"hidden": int(h), "dropout": float(d)} for h in budget["grid"]["hidden"] for d in budget["grid"]["dropout"]]
    if model in NO_DROPOUT:       # dropout would be a no-op: the duplicate grid points would give identical fits
        grid = [{"hidden": int(h), "dropout": 0.0} for h in budget["grid"]["hidden"]]
    common = dict(target_mode=target_mode, variant=variant, y=y, lag=lag, eval_mask=mask, lr=budget["lr"],
                  weight_decay=budget["weight_decay"], device=device, gradient_clip_norm=None, config_hash="step4")
    for s in origins:
        out = out_root / model / f"origin_{s}"
        (out / "predictions").mkdir(parents=True, exist_ok=True)
        tune_panel = view(panel, s - 1)
        score_panel = None if tune_only else view(panel, s)
        tune_anchor, tune_coef = anchor_for(panel, y, lag, scaler, s - 1)
        score_anchor, score_coef = (None, None) if tune_only else anchor_for(panel, y, lag, scaler, s, locked_shrinkage)
        if not use_anchor:
            tune_anchor = score_anchor = None
        (out / "anchor_coefficients.json").write_text(json.dumps({"tune": tune_coef, "score": score_coef}, indent=1))
        sel_path = out / "selection.json"
        selection = json.loads(sel_path.read_text()) if sel_path.exists() else {}
        if locked is not None:
            selection = {g: {"chosen": dict(v), "candidates": [], "tuned_on": "locked"} for g, v in locked.items()}
            sel_path.write_text(json.dumps(selection, indent=1))
        groups = [list(panel.targets)] if model in MULTI_TASK else [[t] for t in panel.targets]
        for group in groups:
            target = "all_targets" if len(group) > 1 else group[0]          # selection key
            idx = [panel.targets.index(t) for t in group]
            relations = runner._group_relations(panel, group, policy)
            x = runner._prepare_inputs(panel, relations, variant, device)
            if target not in selection:
                runner.stop_year = s - 1
                cands = []
                for point in grid:
                    fit = runner.fit_trial(**common, x=x, target_indices=idx, target_names=group, panel=tune_panel,
                                           relations=relations, epochs=budget["max_epochs"],
                                           patience=budget["patience"], seed=0, tune=True, anchor=tune_anchor, **point)
                    cands.append({**point, "epochs": fit["best_epoch"], "val_ratio": fit["val_ratio"]})
                selection[target] = {"chosen": min(cands, key=lambda c: (c["val_ratio"], c["epochs"])),
                                     "candidates": cands, "tuned_on": s - 1}
                sel_path.write_text(json.dumps(selection, indent=1))
            chosen = selection[target]["chosen"]
            if tune_only:
                print(f"{model} {target} tuned on {s - 1}: {chosen}", flush=True)
                continue
            runner.stop_year = s
            for seed in panel.split["seeds"]:
                paths = {t: out / "predictions" / f"{t}_seed_{seed}.csv" for t in group}
                if all(p.exists() for p in paths.values()):
                    continue
                fit = runner.fit_trial(**common, x=x, target_indices=idx, target_names=group, panel=score_panel,
                                       relations=relations, hidden=chosen["hidden"], dropout=chosen["dropout"],
                                       epochs=chosen["epochs"], patience=None, seed=seed, tune=False, anchor=score_anchor)
                frame = pd.DataFrame(fit["prediction_rows"])
                if set(frame.year) != {s} or set(frame.target) != set(group):
                    raise ValueError(f"{target}: predictions are not for origin {s} and targets {group}")
                for t, path in paths.items():                  # one file per target, also for multi-task fits
                    frame[frame.target == t].to_csv(path.with_suffix(".tmp"), index=False)
                    path.with_suffix(".tmp").rename(path)
            print(f"{model} {s} {target} done (tuned on {s - 1}: {chosen})", flush=True)
        (out / "status.json").write_text(json.dumps({"status": "tuned" if tune_only else "completed",
                                                     "fingerprint": panel.fingerprint}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--origins", type=int, nargs="+", default=ORIGINS)
    ap.add_argument("--target-mode", choices=sorted(OUTS), default="change")
    args = ap.parse_args()
    if not set(args.origins) <= set(ORIGINS):
        raise SystemExit(f"origins must be within {ORIGINS}")
    run(args.model, args.device, args.origins, args.target_mode)


if __name__ == "__main__":
    main()
