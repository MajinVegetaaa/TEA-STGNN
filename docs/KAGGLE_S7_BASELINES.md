# Kaggle run: S7 baselines (published graph models, 2022–2024)

**What it is.** Six published graph forecasting models, each trained and scored on 2022, 2023 and 2024 exactly like
our STGNN versions, so that every model can be ranked by its mean over the three years:

* GCN + LSTM, T-GCN, A3T-GCN, GConvGRU (PyTorch Geometric Temporal models, our verified re-implementations), using
  our school graph (graph v2)
* MTGNN, with its own learned graph only, as in the paper
* Graph WaveNet, with the paper's graph: the school graph in both directions plus its self-learned adjacency

Each predicts the raw outcome (the "level", as in the original papers), with no anchor. This is the `level` setup of
`src/s7/ablation_run.py`. Plan: DECISIONS.md, 2026-12-01. Like the S7 ablation it is **post-test**: it does not change
the S6 result.

**Protocol (same as the S7 ablation).** For a forecast of year s: train on the years before s−1, choose hidden size
(and dropout for MTGNN) and epochs on s−1 (budget B, seed 0), retrain on the years before s with those settings for
seeds 0–4, forecast s. For 2024 the settings are chosen on 2023 with the 2018–2023 bundle, and the model is retrained
with the 2018–2024 bundle.

## What you need — nothing new

* The latest `main` of the repository (`git pull`). Nothing else in the code needs changing.
* The **same two data bundles you used for the S7 Plan A run**, at the same paths:
  * `data/graph_v2/pyg/s5_validation/` (2018–2023)
  * `data/graph_v2/pyg/s6_test/` (2018–2024)

Do **not** rebuild or edit the data, and do not change any setting, model, year or seed. The script checks both
bundles against the locked 2018–2023 content hash (`configs/s6_lock.json`) before training and stops if they differ.
If it stops there, send the message instead of working around it.

## Run

```bash
cd /kaggle/working/TEA-STGNN
git pull
python src/s7/ablation_run.py status --setup level          # should list 18 runs, all pending

# check first (a few minutes): Graph WaveNet uses sparse products on the GPU inside training, the risky part
python src/s7/ablation_run.py one --setup level --model graphwavenet --origin 2022 --device cuda

python src/s7/ablation_run.py all --setup level --device cuda 2>&1 | tee s7_baselines.log
python src/s7/ablation_run.py status --setup level          # should end with "0 of 18 runs pending"
```

`all` runs the cheapest models first and can be stopped and started again (also in a new Kaggle session): finished
runs are skipped, and an interrupted run continues from its saved settings and finished seeds.

Always pass `--setup level`. The other setups (`r2`, `planA`) are not part of this run.

## Time

Estimated on a T4: about 1–2 hours in all. The five library models take a few minutes per year each. MTGNN runs
last and is the slowest (its tuning can go to 100 epochs per target), so a long MTGNN stretch is normal, not a hang. On the laptop CPU, a short 15-epoch fit took 1–9 s for the library models
and 15 s for MTGNN.

## Hand-back

Zip the results and the log and share them (Drive), as before:

```bash
cd /kaggle/working/TEA-STGNN
zip -r s7_baselines_level.zip results/s7_ablation/level results/s7_ablation/_tune2024/level s7_baselines.log
```

The report is built on the laptop (it needs the tree forecasts that are only there):

```bash
.venv-expanded/bin/python src/s7/baselines_report.py     # results/s7_baselines/{summary,per_target,per_target_wide,contrasts}.csv
```
