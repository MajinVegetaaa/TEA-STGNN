# STGNN inputs

What the neural models (V0–V3, MTGNN) read. One snapshot per year (`data/graph_v2/pyg/snapshots.pt`): 1,670 schools ×
**583 features**, plus the graph edges of that year. Names are the snapshot's own `feature_names`.

**Information rule (D1, `configs/protocol.yaml`).** Every feature for year *t* is built from years before *t* only.
Nothing observed in year *t* is an input, including the year-*t* outcomes. The model forecasting year *t* reads the
snapshots of 2018 … *t*, so the last snapshot it sees holds history up to *t*−1.

## 1. Node features (583 per school-year)

| Group | Count |
|---|---:|
| History features (section 1.1) | 293 |
| Missing-value flags `*_missing` (section 1.2) | 258 |
| Static school information and COVID flag (section 1.3) | 32 |
| **Total** | **583** |

Medians (for filling gaps), scaling and the one-hot vocabularies are fit on the training years (2018–2022) only; a
category first seen later is encoded as all zeros. Finance columns are signed-log transformed before scaling.

### 1.1 History features (293)

Built in `src/data/build_master.py`. Let `lag k` be the value *k* years before *t*.

| Suffix | Meaning |
|---|---|
| `lag1`, `lag2`, `lag3` | value at *t*−1, *t*−2, *t*−3 |
| `change_lag1` | last observed year-over-year change: lag1 − lag2 |
| `ma2` | mean of *t*−1 and *t*−2 |
| `ma3` | mean of *t*−1 … *t*−3 |
| `trend3` | (lag1 − lag3) / 2, defined where lag2 is observed |
| `n_prior_obs` | number of earlier years in which the measure was observed |

48 measures in four patterns:

| Pattern | Features per measure | Measures |
|---|---|---|
| All eight suffixes | 8 | `sat_total`, `sat_erw`, `sat_math`, `act_composite`, `act_english`, `act_math`, `sat_act_above_criterion`, `sat_act_participation`, `dropout_9_12`, `attendance_rate`, `retention_rate`, `risk_index`, `tsi_both`, `graduation_4yr`, `teacher_experience`, `teacher_tenure`, `teacher_salary`, `student_teacher_ratio`, `teacher_fte`, `ap_participation`, `ap_examinees_above_criterion`, `ap_exams_above_criterion`, `ib_participation`, `ib_examinees_above_criterion`, `ib_exams_above_criterion`, `finance_instruction_per_student`, `finance_instruction_gf_per_student`, `finance_core_operating_per_student`, `finance_core_operating_gf_per_student` (29 measures) |
| `lag1 lag2 lag3 change_lag1 ma2 n_prior_obs` | 6 | `staar_algebra1_meets`, `staar_english1_meets`, `staar_english2_meets`, `staar_biology_meets`, `staar_us_history_meets` (5) |
| `lag1 lag2 change_lag1 ma2 n_prior_obs` | 5 | `chronic_absenteeism` (1) |
| `lag1 change_lag1` | 2 | `enrollment`, `mobility_rate`, `pct_econ_disadv`, `pct_english_learner`, `pct_special_ed`, `pct_at_risk`, `pct_african_american`, `pct_hispanic`, `pct_white`, `pct_asian`, `pct_american_indian`, `pct_pacific_islander`, `pct_two_or_more` (13) |

29×8 + 5×6 + 5 + 13×2 = 293. The feature catalog (`data/graph_v2/node_feature_catalog.csv`) lists 306 history
columns; 13 of them (`chronic_absenteeism` lag3/ma3/trend3 and `ma3`/`trend3` of the five STAAR measures) are not
in the snapshot.

### 1.2 Missing-value flags (258)

One `<feature>_missing` indicator for each history feature that can be missing. `n_prior_obs` and the static
features have none.

| Flags for | Count |
|---|---:|
| `lag1` | 48 |
| `change_lag1` | 48 |
| `lag2` | 35 |
| `ma2` | 35 |
| `lag3` | 34 |
| `ma3` | 29 |
| `trend3` | 29 |

### 1.3 Static school information and COVID flag (32)

| Group | Features |
|---|---|
| COVID (1) | `covid_affected_year` |
| School flags (5) | `is_charter`, `is_magnet`, `is_virtual_or_hybrid`, `is_residential_facility`, `serves_full_9_12` |
| Coordinates (2) | `latitude`, `longitude` |
| Locale, one-hot (4) | `urbanicity_City`, `urbanicity_Rural`, `urbanicity_Suburb`, `urbanicity_Town` |
| ESC region, one-hot (20) | `esc_region_01` … `esc_region_20` |

## 2. Graph inputs (V1–V3 and MTGNN)

Per year and per relation: `edge_index` and `edge_attr = [weight, distance_z]` (graph v2; weights in `docs/GRAPH.md`).
`distance_z` is the raw distance standardised on the training years, and 0 for district and region edges.

| Model | Relations |
|---|---|
| V0 | none (no graph) |
| V1_original | district, geographic, demographic, region + the target's own academic set (5) |
| V1_shared4 | district, geographic, demographic, region (4) |
| V3 | the union of all relations (11) |

## 3. Time window

For a forecast of year *t*: snapshots 2018 … *t* → linear layer + ReLU → (V1+: one GATv2 per relation, attention over
relations, added to the school's own encoding) → GRU over the years → one linear head per target. Training labels are
years 2019 … *t*−1.

## 4. What is not an input

- Anything observed in year *t*, including the year-*t* outcomes, suppression flags and same-year demographics.
- Identifiers and text: `campus_id`, names, district, county and CBSA codes.
- `enrollment_oct2025` (measured after the study period).

## 5. Output

One value per school for each of the ten targets (`act_composite`, `sat_total`, `sat_act_above_criterion`,
`sat_act_participation`, `dropout_9_12`, `attendance_rate`, `retention_rate`, `graduation_4yr`, `risk_index`,
`tsi_both`): a correction added to an anchor forecast. The anchor is last year's value, or in the final (Plan A)
setup the shrinkage forecast. V2 and V3 multiply the correction by a per-target gate that starts at 0. Scored rows
are those where the target is observed in year *t* and last year's value exists. See `docs/MODELS.md`.

## Where this comes from

`data/graph_v2/node_feature_catalog.csv` (roles), `src/data/build_master.py` (history features),
`src/graphs/to_pyg.py` (snapshot columns, missing flags, one-hot), `src/models/proposed.py` (architecture).
