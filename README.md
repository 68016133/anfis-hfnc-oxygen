# ANFIS estimation and closed-loop oxygen titration for high-flow nasal cannula therapy

Code, trained models, synthetic data and result files for:

> **AIoT-Based ANFIS Framework for Oxygen Flow Rate and FiO₂ Estimation in High-Flow Oxygen Therapy**
> Poom Konghuayrob, Suriyan Srimat, Somyot Kaitwanidvilai
> School of Engineering, King Mongkut's Institute of Technology Ladkrabang
> IEEE Open Journal of Engineering in Medicine and Biology (OJEMB-00161-2026)

Every table in the article and its Supplementary Materials is produced by a script in
this repository. `docs/extended-data.pdf` holds the material referred to in the article
as the Extended Data file (electrical-safety and EMC bench measurements, estimation
workflows, response surfaces, Bland–Altman plots, per-stratum errors, the gate-S table,
the tabulated trajectory and the device-to-module serial link).

## Data

| Component | Source |
|---|---|
| SpO₂ / RR distributions for the synthetic dataset | MIMIC-IV Clinical Database Demo (open access) |
| `mimic_kde_dataset_100000.csv` | Synthetic: SpO₂/RR resampled by stratified KDE, Flow/FiO₂ from the rule-based mapping |
| `src/control_dataset_100000.csv` | Synthetic adjustment-rate targets for the controller |
| Real HFNC cohort (Supplementary S6) | MIMIC-IV v3.1, credentialed access — **not included** |
| Closed-loop SpO₂ trajectories | Simulated by `src/patient_model.py` |

MIMIC-IV v3.1 cannot be redistributed under the PhysioNet data use agreement. Only
aggregate results computed from it are included (`src/revision/*.json`,
`src/revision/mimic/cohort_summary.json`). To rebuild the real cohort you need your own
PhysioNet credentialed access; see below.

## Layout

```
mimic_kde_dataset_100000.csv   synthetic estimation dataset (100,000 samples)
src/
  anfis_pytorch/               ANFIS layers (J. F. Power, MIT licence, vendored unchanged)
  anfis_model.py               2-input ANFIS estimator: (SpO2, RR) -> setting
  anfis_model3.py              3-input ANFIS controller: (SpO2, RR, current FiO2) -> rate
  patient_model.py             simulated patient (gas exchange, shunt, optional recruitment)
  mimic_kde_generator.py       builds the synthetic dataset from the MIMIC-IV demo
  retrain_mimic.py             trains the estimators over training-subset sizes
  make_control_dataset.py      builds the controller training targets
  retrain_controller.py        trains the adjustment controller
  simulate.py, simulate_closed_loop.py, evaluate_workload.py, cohort_sampled.py
                               closed-loop simulations of the first submission
  sensitivity_recruitment.py   recruitment assumption swept and switched off
  ablation.py, check_variant_d.py   controller ablation
  robustness.py                noise, artefact, dropout, deterioration
  baselines.py                 single-split baselines
  measure_mqtt_latency.py      end-to-end control-loop latency over an MQTT broker
  controller/  retrained/      trained checkpoints
  simulation/  ablation/  baselines/   result files
  revision/                    analyses added in the revision (below)
paper_tables/make_supp_revision.py   writes the Supplementary tables from the result files
docs/                          Supplementary Materials and Extended Data (PDF)
```

## Where each result comes from

| Article | Script (in `src/`) | Result file |
|---|---|---|
| Table V, synthetic estimation (10-fold CV, 8 baselines), Suppl. Table S1, Fig. S1 | `revision/cv_estimation.py` | `revision/cv_estimation.json` |
| Table V, real-data estimation; Suppl. S6 | `revision/real_estimation.py` | `revision/real_estimation.json` |
| Table VI, closed loop on the unseen test cohort | `revision/final_closed_loop.py` | `revision/final_closed_loop.json` |
| Integral-controller tuning, target-band sweep (Section III-D, Suppl. Table S8) | `revision/control_experiments.py` | `revision/control_experiments.json` |
| Real titration quality incl. non-response breakdown (Section III-C, Suppl. S6, Table S6) | `revision/mimic_titration_quality.py` | `revision/mimic_titration_quality.json` |
| Flow and shunt in real data (Suppl. Table S7) | `revision/mimic_shunt_dynamics.py` | `revision/mimic_shunt_dynamics.json` |
| Recruitment sensitivity (Suppl. Table S2) | `sensitivity_recruitment.py` | `simulation/sensitivity_recruitment.json` |
| Controller ablation (Suppl. Table S3) | `ablation.py`, `check_variant_d.py` | `ablation/` |
| Robustness incl. the integral controller (Suppl. Table S4) | `robustness.py`, `revision/robustness_with_pi.py` | `simulation/robustness.json`, `revision/robustness_with_pi.json` |
| Pre-specified optimisation gates (Suppl. S5, Table S5) | `revision/gate_optimize_anfis.py`, `revision/gate_v2_optimize_anfis.py`, `revision/gate_v2_norecruit.py`, `revision/check_rules.py`, `revision/gate_s_safety_layer.py` | `revision/gate_*.json`, `revision/check_rules.json` |
| Checks made after the main runs: separate proportional term (Suppl. S5), time in the 88–92 % band, cohort counts and per-group R² | `revision/posthoc_checks_26Dec/*.py` | `revision/posthoc_checks_26Dec/*.txt` |
| Representative trajectory (Suppl. Fig. S2) | `evaluate_workload.py` | `simulation/representative.npz` |

Run every script from `src/`, e.g.

```bash
pip install -r requirements.txt
cd src
python revision/final_closed_loop.py
python revision/cv_estimation.py          # add --quick for a short smoke test
cd ..
python paper_tables/make_supp_revision.py  # -> paper_tables/output/
```

All scripts are seeded. Cohorts: seed 42 (first submission), 7 (tuning), 11 (gate
validation), 20261115 (final test cohort, used once).

### Name of the conventional controller

The tuned conventional controller in the article is an **integral controller**: its output
is an FiO₂ *rate* proportional to the filtered SpO₂ error, which the simulator accumulates
into the FiO₂ command. The code and result files written before December 2026 call it
"PI" (`pi_ctrl`, `robustness_with_pi`, the key `PI (kp=…)`), and there `kp` is the integral
gain *k*ᵢ of the article. These names are kept so that the recorded file hashes and the
stored results stay valid. A controller with a true proportional term is compared in
`revision/posthoc_checks_26Dec/check_cl.py`.

`check_real.py` in the same folder needs the credentialed MIMIC-IV cohort (see below).

### Pre-specified gates

Before each full optimisation run the pass criteria were written into the script header
and the file's SHA-256 hash and time were recorded in `src/revision/gate_precommit.sha256`.
The hashed files are kept unchanged; check them with

```bash
cd src/revision
shasum -a 256 -c <(grep -E '^[0-9a-f]{64}' gate_precommit.sha256)
```

`gate_optimize_anfis.py` is identical to its `AMENDMENT2` file and
`gate_v2_optimize_anfis.py` to its `AMENDMENT1` file. Gate v1 was declared void
(`check_rules.json`); gate v2 and gate S failed. All three are reported in Supplementary S5.

### Rebuilding the real cohort (MIMIC-IV v3.1)

```bash
export MIMIC_DIR=/path/to/mimiciv/3.1     # contains icu/ and hosp/
cd src
python revision/extract_hfnc_chartevents.py   # -> $MIMIC_DIR/hfnc_chartevents.csv.gz
python revision/build_mimic_cohort.py         # -> revision/mimic/hfnc_hourly.csv.gz (git-ignored)
python revision/real_estimation.py
python revision/mimic_titration_quality.py
python revision/mimic_shunt_dynamics.py
```

## Main closed-loop result

Unseen test cohort (200 patients, 2 h, target 92–96 %), simulator without the flow
recruitment term, which the real data do not support (`revision/final_closed_loop.json`):

| Strategy | Time in band, mean % | Time SpO₂ < 90 %, mean % |
|---|---|---|
| ANFIS controller | 75.2 | 11.9 |
| Integral controller (tuned on a separate cohort) | 78.5 | 11.6 |
| Manual, every 5 min | 75.6 | 12.9 |
| Manual, every 15 / 30 / 60 min | 63.3 / 51.6 / 45.2 | 18.3 / 23.3 / 26.7 |

The conventional integral controller holds the band best; the ANFIS controller matches
five-minute manual titration and outperforms titration every 15–60 minutes. With the
recruitment term switched on, the same script reproduces the first submission's setting.

## Limitations

- The closed-loop evaluation is simulation-based; no patient was treated by the controller.
- The estimator targets come from a rule-based mapping, not from recorded clinician
  settings; on real MIMIC-IV settings no model predicts Flow/FiO₂ from SpO₂ and RR
  (R² ≤ 0.034, `revision/real_estimation.json`).
- The patient model's parameters are order-of-magnitude estimates; Supplementary S2 and
  the two simulator variants show how the results depend on them.

## Licence

Code, models and synthetic data: MIT (`LICENSE`). `src/anfis_pytorch/` keeps its own MIT
licence. MIMIC-IV is subject to the PhysioNet licence and data use agreement.

## Citation

See `CITATION.cff`. A BibTeX entry and DOI will be added on publication.
