"""Build the training set for the error-driven ANFIS controller.

Inputs  : SpO2, RR (taken from the MIMIC-KDE dataset, i.e. resampled from real
          MIMIC-IV pairs) and the FiO2 the patient is currently receiving,
          sampled over the clinically usable range.
Targets : the rate at which a clinician would adjust FiO2 and flow, in %/min
          and (L/min)/min.

    ⚠️ DRAFT RULE -- the coefficients below are a first proposal and have NOT
    been signed off. The clinicians approved the *approach* (condition the
    recommendation on the current setting, and output an adjustment rather than
    an absolute setting). The numbers here still need their review before any
    of this reaches the manuscript.

Rationale for the shape of the rule:
  * error e = 94 - SpO2, i.e. distance from the middle of the 92-96% target band
  * escalation is faster than weaning, as in normal practice (a hypoxic patient
    is corrected quickly; oxygen is withdrawn cautiously)
  * a high respiratory rate calls for more flow, which is what drives dead-space
    washout and work of breathing, more than it calls for FiO2
  * the FiO2 response is tapered as FiO2 approaches its ceiling: above ~80% the
    marginal benefit falls and flow is preferred
"""
import numpy as np
import pandas as pd
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent
SRC = ROOT.parent / "mimic_kde_dataset_100000.csv"
OUT = ROOT / "control_dataset_100000.csv"

RNG = np.random.default_rng(42)
# deadband rather than a single set-point: escalate below 92%, wean above 96%,
# hold inside the band. These are the same thresholds the manual baseline uses
# (Sec. II-I), so the two controllers aim at the same clinical target and differ
# only in how they get there. Chasing a single mid-band set-point instead makes
# the controller keep escalating at 93% and drives FiO2 towards its ceiling.
SPO2_LOW, SPO2_HIGH = 92.0, 96.0


def _err(spo2):
    """Signed distance outside the 92-96% band; zero inside it."""
    return np.where(spo2 < SPO2_LOW, SPO2_LOW - spo2,
                    np.where(spo2 > SPO2_HIGH, SPO2_HIGH - spo2, 0.0))


def rate_fio2(spo2, rr, fio2):
    e = _err(spo2)
    # weaning is scaled by how much there is to wean: a patient sitting at 98%
    # on 80% FiO2 should come down briskly, one at 98% on 25% has little to give
    headroom = np.clip((fio2 - 21.0) / 40.0, 0.0, 1.0)
    # while the patient is still below the band, escalation does not fade out as
    # the error shrinks: protocols keep stepping until the target is reached
    # (the manual baseline uses a fixed 5% step for the same reason). Above the
    # band, weaning stays gentle and proportional.
    # Both directions keep a minimum rate while outside the band, so the loop
    # converges in finite time instead of creeping. Weaning is brisk while there
    # is headroom -- a patient at 98% on 70% FiO2 is coming down in real steps --
    # and fades out as FiO2 approaches room air.
    escalate = np.maximum(0.55 * e, np.where(e > 0, 0.90, 0.0))
    wean = -(0.45 * np.abs(e) + 0.60) * headroom
    base = np.where(e >= 0, escalate, wean)
    base = base + 0.04 * np.maximum(rr - 24.0, 0.0) * (e > 0)  # distress, only when below band
    taper = 1.0 - 0.5 * np.clip((fio2 - 80.0) / 20.0, 0.0, 1.0)
    r = base * taper
    r = np.where(fio2 >= 100.0, np.minimum(r, 0.0), r)    # cannot exceed 100%
    r = np.where(fio2 <= 21.0, np.maximum(r, 0.0), r)
    return np.clip(r, -1.6, 2.2)


def rate_flow(spo2, rr, fio2):
    e = _err(spo2)
    # Flow is escalated for respiratory distress while the patient is below the
    # band, and withdrawn once they are at or above it. The RR reference is 25,
    # not 22: a patient stabilised on HFNC settles at 23-24 breaths/min (Motoyasu
    # et al.), so a lower reference would call for more flow indefinitely and
    # leave the patient on maximal recruitment -- which is what kept the earlier
    # version permanently hyperoxic.
    distress = 0.10 * np.maximum(rr - 25.0, 0.0) * (e > 0)
    r = 0.14 * e + distress - 0.30 * (e <= 0)
    boost = 0.20 * np.clip((fio2 - 80.0) / 20.0, 0.0, 1.0) * np.maximum(e, 0.0)
    return np.clip(r + boost, -1.0, 1.2)


d = pd.read_csv(SRC)
n = len(d)
spo2 = d["SpO2"].to_numpy(dtype=float)
rr = d["RR"].to_numpy(dtype=float)
# current FiO2: uniform over the usable range, independent of the pair, so the
# model sees every (state, current-setting) combination
fio2 = RNG.uniform(21.0, 100.0, n)

y_f = rate_fio2(spo2, rr, fio2) + RNG.normal(0, 0.05, n)
y_q = rate_flow(spo2, rr, fio2) + RNG.normal(0, 0.04, n)

out = pd.DataFrame({"SpO2": spo2.round(1), "RR": rr.round(0).astype(int),
                    "FiO2cur": fio2.round(1),
                    "rate_fio2": y_f.round(4), "rate_flow": y_q.round(4)})
out.to_csv(OUT, index=False)
print(f"wrote {OUT.name}: {len(out)} rows")
print(out.describe().loc[["min", "max", "mean"]].round(2).to_string())

print("\nsanity — what the rule prescribes at representative states:")
print(f"{'SpO2':>5}{'RR':>5}{'FiO2':>6} | {'dFiO2/min':>10}{'dFlow/min':>10}")
for s, r, f in [(90, 28, 66), (90, 28, 30), (88, 32, 90), (94, 20, 50),
                (98, 16, 80), (98, 16, 25)]:
    print(f"{s:>5}{r:>5}{f:>6} | {rate_fio2(np.array([s]),np.array([r]),np.array([f]))[0]:>10.2f}"
          f"{rate_flow(np.array([s]),np.array([r]),np.array([f]))[0]:>10.2f}")
