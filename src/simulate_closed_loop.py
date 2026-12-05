"""Closed-loop simulation: ANFIS controller vs. the rule-based manual baseline.

This produces the numbers behind the dynamic comparison (time-series table,
performance-metric table and the time-series figure). Those numbers previously
existed only as hard-coded literals in the plotting script -- no code anywhere
ran the controller against the patient model -- so they are regenerated here
from the models and the equations the manuscript actually states.

WHAT THE MANUSCRIPT SPECIFIES (implemented verbatim)
  Patient response, Sec. II-F:
      d SpO2/dt = (1/tau) * (SpO2_inf(FiO2) - SpO2),  tau = 2-5 min
      measurement delay 20-60 s
  Manual baseline, Sec. II-I:
      u = +1 if SpO2 < 92, -1 if SpO2 > 96, else 0
      FiO2 <- clip(FiO2 + 5*u, 21, 100)      every dt = 5 min
      Q    <- clip(Q    + 5*u, 30, 60)
  AI controller, Sec. II-G:
      [Q, FiO2] = f_theta([SpO2, RR]) evaluated on every incoming sample

WHAT THE MANUSCRIPT DOES NOT SPECIFY (assumptions made here, flagged for review)
  SpO2_inf(FiO2) is named but never defined. It is built from textbook
  physiology rather than fitted to any desired outcome:
    1. alveolar gas equation  PAO2 = FiO2*(Patm - PH2O) - PaCO2/R
    2. shunt equation with a fixed arteriovenous O2 content difference,
       the shunt fraction being the one free parameter -- it is calibrated
       ONLY so that the baseline state (FiO2 = 66%, the manuscript's t = 0)
       yields SpO2 = 90%, i.e. to set the patient's severity, nothing else
    3. Severinghaus inverse ODC to convert PaO2 back to saturation
  RR dynamics are likewise unspecified; RR relaxes first-order towards an
  SpO2-dependent steady state, loosely consistent with Motoyasu et al. (RR
  falling from ~27 to 23-24 breaths/min once oxygenation improves).

No parameter here was tuned to reproduce the previously reported figures.

    python simulate_closed_loop.py
"""
import json
import pathlib
import numpy as np
import torch
from scipy.optimize import brentq
from anfis_model import MyANFIS

ROOT = pathlib.Path(__file__).resolve().parent
CKPT = ROOT / "retrained"
OUT = ROOT / "simulation"
OUT.mkdir(exist_ok=True)

# ---- physiological constants ---------------------------------------------
PATM, PH2O, PACO2, RQ = 760.0, 47.0, 40.0, 0.8
HB = 12.0            # g/dL
AV_DIFF = 5.0        # mL O2/dL, fixed arteriovenous content difference
SPO2_BASELINE = 90.0  # manuscript's t = 0 state
FIO2_BASELINE = 66.0

# ---- simulation settings --------------------------------------------------
DT = 10.0 / 60.0     # integration step, minutes
DURATION = 45.0      # minutes
TAU_SPO2 = 3.0       # min, midpoint of the stated 2-5 min
TAU_RR = 5.0         # min
SENSOR_DELAY = 0.5   # min, midpoint of the stated 20-60 s
MANUAL_INTERVAL = 5.0
Q0 = 48.0            # manuscript's t = 0 flow
RR0 = 28.0


def severinghaus_sat(pao2):
    """Inverse oxyhaemoglobin dissociation curve, fraction in [0, 1]."""
    return 1.0 / (23400.0 / (pao2 ** 3 + 150.0 * pao2) + 1.0)


def pao2_from_sat(sat):
    """Invert the ODC numerically."""
    return brentq(lambda p: severinghaus_sat(p) - sat, 1e-3, 700.0)


def spo2_inf(fio2_pct, shunt):
    """Steady-state SpO2 (%) for an inspired fraction, via shunt physiology."""
    pao2_alv = fio2_pct / 100.0 * (PATM - PH2O) - PACO2 / RQ
    pao2_alv = max(pao2_alv, 1.0)
    cc = 1.34 * HB * severinghaus_sat(pao2_alv) + 0.003 * pao2_alv
    # Ca = Cc - shunt*(Cc - Cv) with Cv = Ca - AV_DIFF  =>  solve for Ca
    ca = cc - AV_DIFF * shunt / (1.0 - shunt)
    sat = np.clip(ca / (1.34 * HB), 0.0, 1.0)
    return float(np.clip(sat * 100.0, 0.0, 100.0))


# calibrate the shunt fraction to the patient's baseline severity only
SHUNT = brentq(lambda s: spo2_inf(FIO2_BASELINE, s) - SPO2_BASELINE, 0.01, 0.60)
print(f"shunt fraction calibrated to baseline: {SHUNT*100:.1f}%  "
      f"(SpO2_inf at FiO2 {FIO2_BASELINE:.0f}% = {spo2_inf(FIO2_BASELINE, SHUNT):.1f}%)")


def rr_inf(spo2):
    return float(np.clip(28.0 - 0.6 * (spo2 - 90.0), 12.0, 35.0))


def load(target):
    m = MyANFIS()
    m.load_state_dict(torch.load(CKPT / f"anfis_{target}_n70000.pt", map_location="cpu"))
    m.eval()
    return m


MF, MO = load("flow"), load("fio2")


def ai_command(spo2, rr):
    x = torch.tensor([[float(spo2), float(rr)]], dtype=torch.float32)
    with torch.no_grad():
        return float(MF(x).item()), float(MO(x).item())


def run(mode):
    n = int(DURATION / DT) + 1
    delay_steps = max(int(round(SENSOR_DELAY / DT)), 1)
    t = np.arange(n) * DT
    spo2 = np.zeros(n); rr = np.zeros(n); fio2 = np.zeros(n); q = np.zeros(n)
    spo2[0], rr[0], fio2[0], q[0] = SPO2_BASELINE, RR0, FIO2_BASELINE, Q0
    hist = [SPO2_BASELINE] * delay_steps          # delayed monitor readings
    hist_rr = [RR0] * delay_steps
    last_manual = -MANUAL_INTERVAL

    for k in range(1, n):
        meas_spo2, meas_rr = hist[-delay_steps], hist_rr[-delay_steps]

        if mode == "ai":
            q[k], fio2[k] = ai_command(meas_spo2, meas_rr)
            q[k] = float(np.clip(q[k], 30.0, 60.0))
            fio2[k] = float(np.clip(fio2[k], 21.0, 100.0))
        else:
            if t[k] - last_manual >= MANUAL_INTERVAL - 1e-9:
                u = 1 if meas_spo2 < 92.0 else (-1 if meas_spo2 > 96.0 else 0)
                fio2[k] = float(np.clip(fio2[k - 1] + 5.0 * u, 21.0, 100.0))
                q[k] = float(np.clip(q[k - 1] + 5.0 * u, 30.0, 60.0))
                last_manual = t[k]
            else:
                fio2[k], q[k] = fio2[k - 1], q[k - 1]

        target = spo2_inf(fio2[k], SHUNT)
        spo2[k] = spo2[k - 1] + DT / TAU_SPO2 * (target - spo2[k - 1])
        rr[k] = rr[k - 1] + DT / TAU_RR * (rr_inf(spo2[k]) - rr[k - 1])
        hist.append(spo2[k]); hist_rr.append(rr[k])

    return {"t": t, "spo2": spo2, "rr": rr, "fio2": fio2, "q": q}


def first_time(t, series, predicate):
    idx = np.where(predicate(series))[0]
    return float(t[idx[0]]) if len(idx) else None


def metrics(r):
    t, spo2, fio2, q = r["t"], r["spo2"], r["fio2"], r["q"]
    t92 = first_time(t, spo2, lambda s: s >= 92.0)
    t97 = first_time(t, spo2, lambda s: s >= 97.0)
    overshoot = float(max(0.0, fio2.max() - 65.0))
    # settling: last time SpO2 leaves the 92-100% band for good
    outside = np.where(spo2 < 92.0)[0]
    settle = float(t[outside[-1] + 1]) if len(outside) and outside[-1] + 1 < len(t) else 0.0
    dev = float(np.abs(np.clip(q, None, 47.0) - np.clip(q, 45.0, None)).mean())
    dev = float(np.mean([0.0 if 45.0 <= v <= 47.0 else min(abs(v - 45.0), abs(v - 47.0)) for v in q]))
    return {"t_spo2_92_min": t92, "t_spo2_97_min": t97,
            "fio2_overshoot_above_65_pct": overshoot,
            "settling_time_min": settle,
            "mean_flow_deviation_from_45_47_Lmin": dev,
            "final_spo2": float(spo2[-1]), "final_fio2": float(fio2[-1]),
            "final_flow": float(q[-1])}


ai, mn = run("ai"), run("manual")
res = {"assumptions": {"tau_spo2_min": TAU_SPO2, "tau_rr_min": TAU_RR,
                       "sensor_delay_min": SENSOR_DELAY, "dt_min": DT,
                       "shunt_fraction": SHUNT, "hb_g_dl": HB,
                       "av_content_diff_ml_dl": AV_DIFF,
                       "manual_interval_min": MANUAL_INTERVAL,
                       "manual_step_fio2_pct": 5.0, "manual_step_flow_Lmin": 5.0},
       "ai": metrics(ai), "manual": metrics(mn)}

SAMPLE_T = [0, 5, 10, 15, 20, 30, 45]
rows = []
for tt in SAMPLE_T:
    i = int(round(tt / DT))
    rows.append({"t": tt,
                 "spo2_ai": round(float(ai["spo2"][i]), 1),
                 "spo2_manual": round(float(mn["spo2"][i]), 1),
                 "fio2_ai": round(float(ai["fio2"][i]), 1),
                 "fio2_manual": round(float(mn["fio2"][i]), 1),
                 "flow_ai": round(float(ai["q"][i]), 1),
                 "flow_manual": round(float(mn["q"][i]), 1)})
res["timeseries"] = rows

np.savez(OUT / "trajectories.npz",
         t=ai["t"], spo2_ai=ai["spo2"], spo2_mn=mn["spo2"],
         fio2_ai=ai["fio2"], fio2_mn=mn["fio2"], q_ai=ai["q"], q_mn=mn["q"])
(OUT / "results.json").write_text(json.dumps(res, indent=2))

print(f"\n{'t(min)':>7} {'SpO2 AI':>8} {'SpO2 Man':>9} {'FiO2 AI':>8} "
      f"{'FiO2 Man':>9} {'Flow AI':>8} {'Flow Man':>9}")
for r in rows:
    print(f"{r['t']:>7} {r['spo2_ai']:>8} {r['spo2_manual']:>9} {r['fio2_ai']:>8} "
          f"{r['fio2_manual']:>9} {r['flow_ai']:>8} {r['flow_manual']:>9}")
print("\nmetrics:")
for k in res["ai"]:
    print(f"  {k:<40} AI={res['ai'][k]}   manual={res['manual'][k]}")
print(f"\nwrote {OUT}/results.json and trajectories.npz")
