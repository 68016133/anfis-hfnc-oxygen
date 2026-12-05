"""Sampled virtual cohort, replacing the 4x3 design grid.

The earlier cohort crossed four shunt fractions with three recruitment time
constants. Reporting a mean and standard deviation over such a grid describes
the range that was deliberately chosen, not any statistical uncertainty, so the
spread was not interpretable. Here 200 patients are drawn from distributions
over every parameter the model exposes, and results are reported as medians with
interquartile ranges, together with paired comparisons on the same patients.

Sampled per patient:
  shunt fraction        U(0.20, 0.45)      severity at presentation
  recruitment constant  logU(8, 40) min    how fast high flow opens the lung
  SpO2 time constant    U(2, 5) min        the range the manuscript states
  sensor delay          U(20, 60) s        the range the manuscript states
  initial FiO2          U(50, 80) %        the setting the patient arrives on
  initial flow          U(40, 60) L/min

The first two have no population data behind them and are stated priors over
plausible severity rather than measured distributions; the next two are the
ranges given in Section II-F.

    python cohort_sampled.py
"""
import json
import pathlib
import numpy as np
import torch
from scipy.stats import wilcoxon
import patient_model as pm
from anfis_model3 import MyANFIS3

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "simulation"
OUT.mkdir(exist_ok=True)

SEED, N_PATIENTS = 42, 200
DT, DURATION, BAND = 10.0 / 60.0, 120.0, (92.0, 96.0)
MANUAL_INTERVALS = (5.0, 15.0, 30.0, 60.0)


def _load(t):
    m = MyANFIS3(outname=f"rate_{t}")
    m.load_state_dict(torch.load(ROOT / "controller" / f"ctrl_{t}.pt", map_location="cpu"))
    m.eval()
    return m


C_FIO2, C_FLOW = _load("fio2"), _load("flow")


def rate_cmd(spo2, rr, fio2):
    x = torch.tensor([[float(spo2), float(rr), float(fio2)]], dtype=torch.float32)
    with torch.no_grad():
        return float(C_FIO2(x).item()), float(C_FLOW(x).item())


def simulate(p, mode, interval=5.0):
    steps = int(DURATION / DT) + 1
    d = max(int(round(p["delay_min"] / DT)), 1)
    t = np.arange(steps) * DT
    spo2 = np.zeros(steps); fio2 = np.zeros(steps); q = np.zeros(steps)
    sh = p["shunt"]
    smin = sh * pm.SHUNT_FLOOR_FRACTION
    s = pm.spo2_inf(p["fio2_0"], sh)
    r = pm.rr_inf(s)
    spo2[0], fio2[0], q[0] = s, p["fio2_0"], p["flow_0"]
    hs, hr = [s] * d, [r] * d
    last, n_int = -interval, 0
    for k in range(1, steps):
        ms, mr = hs[-d], hr[-d]
        if mode == "manual":
            if t[k] - last >= interval - 1e-9:
                u = 1 if ms < BAND[0] else (-1 if ms > BAND[1] else 0)
                if u != 0:
                    n_int += 1
                fio2[k] = np.clip(fio2[k - 1] + 5.0 * u, 21.0, 100.0)
                q[k] = np.clip(q[k - 1] + 5.0 * u, 30.0, 60.0)
                last = t[k]
            else:
                fio2[k], q[k] = fio2[k - 1], q[k - 1]
        else:
            rf, rq = rate_cmd(ms, mr, fio2[k - 1])
            fio2[k] = np.clip(fio2[k - 1] + rf * DT, 21.0, 100.0)
            q[k] = np.clip(q[k - 1] + rq * DT, 30.0, 60.0)
        sh = sh - DT / p["tau_recruit"] * (sh - smin) * pm.washout(q[k])
        s = s + DT / p["tau_spo2"] * (pm.spo2_inf(fio2[k], sh) - s)
        r = r + DT / pm.TAU_RR * (pm.rr_inf(s) - r)
        spo2[k] = s
        hs.append(s); hr.append(r)
    return {"in_band": float(((spo2 >= BAND[0]) & (spo2 <= BAND[1])).mean() * 100),
            "hypox": float((spo2 < BAND[0]).mean() * 100),
            "hyperox": float((spo2 > BAND[1]).mean() * 100),
            "interventions": n_int}


rng = np.random.default_rng(SEED)
patients = [{"shunt": float(rng.uniform(0.20, 0.45)),
             "tau_recruit": float(np.exp(rng.uniform(np.log(8), np.log(40)))),
             "tau_spo2": float(rng.uniform(2.0, 5.0)),
             "delay_min": float(rng.uniform(20, 60) / 60.0),
             "fio2_0": float(rng.uniform(50, 80)),
             "flow_0": float(rng.uniform(40, 60))} for _ in range(N_PATIENTS)]

print(f"simulating {N_PATIENTS} sampled patients x {1 + len(MANUAL_INTERVALS)} strategies ...")
arms = {"ANFIS, autonomous": [simulate(p, "ai") for p in patients]}
for iv in MANUAL_INTERVALS:
    arms[f"Manual, every {int(iv)} min"] = [simulate(p, "manual", iv) for p in patients]


def q123(vals):
    a = np.array(vals)
    return [round(float(np.percentile(a, 50)), 1),
            round(float(np.percentile(a, 25)), 1),
            round(float(np.percentile(a, 75)), 1)]


summary = {}
print(f"\n{'strategy':<22}{'in band, median [IQR]':>26}{'hypox':>16}{'hyperox':>16}{'actions':>10}")
print("-" * 92)
for name, res in arms.items():
    ib, hy, hx = ([r["in_band"] for r in res], [r["hypox"] for r in res],
                  [r["hyperox"] for r in res])
    acts = [r["interventions"] for r in res]
    m = q123(ib); h = q123(hy); x = q123(hx); a = q123(acts)
    summary[name] = {"in_band": m, "hypoxaemia": h, "hyperoxaemia": x, "interventions": a}
    print(f"{name:<22}{m[0]:>10.1f} [{m[1]:.1f}-{m[2]:.1f}]"
          f"{h[0]:>9.1f} [{h[1]:.1f}-{h[2]:.1f}]"
          f"{x[0]:>9.1f} [{x[1]:.1f}-{x[2]:.1f}]{a[0]:>10.1f}")

print("\npaired comparison against the controller (same patients, Wilcoxon signed-rank)")
ai = np.array([r["in_band"] for r in arms["ANFIS, autonomous"]])
for name in list(arms)[1:]:
    other = np.array([r["in_band"] for r in arms[name]])
    diff = ai - other
    stat, pval = wilcoxon(ai, other)
    won = int((diff > 0).sum())
    summary[name]["vs_anfis"] = {
        "median_difference": round(float(np.median(diff)), 1),
        "patients_controller_better": won,
        "p_value": float(pval)}
    print(f"  vs {name:<22} median difference {np.median(diff):+6.1f} points, "
          f"controller better in {won}/{N_PATIENTS}, p = {pval:.2e}")

(OUT / "cohort_sampled.json").write_text(json.dumps(
    {"n_patients": N_PATIENTS, "seed": SEED, "duration_min": DURATION, "band": BAND,
     "priors": {"shunt": "U(0.20,0.45)", "tau_recruit_min": "logU(8,40)",
                "tau_spo2_min": "U(2,5)", "sensor_delay_s": "U(20,60)",
                "initial_fio2_pct": "U(50,80)", "initial_flow_lpm": "U(40,60)"},
     "summary": summary}, indent=2))
print(f"\nwrote {OUT}/cohort_sampled.json")
