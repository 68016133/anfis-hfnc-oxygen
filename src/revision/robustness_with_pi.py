"""[REVISION copy of robustness.py] -- adds the tuned PI baseline as a third arm
(R2-4 / R3-5), gains read from revision/control_experiments.json. Original
robustness.py is unchanged.

Robustness of the closed-loop controller to imperfect signals.

Everything reported so far assumes a clean, uninterrupted measurement. Four
degradations are applied here, to both arms equally -- a nurse reading the
monitor sees the same artefact the controller does:

  clean         reference, no degradation
  noise         Gaussian noise on the measured SpO2, sigma = 1.5 points
  artefact      a 30 s window every ~20 min in which the reading collapses by
                15-25 points, as under motion or poor perfusion
  dropout       the measurement stops arriving for 5 min at a random time;
                both arms hold the last value they received
  deterioration the shunt fraction rises by 0.10 at t = 60 min

A fifth column reports control effort as the total variation of the FiO2
setting, the summed absolute change over the run. A controller that tracks
noise will show a large total variation even when its band occupancy looks
acceptable, and that matters clinically.

    python robustness.py
"""
import json
import pathlib
import numpy as np
import sys
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import patient_model as pm  # noqa: E402
from anfis_model3 import MyANFIS3  # noqa: E402
OUT = ROOT / "revision"
_g = json.loads((OUT / "control_experiments.json").read_text())["pi_baseline_92_96"]["gains"]
KP, KI, KQ = _g["kp"], _g["ki"], _g["kq"]
OUT.mkdir(exist_ok=True)

SEED, N_PATIENTS = 42, 200
DT, DURATION, BAND = 10.0 / 60.0, 120.0, (92.0, 96.0)
MANUAL_INTERVALS = (5.0, 30.0)
NOISE_SD = 1.5
ARTEFACT_EVERY, ARTEFACT_LEN = 20.0, 0.5     # minutes
DROPOUT_LEN = 5.0                             # minutes
DETERIORATION_AT, DETERIORATION_STEP = 60.0, 0.10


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


def simulate(p, mode, scenario, interval=5.0, rng=None):
    steps = int(DURATION / DT) + 1
    d = max(int(round(p["delay_min"] / DT)), 1)
    t = np.arange(steps) * DT
    spo2 = np.zeros(steps); fio2 = np.zeros(steps); q = np.zeros(steps)
    sh = p["shunt"]; smin = sh * pm.SHUNT_FLOOR_FRACTION
    s = pm.spo2_inf(p["fio2_0"], sh); r = pm.rr_inf(s)
    spo2[0], fio2[0], q[0] = s, p["fio2_0"], p["flow_0"]
    hs, hr = [s] * d, [r] * d
    last, n_int = -interval, 0
    integ = 0.0
    drop_start = rng.uniform(10.0, DURATION - DROPOUT_LEN - 10.0) if scenario == "dropout" else None
    held = None
    for k in range(1, steps):
        now = t[k]
        ms, mr = hs[-d], hr[-d]

        if scenario == "noise":
            ms = ms + rng.normal(0.0, NOISE_SD)
        elif scenario == "artefact":
            phase = now % ARTEFACT_EVERY
            if phase < ARTEFACT_LEN:
                ms = ms - rng.uniform(15.0, 25.0)
        elif scenario == "dropout":
            if drop_start <= now < drop_start + DROPOUT_LEN:
                if held is None:
                    held = (ms, mr)
                ms, mr = held
            else:
                held = None
        ms = float(np.clip(ms, 50.0, 100.0))

        if mode == "manual":
            if now - last >= interval - 1e-9:
                u = 1 if ms < BAND[0] else (-1 if ms > BAND[1] else 0)
                if u != 0:
                    n_int += 1
                fio2[k] = np.clip(fio2[k - 1] + 5.0 * u, 21.0, 100.0)
                q[k] = np.clip(q[k - 1] + 5.0 * u, 30.0, 60.0)
                last = now
            else:
                fio2[k], q[k] = fio2[k - 1], q[k - 1]
        elif mode == "pi":
            e = 94.0 - ms
            f0 = fio2[k - 1]
            if not ((f0 >= 100.0 and e > 0) or (f0 <= 21.0 and e < 0)):
                integ += e * DT
            fio2[k] = np.clip(f0 + (KP * e + KI * integ) * DT, 21.0, 100.0)
            q[k] = np.clip(q[k - 1] + KQ * e * DT, 30.0, 60.0)
        else:
            rf, rq = rate_cmd(ms, mr, fio2[k - 1])
            fio2[k] = np.clip(fio2[k - 1] + rf * DT, 21.0, 100.0)
            q[k] = np.clip(q[k - 1] + rq * DT, 30.0, 60.0)

        if scenario == "deterioration" and abs(now - DETERIORATION_AT) < DT / 2:
            sh = min(sh + DETERIORATION_STEP, 0.60)
            smin = sh * pm.SHUNT_FLOOR_FRACTION
        sh = sh - DT / p["tau_recruit"] * (sh - smin) * pm.washout(q[k])
        s = s + DT / p["tau_spo2"] * (pm.spo2_inf(fio2[k], sh) - s)
        r = r + DT / pm.TAU_RR * (pm.rr_inf(s) - r)
        spo2[k] = s
        hs.append(s); hr.append(r)

    return {"in_band": float(((spo2 >= BAND[0]) & (spo2 <= BAND[1])).mean() * 100),
            "hypox": float((spo2 < BAND[0]).mean() * 100),
            "hyperox": float((spo2 > BAND[1]).mean() * 100),
            "tv_fio2": float(np.abs(np.diff(fio2)).sum()),
            "interventions": n_int}


base = np.random.default_rng(SEED)
patients = [{"shunt": float(base.uniform(0.20, 0.45)),
             "tau_recruit": float(np.exp(base.uniform(np.log(8), np.log(40)))),
             "tau_spo2": float(base.uniform(2.0, 5.0)),
             "delay_min": float(base.uniform(20, 60) / 60.0),
             "fio2_0": float(base.uniform(50, 80)),
             "flow_0": float(base.uniform(40, 60))} for _ in range(N_PATIENTS)]

SCENARIOS = ("clean", "noise", "artefact", "dropout", "deterioration")
arms = [("ANFIS", "ai", None), ("PI (tuned)", "pi", None)] + [(f"manual {int(iv)}min", "manual", iv) for iv in MANUAL_INTERVALS]
results = {}

print(f"{N_PATIENTS} patients x {len(SCENARIOS)} scenarios x {len(arms)} strategies\n")
print(f"{'scenario':<15}{'strategy':<14}{'in band':>18}{'hypox':>8}{'hyperox':>9}{'TV FiO2':>10}")
print("-" * 74)
for sc in SCENARIOS:
    results[sc] = {}
    for label, mode, iv in arms:
        rng = np.random.default_rng(SEED + 1)   # same disturbance draw for every arm
        res = [simulate(p, mode, sc, iv or 5.0, rng) for p in patients]
        ib = np.array([r["in_band"] for r in res])
        med = [round(float(np.percentile(ib, x)), 1) for x in (50, 25, 75)]
        row = {"in_band": med,
               "hypoxaemia": round(float(np.median([r["hypox"] for r in res])), 1),
               "hyperoxaemia": round(float(np.median([r["hyperox"] for r in res])), 1),
               "tv_fio2": round(float(np.median([r["tv_fio2"] for r in res])), 1)}
        results[sc][label] = row
        print(f"{sc:<15}{label:<14}{med[0]:>8.1f} [{med[1]:.1f}-{med[2]:.1f}]"
              f"{row['hypoxaemia']:>8.1f}{row['hyperoxaemia']:>9.1f}{row['tv_fio2']:>10.1f}")
    print()

(OUT / "robustness_with_pi.json").write_text(json.dumps(
    {"n_patients": N_PATIENTS, "seed": SEED, "duration_min": DURATION, "band": BAND,
     "settings": {"noise_sd_points": NOISE_SD, "artefact_every_min": ARTEFACT_EVERY,
                  "artefact_len_min": ARTEFACT_LEN, "dropout_len_min": DROPOUT_LEN,
                  "deterioration_at_min": DETERIORATION_AT,
                  "deterioration_shunt_step": DETERIORATION_STEP},
     "results": results}, indent=2))
print(f"wrote {OUT}/robustness_with_pi.json")
