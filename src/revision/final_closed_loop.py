"""Final closed-loop table for the revised manuscript (new Table V).

Fixed BEFORE running (15 Nov 2026):
  * TEST cohort: seed 20261115, 200 patients, never used before for anything.
  * Simulators: recruitment ON (the original model) and recruitment OFF (flow has
    no effect on shunt; consistent with MIMIC-IV, mimic_shunt_dynamics.json).
    The recruitment-OFF result is the primary one.
  * Arms: ANFIS adjustment controller exactly as in the original manuscript;
    PI (first-order 1-min SpO2 filter, FiO2 channel, flow held) with kp tuned on
    the TUNING cohort (seed 7, 100 patients) separately for each simulator;
    manual titration every 5/15/30/60 min (5-point FiO2 and 5 L/min steps, 92/96 %).
  * Every automatic arm runs through the safety layer of Table (safety): actuator
    ranges and rate limits 2.2 %/min, 1.2 L/min per min. Manual steps are not
    rate-limited.
  * Measurement: noise-free and sigma = 1.5 points.
  * Metrics per patient over 2 h: % time in 92-96 %, < 90 %, > 96 %, FiO2+flow
    total variation, bedside interventions. Reported as median [IQR] and mean;
    paired Wilcoxon signed-rank of ANFIS against every other arm, with wins /
    losses / ties.

    python revision/final_closed_loop.py
"""
import json
import pathlib
import sys

import numpy as np
import torch
from scipy.stats import wilcoxon

HERE = pathlib.Path(__file__).resolve().parent
__file__ = str(HERE / "gate_v2_optimize_anfis.py")
_src = open(__file__).read()
exec(_src[:_src.index("t0 = time.time()")])          # simulator, PI, ANFIS loaders

TEST_SEED, N_TEST = 20261115, 200
KPS = (0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0)


def man_ctrl(iv):
    def c(ms, mr, f, q, st):
        k = st.get("k", 0); st["k"] = k + 1
        if k % int(round(iv / DT)) == 0:
            u = torch.where(ms < 92, 1.0, torch.where(ms > 96, -1.0, 0.0))
            st["n"] = st.get("n", torch.zeros_like(u)) + (u != 0).float()
            return 5.0 * u / DT, 5.0 * u / DT
        return torch.zeros_like(ms), torch.zeros_like(ms)
    return c


def run(P, ctrl, manual=False, seed=77):
    g = globals()
    if manual:
        g["RATE_F"], g["RATE_Q"] = 1e6, 1e6
    st_holder = {}

    def wrapped(ms, mr, f, q, st):
        st_holder["st"] = st
        return ctrl(ms, mr, f, q, st)
    S, F, Q = simulate(P, wrapped, seed, return_q=True)
    g["RATE_F"], g["RATE_Q"] = 2.2, 1.2
    S, F, Q = S.numpy(), F.numpy(), Q.numpy()
    n_int = st_holder["st"].get("n", torch.zeros(S.shape[0])).numpy() if manual else np.zeros(S.shape[0])
    return {"in_band": ((S >= 92) & (S <= 96)).mean(1) * 100, "below_90": (S < 90).mean(1) * 100,
            "above_96": (S > 96).mean(1) * 100,
            "tv": np.abs(np.diff(F, axis=1)).sum(1) + np.abs(np.diff(Q, axis=1)).sum(1),
            "interventions": n_int}


def summ(v):
    return {"median": float(np.median(v)), "q1": float(np.percentile(v, 25)),
            "q3": float(np.percentile(v, 75)), "mean": float(np.mean(v))}


out = {"test_seed": TEST_SEED, "n": N_TEST, "sims": {}}
anfis = lambda: anfis_ctrl(load_paper("fio2"), load_paper("flow"))
for simname, floor in (("recruitment_off", 1.0), ("recruitment_on", 0.60)):
    pm.SHUNT_FLOOR_FRACTION = floor
    tune = cohort(7, 100, det_frac=0.0)
    test = cohort(TEST_SEED, N_TEST, det_frac=0.0)
    out["sims"][simname] = {}
    for noise in (0.0, 1.5):
        globals()["NOISE"] = noise
        with torch.no_grad():
            kp = max(KPS, key=lambda k: np.median(run(tune, pi_ctrl(k, 0.0, 0.0, 1.0))["in_band"]))
            arms = {"ANFIS (original)": run(test, anfis()),
                    f"PI (kp={kp}, tuned)": run(test, pi_ctrl(kp, 0.0, 0.0, 1.0))}
            for iv in (5, 15, 30, 60):
                arms[f"Manual, every {iv} min"] = run(test, man_ctrl(iv), manual=True)
        a_ib = arms["ANFIS (original)"]["in_band"]
        tab = {}
        for name, r in arms.items():
            row = {k: summ(v) for k, v in r.items()}
            if name != "ANFIS (original)":
                d = a_ib - r["in_band"]
                row["anfis_vs"] = {"wins": int((d > 0).sum()), "losses": int((d < 0).sum()),
                                   "ties": int((d == 0).sum()), "median_diff": float(np.median(d)),
                                   "mean_diff": float(np.mean(d)),
                                   "p": float(wilcoxon(a_ib, r["in_band"]).pvalue) if np.any(d != 0) else 1.0}
            tab[name] = row
        out["sims"][simname][f"noise_{noise}"] = {"pi_kp": kp, "arms": tab}
        print(f"\n== {simname}, noise {noise} (PI kp tuned = {kp}) ==")
        for name, row in tab.items():
            ib = row["in_band"]; vs = row.get("anfis_vs")
            extra = (f" | ANFIS W/L/T {vs['wins']}/{vs['losses']}/{vs['ties']} mean diff {vs['mean_diff']:+.1f} p={vs['p']:.1e}"
                     if vs else "")
            print(f"  {name:<22} in-band {ib['median']:5.1f} [{ib['q1']:.1f}-{ib['q3']:.1f}] mean {ib['mean']:5.1f}"
                  f"  <90 {row['below_90']['mean']:4.1f}  >96 {row['above_96']['mean']:5.1f}"
                  f"  TV {row['tv']['median']:6.1f}  actions {row['interventions']['median']:.0f}{extra}")
(HERE / "final_closed_loop.json").write_text(json.dumps(out, indent=2))
