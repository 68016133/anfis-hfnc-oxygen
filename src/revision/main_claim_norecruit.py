"""Does the paper's main closed-loop claim (ANFIS adjustment controller vs manual
titration, Table V) survive when flow recruitment is switched off, as real MIMIC-IV
data suggest? Same 200-patient cohort (seed 42), clean and noisy measurement."""
import json, pathlib, sys
import numpy as np, torch
from scipy.stats import wilcoxon
HERE = pathlib.Path(__file__).resolve().parent
__file__ = str(HERE / "gate_v2_optimize_anfis.py")
src = open(__file__).read(); exec(src[:src.index("t0 = time.time()")])
out = {}
for rec_name, floor in (("recruitment ON (paper)", 0.60), ("recruitment OFF (data-consistent)", 1.0)):
    pm.SHUNT_FLOOR_FRACTION = floor
    P = cohort(42, 200, det_frac=0.0)
    for noise in (0.0, 1.5):
        globals()["NOISE"] = noise
        arms = {}
        with torch.no_grad():
            arms["ANFIS (paper)"] = simulate(P, anfis_ctrl(load_paper("fio2"), load_paper("flow")), 77, return_q=True)
            arms["PI kp0.5 filter1"] = simulate(P, pi_ctrl(0.5, 0.0, 0.0, 1.0), 77, return_q=True)
            for iv in (5, 15, 30, 60):
                def man(ms, mr, f, q, st, iv=iv):
                    k = st.get("k", 0); st["k"] = k + 1
                    if k % int(iv / DT) == 0:
                        u = torch.where(ms < 92, 1.0, torch.where(ms > 96, -1.0, 0.0))
                        return 5.0 * u / DT, 5.0 * u / DT       # one 5-point step this tick
                    return torch.zeros_like(ms), torch.zeros_like(ms)
                globals()["RATE_F"], globals()["RATE_Q"] = 1e6, 1e6   # a nurse's 5-point step is not rate-limited
                arms[f"Manual {iv} min"] = simulate(P, man, 77, return_q=True)
                globals()["RATE_F"], globals()["RATE_Q"] = 2.2, 1.2
        key = f"{rec_name}, noise {noise}"
        out[key] = {}
        ib_ai = ((arms["ANFIS (paper)"][0] >= 92) & (arms["ANFIS (paper)"][0] <= 96)).float().mean(1).numpy() * 100
        print(f"\n{key}")
        for n, (S, F, Q) in arms.items():
            ib = ((S >= 92) & (S <= 96)).float().mean(1).numpy() * 100
            lo = (S < 90).float().mean(1).numpy() * 100
            hi = (S > 96).float().mean(1).numpy() * 100
            row = {"in_band": float(np.median(ib)), "iqr": [float(np.percentile(ib, 25)), float(np.percentile(ib, 75))],
                   "below_90": float(np.median(lo)), "above_96": float(np.median(hi))}
            if n != "ANFIS (paper)":
                d = ib_ai - ib
                row.update(anfis_worse=int((d < 0).sum()), ties=int((d == 0).sum()), mean_in_band=float(ib.mean()),
                           anfis_mean_in_band=float(ib_ai.mean()))
                row.update(anfis_minus=float(np.median(d)), anfis_better=int((d > 0).sum()),
                           p=float(wilcoxon(ib_ai, ib).pvalue) if np.any(d != 0) else 1.0)
            out[key][n] = row
            extra = (f"  mean {row['mean_in_band']:.1f} vs ANFIS {row['anfis_mean_in_band']:.1f} | ANFIS W/L/T {row['anfis_better']}/{row['anfis_worse']}/{row['ties']}"
                     if n != "ANFIS (paper)" else "")
            print(f"  {n:<18} in-band {row['in_band']:5.1f} [{row['iqr'][0]:.1f}-{row['iqr'][1]:.1f}]  <90 {row['below_90']:4.1f}  >96 {row['above_96']:5.1f}{extra}")
(HERE / "main_claim_norecruit.json").write_text(json.dumps(out, indent=2))
