"""Revision experiments for the closed-loop task (OJEMB-00161-2026, major revision).

R1-8   How were the 92% / 96% thresholds chosen, and how do other targets compare?
       The titration rule is regenerated for four SpO2 target bands, the ANFIS
       adjustment controller is retrained on each, and every band is run on the
       same 200-patient cohort as Table V, against manual titration aimed at the
       same band. Bands:
         88-92  hypercapnic-risk target (BTS 2017)
         90-94
         92-96  target used in the paper (TSANZ 2015 / BTS lower bound)
         94-98  BTS 2017 target for patients not at risk of hypercapnia
       Because "time in band" is measured against a different band each time, the
       comparison also reports band-independent safety outcomes: time below 88%
       and below 90%, time above 98%, and mean FiO2 (oxygen exposure).

R2-4 / R3-5
       A conventional controller as a baseline: a discrete PI controller on FiO2
       (set-point = mid-band) with a proportional flow channel, anti-windup and
       the same actuator limits. Gains are tuned on a SEPARATE tuning cohort
       (seed 7, 100 patients) by grid search on time in band, then frozen and
       evaluated on the main cohort -- the same treatment the ANFIS rule received.

Patient cohort, simulator, priors and manual baseline are identical to
cohort_sampled.py (seed 42, 200 patients, 2 h, 10 s step).

    python revision/control_experiments.py [--quick]
"""
import itertools
import json
import pathlib
import sys
import time

import numpy as np
import torch
import torch.optim as optim
from scipy.stats import wilcoxon

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import patient_model as pm  # noqa: E402
from anfis_model3 import MyANFIS3  # noqa: E402

OUT = ROOT / "revision"
QUICK = "--quick" in sys.argv
SEED = 42
N_PATIENTS = 40 if QUICK else 200
N_TUNE = 20 if QUICK else 100
DT, DURATION = 10.0 / 60.0, 120.0
MAX_EPOCHS, PATIENCE, LR = (400 if QUICK else 3000), 150, 0.01
BANDS = [(88.0, 92.0), (90.0, 94.0), (92.0, 96.0), (94.0, 98.0)]
MANUAL_INTERVALS = (5.0, 15.0, 30.0)
KDE = ROOT.parent / "mimic_kde_dataset_100000.csv"


# ------------------------------------------------ titration rule, by band ----
# Identical to make_control_dataset.py except that the band is a parameter.
def make_rule(lo, hi):
    def err(s):
        return np.where(s < lo, lo - s, np.where(s > hi, hi - s, 0.0))

    def rate_fio2(s, rr, f):
        e = err(s)
        headroom = np.clip((f - 21.0) / 40.0, 0.0, 1.0)
        escalate = np.maximum(0.55 * e, np.where(e > 0, 0.90, 0.0))
        wean = -(0.45 * np.abs(e) + 0.60) * headroom
        base = np.where(e >= 0, escalate, wean)
        base = base + 0.04 * np.maximum(rr - 24.0, 0.0) * (e > 0)
        r = base * (1.0 - 0.5 * np.clip((f - 80.0) / 20.0, 0.0, 1.0))
        r = np.where(f >= 100.0, np.minimum(r, 0.0), r)
        r = np.where(f <= 21.0, np.maximum(r, 0.0), r)
        return np.clip(r, -1.6, 2.2)

    def rate_flow(s, rr, f):
        e = err(s)
        distress = 0.10 * np.maximum(rr - 25.0, 0.0) * (e > 0)
        r = 0.14 * e + distress - 0.30 * (e <= 0)
        boost = 0.20 * np.clip((f - 80.0) / 20.0, 0.0, 1.0) * np.maximum(e, 0.0)
        return np.clip(r + boost, -1.0, 1.2)

    return rate_fio2, rate_flow


def build_dataset(lo, hi):
    rng = np.random.default_rng(42)
    d = np.genfromtxt(KDE, delimiter=",", names=True)
    s, rr = d["SpO2"].astype(float), d["RR"].astype(float)
    f = rng.uniform(21.0, 100.0, len(s))
    rf, rq = make_rule(lo, hi)
    yf = rf(s, rr, f) + rng.normal(0, 0.05, len(s))
    yq = rq(s, rr, f) + rng.normal(0, 0.04, len(s))
    X = np.column_stack([s.round(1), rr.round(0), f.round(1)]).astype(np.float32)
    return X, {"fio2": yf.round(4).astype(np.float32), "flow": yq.round(4).astype(np.float32)}


def train_ctrl(X, y, target):
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(X))
    itr, iva, ite = perm[:70000], perm[70000:85000], perm[85000:]
    torch.manual_seed(SEED)
    m = MyANFIS3(outname=f"rate_{target}")
    opt = optim.Adam(m.parameters(), lr=LR)
    lossf = torch.nn.MSELoss()
    Xtr, ytr = torch.tensor(X[itr]), torch.tensor(y[itr]).unsqueeze(1)
    Xva, yva = torch.tensor(X[iva]), torch.tensor(y[iva]).unsqueeze(1)
    best, state, bad = float("inf"), None, 0
    for _ in range(MAX_EPOCHS):
        m.train(); opt.zero_grad(); lossf(m(Xtr), ytr).backward(); opt.step()
        m.eval()
        with torch.no_grad():
            v = float(lossf(m(Xva), yva))
        if v < best - 1e-8:
            best, bad = v, 0
            state = {k: t.clone() for k, t in m.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    m.load_state_dict(state); m.eval()
    with torch.no_grad():
        p = m(torch.tensor(X[ite])).squeeze(1).numpy()
    rmse = float(np.sqrt(((p - y[ite]) ** 2).mean()))
    return m, rmse


def load_paper_ctrl(target):
    m = MyANFIS3(outname=f"rate_{target}")
    m.load_state_dict(torch.load(ROOT / "controller" / f"ctrl_{target}.pt", map_location="cpu"))
    m.eval()
    return m


# --------------------------------------------------------------- simulator ---
def cohort(seed, n):
    rng = np.random.default_rng(seed)
    return [{"shunt": float(rng.uniform(0.20, 0.45)),
             "tau_recruit": float(np.exp(rng.uniform(np.log(8), np.log(40)))),
             "tau_spo2": float(rng.uniform(2.0, 5.0)),
             "delay_min": float(rng.uniform(20, 60) / 60.0),
             "fio2_0": float(rng.uniform(50, 80)),
             "flow_0": float(rng.uniform(40, 60))} for _ in range(n)]


def simulate(p, controller, band):
    """controller(state) -> (fio2_new, flow_new, intervened: bool)."""
    steps = int(DURATION / DT) + 1
    d = max(int(round(p["delay_min"] / DT)), 1)
    t = np.arange(steps) * DT
    spo2 = np.zeros(steps); fio2 = np.zeros(steps); q = np.zeros(steps)
    sh = p["shunt"]; smin = sh * pm.SHUNT_FLOOR_FRACTION
    s = pm.spo2_inf(p["fio2_0"], sh); r = pm.rr_inf(s)
    spo2[0], fio2[0], q[0] = s, p["fio2_0"], p["flow_0"]
    hs, hr = [s] * d, [r] * d
    ctx = {"last": -1e9, "integ": 0.0}
    n_int = 0
    for k in range(1, steps):
        f_new, q_new, inter = controller(t[k], hs[-d], hr[-d], fio2[k - 1], q[k - 1], ctx)
        fio2[k] = np.clip(f_new, 21.0, 100.0)
        q[k] = np.clip(q_new, 30.0, 60.0)
        n_int += int(inter)
        sh = sh - DT / p["tau_recruit"] * (sh - smin) * pm.washout(q[k])
        s = s + DT / p["tau_spo2"] * (pm.spo2_inf(fio2[k], sh) - s)
        r = r + DT / pm.TAU_RR * (pm.rr_inf(s) - r)
        spo2[k] = s; hs.append(s); hr.append(r)
    lo, hi = band
    return {"in_band": float(((spo2 >= lo) & (spo2 <= hi)).mean() * 100),
            "in_92_96": float(((spo2 >= 92) & (spo2 <= 96)).mean() * 100),
            "below_band": float((spo2 < lo).mean() * 100),
            "above_band": float((spo2 > hi).mean() * 100),
            "below_88": float((spo2 < 88).mean() * 100),
            "below_90": float((spo2 < 90).mean() * 100),
            "above_98": float((spo2 > 98).mean() * 100),
            "mean_fio2": float(fio2.mean()),
            "fio2_tv": float(np.abs(np.diff(fio2)).sum()),
            "interventions": n_int}


def anfis_controller(cf, cq):
    def c(t, ms, mr, f, q, ctx):
        x = torch.tensor([[float(ms), float(mr), float(f)]], dtype=torch.float32)
        with torch.no_grad():
            rf, rq = float(cf(x).item()), float(cq(x).item())
        return f + rf * DT, q + rq * DT, False
    return c


def manual_controller(band, interval):
    lo, hi = band

    def c(t, ms, mr, f, q, ctx):
        if t - ctx["last"] >= interval - 1e-9:
            ctx["last"] = t
            u = 1 if ms < lo else (-1 if ms > hi else 0)
            return f + 5.0 * u, q + 5.0 * u, u != 0
        return f, q, False
    return c


def pi_controller(band, kp, ki, kq):
    """Discrete PI on FiO2 toward mid-band; flow follows the same error.

    u_F = kp*e + ki*integral(e), applied as a rate (%/min); conditional
    integration (anti-windup) freezes the integrator while the actuator is
    saturated in the direction of the error. Flow rate = kq*e (L/min per min).
    """
    sp = 0.5 * (band[0] + band[1])

    def c(t, ms, mr, f, q, ctx):
        e = sp - ms
        sat = (f >= 100.0 and e > 0) or (f <= 21.0 and e < 0)
        if not sat:
            ctx["integ"] += e * DT
        rate_f = kp * e + ki * ctx["integ"]
        rate_q = kq * e
        return f + rate_f * DT, q + rate_q * DT, False
    return c


def run_arm(pats, ctrl_factory, band):
    return [simulate(p, ctrl_factory(), band) for p in pats]


def summarise(res):
    out = {}
    for k in res[0]:
        a = np.array([r[k] for r in res], float)
        out[k] = [round(float(np.median(a)), 1), round(float(np.percentile(a, 25)), 1),
                  round(float(np.percentile(a, 75)), 1)]
    return out


def paired(a_res, b_res, key="in_band"):
    a = np.array([r[key] for r in a_res]); b = np.array([r[key] for r in b_res])
    diff = a - b
    p = float(wilcoxon(a, b).pvalue) if np.any(diff != 0) else 1.0
    return {"median_diff": round(float(np.median(diff)), 1),
            "a_better": int((diff > 0).sum()), "p": p}


t0 = time.time()
pats = cohort(SEED, N_PATIENTS)
tune = cohort(7, N_TUNE)
results = {"n_patients": N_PATIENTS, "n_tune": N_TUNE, "quick": QUICK, "bands": {}}

# ---- 1. reproduce the paper's controller on the 92-96 band (sanity) --------
paper_c = lambda: anfis_controller(load_paper_ctrl("fio2"), load_paper_ctrl("flow"))
paper_res = run_arm(pats, paper_c, (92.0, 96.0))
results["paper_controller_92_96"] = summarise(paper_res)
print(f"paper controller, 92-96: in band {results['paper_controller_92_96']['in_band']}"
      f"  ({time.time() - t0:.0f} s)", flush=True)

# ---- 2. PI baseline, tuned on the separate cohort, at 92-96 ---------------
grid = list(itertools.product([0.2, 0.5, 1.0, 2.0], [0.0, 0.02, 0.05, 0.1, 0.2], [0.0, 0.1, 0.3]))
if QUICK:
    grid = grid[::5]
best = None
for kp, ki, kq in grid:
    r = run_arm(tune, lambda: pi_controller((92.0, 96.0), kp, ki, kq), (92.0, 96.0))
    score = float(np.median([x["in_band"] for x in r]))
    if best is None or score > best[0]:
        best = (score, kp, ki, kq)
_, KP, KI, KQ = best
print(f"PI tuned on separate cohort: kp={KP} ki={KI} kq={KQ} (tune median {best[0]:.1f})"
      f"  ({time.time() - t0:.0f} s)", flush=True)
pi_res = run_arm(pats, lambda: pi_controller((92.0, 96.0), KP, KI, KQ), (92.0, 96.0))
results["pi_baseline_92_96"] = {"gains": {"kp": KP, "ki": KI, "kq": KQ},
                                "tune_median_in_band": best[0],
                                "summary": summarise(pi_res),
                                "anfis_vs_pi": paired(paper_res, pi_res)}
print(f"PI on main cohort: {results['pi_baseline_92_96']['summary']['in_band']}  "
      f"ANFIS vs PI {results['pi_baseline_92_96']['anfis_vs_pi']}", flush=True)

# ---- 3. threshold sweep ---------------------------------------------------
for band in BANDS:
    key = f"{band[0]:g}-{band[1]:g}"
    X, Y = build_dataset(*band)
    cf, rmse_f = train_ctrl(X, Y["fio2"], "fio2")
    cq, rmse_q = train_ctrl(X, Y["flow"], "flow")
    arms = {"ANFIS": run_arm(pats, lambda: anfis_controller(cf, cq), band)}
    for iv in MANUAL_INTERVALS:
        arms[f"Manual {int(iv)} min"] = run_arm(pats, lambda: manual_controller(band, iv), band)
    arms["PI"] = run_arm(pats, lambda: pi_controller(band, KP, KI, KQ), band)
    results["bands"][key] = {
        "ctrl_test_rmse": {"fio2": rmse_f, "flow": rmse_q},
        "arms": {a: summarise(r) for a, r in arms.items()},
        "paired_vs_anfis": {a: paired(arms["ANFIS"], r) for a, r in arms.items() if a != "ANFIS"}}
    s = results["bands"][key]["arms"]
    print(f"band {key}: ANFIS in-band {s['ANFIS']['in_band']}  <88 {s['ANFIS']['below_88']}"
          f"  >98 {s['ANFIS']['above_98']}  meanFiO2 {s['ANFIS']['mean_fio2']} | manual5 "
          f"{s['Manual 5 min']['in_band']} | manual15 {s['Manual 15 min']['in_band']} | PI "
          f"{s['PI']['in_band']}  ({time.time() - t0:.0f} s)", flush=True)

name = "control_experiments_quick.json" if QUICK else "control_experiments.json"
(OUT / name).write_text(json.dumps(results, indent=2))
print(f"wrote {OUT / name}")
