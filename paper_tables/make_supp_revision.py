"""Generate the revision's Supplementary tables (LaTeX snippets) and the repeated
learning-curve figure DIRECTLY from the result JSON files, so no number is
transcribed by hand.

    python paper_tables/make_supp_revision.py
writes paper_tables/output/supp_generated/*.tex and paper_tables/output/figs/figS_learning_curve_cv.pdf
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAPER = pathlib.Path(__file__).resolve().parent / "output"
RES = pathlib.Path(__file__).resolve().parent.parent / "src" / "revision"
GEN = PAPER / "supp_generated"; GEN.mkdir(parents=True, exist_ok=True)
(PAPER / "figs").mkdir(parents=True, exist_ok=True)
J = lambda n: json.loads((RES / n).read_text())
matplotlib.rcParams.update({"pdf.fonttype": 42, "font.family": "serif",
                            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                            "mathtext.fontset": "stix"})


def w(name, s):
    (GEN / name).write_text(s)
    print("wrote", name)


f2 = lambda x: f"{x:.2f}"
f3 = lambda x: f"{x:.3f}"
f1 = lambda x: f"{x:.1f}"

# ---------------------------------------------------------------- S4: 10-fold
cv = J("cv_estimation.json")
rows = []
for m in cv["cv"]["flow"]:
    a, b = cv["cv"]["flow"][m], cv["cv"]["fio2"][m]
    pa = a.get("wilcoxon_fold_rmse_p"); pb = b.get("wilcoxon_fold_rmse_p")
    pp = "---" if pa is None else f"{max(pa, pb):.3f}"
    size = {None: "---"}.get(a["params"], f"{a['params']:,}".replace(",", "{,}")) if a["params"] else "---"
    rows.append(f"{m} & {f2(a['rmse'][0])} ({f2(a['rmse'][1])}) & {f3(a['r2'][0])} & "
                f"{f2(b['rmse'][0])} ({f2(b['rmse'][1])}) & {f3(b['r2'][0])} & {size} & {pp} \\\\")
w("s4_cv.tex", r"""\begin{table}[h]
\caption{10-fold cross-validation on the synthetic dataset (100,000 samples): RMSE mean (SD over folds) and $R^{2}$. $p$: Wilcoxon signed-rank test of the 10 fold RMSEs against ANFIS (larger of the two outputs); 0.002 is the smallest attainable with 10 folds. Size: number of trainable parameters where defined.}
\centering\footnotesize
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
 & \multicolumn{2}{c}{Flow (L/min)} & \multicolumn{2}{c}{\FiOt{} (\%)} & & \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Model & RMSE (SD) & $R^{2}$ & RMSE (SD) & $R^{2}$ & Size & $p$ \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")

st = cv["stratified_oof"]
srows = [f"{r['range']} & {r['n']:,} & {f2(r['ANFIS (proposed)']['rmse'])} & {f2(r['Random forest']['rmse'])} & "
         f"{f2(s['ANFIS (proposed)']['rmse'])} & {f2(s['Random forest']['rmse'])} \\\\".replace(",", "{,}", 1)
         for r, s in zip(st["flow"], st["fio2"])]
w("s4_strata.tex", r"""\begin{center}\footnotesize
\textit{Out-of-fold RMSE by \SpOt{} stratum (10-fold CV).}\\[3pt]
\begin{tabular}{@{}lrrrrr@{}}
\toprule
\SpOt{} (\%) & $n$ & \multicolumn{2}{c}{Flow: ANFIS / RF} & \multicolumn{2}{c}{\FiOt: ANFIS / RF} \\
\midrule
""" + "\n".join(srows) + "\n\\bottomrule\n\\end{tabular}\n\\end{center}\n")

lc = cv["learning_curve"]
sizes = lc["sizes"]
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.3))
for ax, t, lab in zip(axs, ("flow", "fio2"), ("Flow RMSE (L/min)", r"FiO$_2$ RMSE (%)")):
    mu = [lc["summary"][t][str(n)]["rmse"][0] for n in sizes]
    sd = [lc["summary"][t][str(n)]["rmse"][1] for n in sizes]
    ax.errorbar(sizes, mu, yerr=sd, fmt="o-", ms=3.5, lw=1.2, capsize=3, color="#2E6BB8")
    ax.set_xscale("log"); ax.set_xlabel("Training subset size"); ax.set_ylabel(lab)
    ax.grid(alpha=0.3, lw=0.5)
fig.tight_layout()
fig.savefig(PAPER / "figs" / "figS_learning_curve_cv.pdf")
print("wrote figS_learning_curve_cv.pdf")

# ---------------------------------------------------------- S7: PI robustness
rb = J("robustness_with_pi.json")["results"]
r7 = []
for sc in ("clean", "noise", "artefact", "dropout", "deterioration"):
    for arm in ("ANFIS", "PI (tuned)", "manual 5min"):
        v = rb[sc][arm]; ib = v["in_band"]
        r7.append(f"{sc.capitalize() if arm == 'ANFIS' else ''} & {arm} & {f1(ib[0])} [{f1(ib[1])}--{f1(ib[2])}] & "
                  f"{f1(v['hypoxaemia'])} & {f1(v['tv_fio2'])} \\\\")
    r7.append("\\addlinespace")
w("s7_pi.tex", r"""\begin{table}[h]
\caption{Robustness including the integral controller (recruitment-on simulator, 200 patients; tuned for time in band on a separate cohort, $k_{i}$ = 2.0, no filter). Median [IQR] time in 92--96\%, median time below 92\% and FiO$_2$ total variation.}
\centering\footnotesize
\begin{tabular}{@{}llrrr@{}}
\toprule
Scenario & Strategy & In band (\%) & $<$92\% & TV FiO$_2$ \\
\midrule
""" + "\n".join(r7[:-1]) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")

# ------------------------------------------------------------- S8: the gates
g1 = J("gate_result.json"); g2 = J("gate_v2_result.json"); gn = J("gate_v2_norecruit.json"); gs = J("gate_s_result.json")
r8 = []
for v, a in zip(g2["verdicts"], g2["anfis"]):
    n = next(r for r in gn["rows"] if r["lam"] == v["lam"])
    rl = min(a["rules"].values())
    r8.append(f"{v['lam']} & {f1(a['in_band'])} & {f1(a['tv'])} & {f1(v['nearest_pi']['in_band'])} & {f1(min(rl, 100))} & "
              f"{f1(n['anfis']['in_band'])} & {f1(n['anfis']['tv'])} & {f1(n['best_pi']['in_band'])} & {f1(n['best_pi']['tv'])} & "
              f"{'yes' if n['passes_with_E'] else 'no'} \\\\")
w("s8_gate_v2.tex", r"""\begin{table*}[h]
\caption{Rule-constrained closed-loop optimisation of ANFIS (gate v2), validation cohort (200 patients, noisy \SpOt). For each stability weight $\lambda$: time in band and command variation (TV, FiO$_2$ + flow) of the optimised ANFIS; the best conventional (integral or split-range) configuration whose TV does not exceed it; the lowest pass rate of the four clinical-rule checks; and the same comparison with recruitment off. Pass requires the pre-specified criteria in both simulators.}
\centering\footnotesize
\begin{tabular}{@{}rrrrrrrrrc@{}}
\toprule
 & \multicolumn{4}{c}{Recruitment on} & \multicolumn{4}{c}{Recruitment off} & \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
$\lambda$ & ANFIS in band & TV & best conv.\ in band & rules ok (\%) & ANFIS in band & TV & best conv.\ in band & conv.\ TV & Pass \\
\midrule
""" + "\n".join(r8) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")

rs = gs["results"]
r8s = []
for sim, lab in (("primary_norecruit", "Recruitment off"), ("secondary_recruit", "Recruitment on")):
    for sc in ("clean", "artefact", "deterioration"):
        r = rs[sim][sc]
        r8s.append(f"{lab if sc == 'clean' else ''} & {sc} & " + " & ".join(
            f"{f1(r[a]['in_band'])} / {f1(r[a]['tv'])}" for a in ("S0", "S1", "S2")) + " \\\\")
w("s8_gate_s.tex", r"""\begin{table}[h]
\caption{Gate S: integral controller on raw readings (S0), on a 5-sample median (S1) and on ANFIS-supervised readings (S2); median time in band (\%) / command TV, validation cohort.}
\centering\footnotesize
\begin{tabular}{@{}llrrr@{}}
\toprule
Simulator & Scenario & S0 & S1 & S2 \\
\midrule
""" + "\n".join(r8s) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")

# --------------------------------------------------------------- S9: cohort
re_ = J("real_estimation.json"); tq = J("mimic_titration_quality.json"); sd = J("mimic_shunt_dynamics.json")
lab = {"pneumonia": "Pneumonia", "covid19": "COVID-19", "copd": "COPD", "heart_failure": "Heart failure",
       "sepsis": "Sepsis", "ards": "ARDS", "spo2_85_90": "\\SpOt{} 85--90\\%"}
r9 = []
for g in ("pneumonia", "covid19", "copd", "heart_failure", "sepsis", "ards", "spo2_85_90"):
    a, b = re_["groups"]["flow"][g], re_["groups"]["fio2"][g]
    q = tq.get(g)
    qtxt = (f"{q['patients']:,} & {f1(q['in_92_96']['median'])} & {f1(q['delayed_weaning']['not_acted_within_6h_pct'])}"
            .replace(",", "{,}", 1)) if q else "--- & --- & ---"
    r9.append(f"{lab[g]} & {a['n_hours']:,} & {f2(a['ANFIS (retrained on MIMIC)'])} / {f2(a['Training-set mean'])} & "
              f"{f2(b['ANFIS (retrained on MIMIC)'])} / {f2(b['Training-set mean'])} & {qtxt} \\\\".replace(",", "{,}", 1))
w("s9_groups.tex", r"""\begin{table*}[h]
\caption{Real HFNC cohort by diagnosis group. Estimation: test-set RMSE of ANFIS retrained on MIMIC-IV / of predicting the training mean (flow in L/min, \FiOt{} in \%). Titration: patients, median per-patient \% of HFNC time in 92--96\%, and \% of hyperoxic episodes (\SpOt{} $>$ 96\% on \FiOt{} $\ge$ 50\%) without an \FiOt{} reduction within 6 h (all episodes, before excluding those that left HFNC).}
\centering\footnotesize
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
 & \multicolumn{3}{c}{Estimation (test patients)} & \multicolumn{3}{c}{Titration quality (all patients)} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Group & Test hours & Flow & \FiOt & Patients & In band & No wean 6 h \\
\midrule
""" + "\n".join(r9) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")

c, pv = sd["coef"], sd["p"]
w("s9_shunt.tex", rf"""\begin{{table}}[h]
\caption{{Change in model-inferred shunt over the next charted hour (training patients, {sd['n_pairs']:,} hour pairs from {sd['n_patients']:,} patients; OLS with patient-clustered standard errors). washout = clip((flow$-$20)/40, 0, 1).}}
\centering\footnotesize
\begin{{tabular}}{{@{{}}lrr@{{}}}}
\toprule
Term & Coefficient & $p$ \\
\midrule
Intercept & {c['Intercept']:+.4f} & {pv['Intercept']:.3g} \\
Shunt & {c['shunt']:+.4f} & {pv['shunt']:.3g} \\
Washout & {c['wash']:+.4f} & {pv['wash']:.3g} \\
Shunt $\times$ washout & {c['shunt:wash']:+.4f} & {pv['shunt:wash']:.3g} \\
\FiOt{{}} (\%) & {c['fio2']:+.4f} & {pv['fio2']:.3g} \\
\bottomrule
\end{{tabular}}
\end{{table}}
""".replace(f"{sd['n_pairs']:,}", f"{sd['n_pairs']:,}".replace(",", "{,}")).replace(f"{sd['n_patients']:,}", f"{sd['n_patients']:,}".replace(",", "{,}")))

# ---------------------------------------------------------- S10: band sweep
ce = J("control_experiments.json")
r10 = []
for band, v in ce["bands"].items():
    A = v["arms"]
    r10.append(f"{band} & {f1(A['ANFIS']['in_band'][0])} & {f1(A['Manual 5 min']['in_band'][0])} & "
               f"{f1(A['Manual 15 min']['in_band'][0])} & {f1(A['PI']['in_band'][0])} & {f1(A['ANFIS']['below_88'][0])} & "
               f"{f1(A['ANFIS']['above_98'][0])} & {f1(A['ANFIS']['mean_fio2'][0])} \\\\")
w("s10_bands.tex", r"""\begin{table*}[h]
\caption{Target-band sweep (recruitment-on simulator, 200 patients, seed-42 cohort): for each band the titration rule was regenerated and the ANFIS controller retrained. Median \% of time in the band being targeted; for ANFIS also median \% time below 88\% and above 98\%, and mean \FiOt.}
\centering\footnotesize
\begin{tabular}{@{}lrrrrrrr@{}}
\toprule
Band (\%) & ANFIS & Manual 5 min & Manual 15 min & Integral & ANFIS $<$88\% & ANFIS $>$98\% & ANFIS mean \FiOt{} \\
\midrule
""" + "\n".join(r10) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
