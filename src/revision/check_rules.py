"""Clinical sanity of the optimised ANFIS controllers: evaluate rates on a grid."""
import sys, pathlib, json, numpy as np, torch
ROOT = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from anfis_model3 import MyANFIS3
S = np.arange(80, 100.01, 0.5); R = np.array([12, 18, 24, 30, 35.]); F = np.array([25, 35, 50, 70, 90.])
G = np.array(np.meshgrid(S, R, F, indexing="ij")).reshape(3, -1).T.astype(np.float32)
def load(path=None):
    cf, cq = MyANFIS3("rate_fio2"), MyANFIS3("rate_flow")
    if path is None:
        cf.load_state_dict(torch.load(ROOT/"controller/ctrl_fio2.pt")); cq.load_state_dict(torch.load(ROOT/"controller/ctrl_flow.pt"))
    else:
        d = torch.load(path); cf.load_state_dict(d["fio2"]); cq.load_state_dict(d["flow"])
    with torch.no_grad():
        x = torch.tensor(G); return cf(x).squeeze(-1).numpy(), cq(x).squeeze(-1).numpy()
out = {}
for name, path in [("paper", None)] + [(f"lam{l}", ROOT/f"revision/gate_anfis_lam{l}.pt") for l in (0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6)]:
    rf, rq = load(path)
    s, r, f = G[:, 0], G[:, 1], G[:, 2]
    c1 = rf[(s < 90) & (f < 100)]; c2 = rf[(s > 97) & (f > 40)]
    # monotonic: along SpO2 axis, rate_f should not increase as SpO2 rises
    RF = rf.reshape(len(S), len(R), len(F)); d = np.diff(RF, axis=0)
    c4 = rq[s < 90]
    out[name] = {"1_escalate_below90_pct_ok": float((c1 > 0).mean()*100),
                 "2_wean_above97_pct_ok": float((c2 < 0).mean()*100),
                 "3_monotone_pct_ok": float((d <= 1e-3).mean()*100),
                 "4_no_flow_cut_below90_pct_ok": float((c4 >= 0).mean()*100),
                 "rate_f_at_86_24_50": float(rf[(s==86)&(r==24)&(f==50)][0]),
                 "rate_f_at_94_18_50": float(rf[(s==94)&(r==18)&(f==50)][0]),
                 "rate_f_at_98_18_50": float(rf[(s==98)&(r==18)&(f==50)][0]),
                 "rate_q_at_86_30_50": float(rq[(s==86)&(r==30)&(f==50)][0]),
                 "rate_q_at_95_18_35": float(rq[(s==95)&(r==18)&(f==35)][0])}
    o = out[name]
    print(f"{name:<8} esc<90 {o['1_escalate_below90_pct_ok']:5.1f}%  wean>97 {o['2_wean_above97_pct_ok']:5.1f}%  "
          f"monotone {o['3_monotone_pct_ok']:5.1f}%  noFlowCut<90 {o['4_no_flow_cut_below90_pct_ok']:5.1f}% | "
          f"dF@86 {o['rate_f_at_86_24_50']:+.2f} @94 {o['rate_f_at_94_18_50']:+.2f} @98 {o['rate_f_at_98_18_50']:+.2f} "
          f"| dQ@86,RR30 {o['rate_q_at_86_30_50']:+.2f} @95 {o['rate_q_at_95_18_35']:+.2f}")
(ROOT/"revision/check_rules.json").write_text(json.dumps(out, indent=2))
