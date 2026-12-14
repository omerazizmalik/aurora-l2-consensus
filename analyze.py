"""Builds the results tables, statistics and Figs. 6-9 from results/raw/*.pkl.
Usage: python analyze.py            (writes results/*.csv, results/*.md, figures/*.png)
       python analyze.py --quick    (reads results_quick/, writes figures_quick/)"""
import sys
import glob, json, os, pickle
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from aurora_sim import params as P
from aurora_sim.calibration import calibration_table
from aurora_sim.env import downtime

HERE = os.path.dirname(os.path.abspath(__file__))
_QUICK = "--quick" in sys.argv
RES = os.path.abspath(os.environ.get("AURORA_RESULTS", os.path.join(HERE, "results_quick" if _QUICK else "results")))
FIG = os.path.abspath(os.environ.get("AURORA_FIGURES", os.path.join(HERE, "figures_quick" if _QUICK else "figures")))
os.makedirs(FIG, exist_ok=True)

# style matched to the manuscript's conceptual figures (build-scripts/figs.py)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#8a8a8a", "axes.linewidth": 0.8,
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.labelcolor": "#191919",
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
INK, INK2 = "#191919", "#666666"
PCOL = {"PoW": "#257de0", "APoW": "#f47230", "PoS": "#00b894", "DPoS": "#f2a600", "PBFT": "#ee7fac"}
MCOL = {"AURORA": "#257de0", "VERAONET-Rule": "#f47230", "VERAONET-Hyst": "#00b894", "Greedy": "#f2a600",
        "Oracle": "#8a8a8a", "PPO learner": "#f47230"}
METHOD_ORDER = ["PoW", "APoW", "PoS", "DPoS", "PBFT", "VERAONET-Rule", "VERAONET-Hyst", "Greedy", "AURORA", "Oracle"]
METRICS = [("latency_s", "Latency (s)"), ("p95_latency_s", "p95 latency (s)"), ("gas_gwei_per_tx", "Gas/tx (gwei)"),
           ("energy_J_per_tx", "Energy/tx (J)"), ("mean_risk", "Mean risk"), ("switches_per_1k", "Switches /1k epochs"),
           ("cum_cost", "Cum. cost")]


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def load():
    res = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(os.path.join(RES, "raw", "*.pkl")))]
    rows = pd.DataFrame([r for x in res for r in x["rows"]])
    return res, rows


def ci95(x):
    x = np.asarray(x, float); n = len(x)
    if n < 2: return np.nan
    return stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)


def seed_means(df, keys=("method",), metric_cols=None):
    """Per-seed mean over the traces of a workload (the unit of replication is the seed)."""
    metric_cols = metric_cols or [m for m, _ in METRICS] + ["violation_rate", "frac_risk_over_max", "downtime_s", "served_frac"]
    return df.groupby(list(keys) + ["seed"])[metric_cols].mean().reset_index()


def fmt(m, c, metric):
    if metric in ("mean_risk",): return f"{m:.3f} ± {c:.3f}"
    if metric in ("gas_gwei_per_tx", "energy_J_per_tx"): return f"{m:,.0f} ± {c:,.0f}" if m >= 100 else f"{m:.1f} ± {c:.1f}"
    return f"{m:.1f} ± {c:.1f}"


def comparison_table(df, family):
    sm = seed_means(df[df.family == family])
    out = []
    for meth in METHOD_ORDER:
        d = sm[sm.method == meth]
        if d.empty: continue
        row = {"Method": meth + (" (bound)" if meth == "Oracle" else "")}
        for m, lab in METRICS:
            row[lab] = fmt(d[m].mean(), ci95(d[m]), m)
        row["n seeds"] = len(d)
        out.append(row)
    return pd.DataFrame(out)


def rank_biserial(x, y):
    d = np.asarray(x) - np.asarray(y); d = d[d != 0]
    if len(d) == 0: return 0.0
    r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def holm(p):
    p = np.asarray(p); order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(order):
        run = max(run, (m - i) * p[j]); adj[j] = min(1, run)
    return adj


def significance(df, metric="cum_cost", ref="AURORA"):
    """Wilcoxon signed-rank, AURORA vs each baseline, paired over (seed, test trace); Holm-corrected
    within each workload. Also the seed-level test (n = seeds)."""
    out = []
    for fam in ["W1", "W2", "W3", "W4"]:
        d = df[df.family == fam]
        a = d[d.method == ref].set_index(["seed", "trace"])[metric]
        rows = []
        for meth in METHOD_ORDER:
            if meth == ref: continue
            b = d[d.method == meth].set_index(["seed", "trace"])[metric]
            idx = a.index.intersection(b.index)
            if len(idx) < 5: continue
            x, y = a.loc[idx].values, b.loc[idx].values
            p = stats.wilcoxon(x, y).pvalue if np.any(x != y) else 1.0
            sa = a.loc[idx].groupby(level=0).mean(); sb = b.loc[idx].groupby(level=0).mean()
            ps = stats.wilcoxon(sa, sb).pvalue if np.any(sa.values != sb.values) else 1.0
            rows.append(dict(workload=fam, baseline=meth, n_pairs=len(idx), aurora_mean=x.mean(), baseline_mean=y.mean(),
                             diff_pct=100 * (x.mean() - y.mean()) / y.mean(), p_wilcoxon=p,
                             rank_biserial=rank_biserial(x, y), n_seeds=len(sa), p_seed_level=ps))
        if rows:
            adj = holm([r["p_wilcoxon"] for r in rows])
            for r, q in zip(rows, adj): r["p_holm"] = q
        out += rows
    return pd.DataFrame(out)


def md(df, path, title=""):
    with open(path, "w") as f:
        if title: f.write(f"{title}\n\n")
        f.write(df.to_markdown(index=False, floatfmt=".4g"))
        f.write("\n")


# ------------------------------------------------------------------------ main
def main():
    res, rows = load()
    print(len(res), "result files")
    # ---- calibration and hysteresis tuning
    cal = pd.DataFrame(calibration_table())
    cal.to_csv(os.path.join(RES, "calibration.csv"), index=False)
    md(cal.round(3), os.path.join(RES, "table_calibration.md"),
       "Calibration of protocol parameters against VERAONET Geth Fig. 5 (digitized; see aurora_sim/calibration.py)")
    hg = json.load(open(os.path.join(RES, "hysteresis_grid.json")))
    pd.DataFrame(hg["grid"]).to_csv(os.path.join(RES, "hysteresis_grid.csv"), index=False)

    main_df = rows[rows.experiment == "main"]
    main_df.to_csv(os.path.join(RES, "main_per_trace.csv"), index=False)
    bal = main_df[main_df.profile == "balanced"]

    # ---- Table 7 and supplementary tables
    for prof in P.PROFILES:
        d = main_df[main_df.profile == prof]
        if d.empty: continue
        for fam in ["W1", "W2", "W3", "W4"]:
            t = comparison_table(d, fam)
            tag = f"{fam}_{prof}"
            t.to_csv(os.path.join(RES, f"table_main_{tag}.csv"), index=False)
            md(t, os.path.join(RES, f"table_main_{tag}.md"),
               f"Main comparison on {fam}, {prof} profile. Mean ± 95% CI over seeds (per-seed mean over the {fam} test traces).")
    # ---- significance
    sig = []
    for prof in P.PROFILES:
        d = main_df[main_df.profile == prof]
        if d.empty: continue
        s = significance(d); s.insert(0, "profile", prof); sig.append(s)
    sig = pd.concat(sig); sig.to_csv(os.path.join(RES, "significance_cum_cost.csv"), index=False)
    md(sig, os.path.join(RES, "significance_cum_cost.md"),
       "Wilcoxon signed-rank tests on cumulative cost, AURORA vs each baseline, paired over (seed, test trace); "
       "p_holm = Holm-corrected within workload; rank_biserial < 0 means AURORA has lower cost; p_seed_level pairs per-seed means.")

    # ---- oracle gap
    sm = seed_means(bal, keys=("method", "family"))
    piv = sm.pivot_table(index=["family", "seed"], columns="method", values="cum_cost")
    gap = pd.DataFrame({m: 100 * (piv[m] - piv["Oracle"]) / piv["Oracle"] for m in piv.columns if m != "Oracle"})
    g = gap.groupby(level=0).agg(["mean", ci95]).round(2)
    g.to_csv(os.path.join(RES, "oracle_gap_pct_balanced.csv"))

    # ---- Table 8 ablations
    abl = rows[rows.experiment == "ablation"]
    variants = [("AURORA (full)", bal[bal.method == "AURORA"])] + [(v, abl[abl.method == v]) for v in
                ["w/o forecaster", "w/o switching cost", "w/o shield", "PPO learner"]]
    t8 = []
    for name, d in variants:
        if d.empty: continue
        w3 = d[d.family == "W3"].groupby("seed")[["cum_cost", "switches_per_1k"]].mean()
        w4 = d[d.family == "W4"].groupby("seed")[["frac_risk_over_max", "cum_cost"]].mean()
        allv = d.groupby("seed")["violation_rate"].mean()
        t8.append({"Variant": name,
                   "Cum. cost (W3)": fmt(w3.cum_cost.mean(), ci95(w3.cum_cost), "x"),
                   "Switches /1k (W3)": fmt(w3.switches_per_1k.mean(), ci95(w3.switches_per_1k), "x"),
                   "Epochs with R>Rmax (W4, %)": fmt(100 * w4.frac_risk_over_max.mean(), 100 * ci95(w4.frac_risk_over_max), "x"),
                   "Cum. cost (W4)": fmt(w4.cum_cost.mean(), ci95(w4.cum_cost), "x"),
                   "Constraint violations (%, all)": fmt(100 * allv.mean(), 100 * ci95(allv), "x"),
                   "n seeds": len(allv)})
    t8 = pd.DataFrame(t8); t8.to_csv(os.path.join(RES, "table8_ablation.csv"), index=False)
    md(t8, os.path.join(RES, "table8_ablation.md"), "Table 8. Ablation study, balanced profile. Mean ± 95% CI over seeds.")
    # ablation significance vs full (paired by seed and trace)
    full = bal[bal.method == "AURORA"].set_index(["seed", "trace"])
    asig = []
    for v in ["w/o forecaster", "w/o switching cost", "w/o shield", "PPO learner"]:
        d = abl[abl.method == v].set_index(["seed", "trace"])
        if d.empty: continue
        for fam, metric in [("W3", "cum_cost"), ("W3", "switches_per_1k"), ("W4", "cum_cost"), ("W4", "frac_risk_over_max")]:
            idx = d.index.intersection(full.index)
            dd, ff = d.loc[idx], full.loc[idx]
            msk = (dd.family == fam).values
            x, y = ff[metric].values[msk], dd[metric].values[msk]
            p = stats.wilcoxon(x, y).pvalue if np.any(x != y) else 1.0
            asig.append(dict(variant=v, workload=fam, metric=metric, full=x.mean(), variant_mean=y.mean(), p_wilcoxon=p,
                             rank_biserial=rank_biserial(x, y)))
    pd.DataFrame(asig).to_csv(os.path.join(RES, "ablation_significance.csv"), index=False)
    md(pd.DataFrame(asig), os.path.join(RES, "ablation_significance.md"),
       "Ablation tests: full AURORA vs variant, Wilcoxon paired over (seed, trace); rank_biserial < 0 means full AURORA is lower.")

    # ---- Table 9 overhead
    dec = [r["decision_ms"] for r in res if r["job"]["exp"] == "main"]
    pairs = []
    for a in range(P.NP):
        for b in range(P.NP):
            if a != b: pairs.append(float(downtime(np.array(a), np.array(b))))
    t9 = pd.DataFrame([
        {"Quantity": "Decision time per epoch (ms), median over runs", "Simulator": f"{np.median(dec):.3f} (range {np.min(dec):.3f}–{np.max(dec):.3f})", "Geth testbed": "[TBD]"},
        {"Quantity": "Handover time D per protocol pair (s), model", "Simulator": f"{min(pairs):.1f}–{max(pairs):.1f}", "Geth testbed": "[TBD]"},
        {"Quantity": "Checkpoint gas per switch (L1 gas units), model", "Simulator": f"{P.G_CKPT:,}", "Geth testbed": "[TBD]"},
        {"Quantity": "Training time per policy (s, 1 CPU core), median", "Simulator": f"{np.median([r['runtime_s'] for r in res if r['job']['exp']=='main']):.0f}", "Geth testbed": "n/a"},
    ])
    md(t9, os.path.join(RES, "table9_overhead.md"), "Table 9. Decision overhead and handover cost (simulator column only).")
    hp = pd.DataFrame([{"from": P.PROTOCOLS[a], **{P.PROTOCOLS[b]: round(float(downtime(np.array(a), np.array(b))), 1) for b in range(P.NP)}} for a in range(P.NP)])
    md(hp, os.path.join(RES, "handover_matrix_s.md"), "Modelled handover downtime D (s), row = old protocol, column = new.")

    figs(res, rows, main_df, bal)
    hypotheses(main_df, bal, abl, rows)


# ------------------------------------------------------------------------ figures
LABEL_OFF = {("gas_gwei_per_tx", "APoW"): (-5, -9), ("gas_gwei_per_tx", "PoW"): (-5, 4),
             ("gas_gwei_per_tx", "VERAONET-Hyst"): (5, -8), ("mean_risk", "PoS"): (5, 4),
             ("mean_risk", "VERAONET-Hyst"): (5, -10), ("mean_risk", "VERAONET-Rule"): (5, -10),
             ("mean_risk", "APoW"): (-5, 5), ("mean_risk", "PoW"): (-5, -10)}


def figs(res, rows, main_df, bal):
    # ---- Fig 6: protocol per epoch under W3
    tj = next((r["trajs"] for r in res if r["job"]["name"] == "main_balanced_s0"), None)
    if tj:
        meths = ["VERAONET-Rule", "VERAONET-Hyst", "AURORA", "Oracle"]
        K = len(tj["lam"]); hrs = np.arange(K) * P.EPOCH_S / 3600
        fig, axes = plt.subplots(len(meths) + 1, 1, figsize=(7.2, 4.6), sharex=True,
                                 gridspec_kw=dict(height_ratios=[2.2] + [0.55] * len(meths), hspace=0.25))
        a = axes[0]
        a.plot(hrs, np.array(tj["A"]["AURORA"] if isinstance(tj.get("A"), dict) else tj["lam"]) , color=INK, lw=1.0)
        for t in [200, 1000, 5000]:
            a.axhline(t * P.TX_PER_USER_S, color=INK2, lw=0.7, ls="--")
            a.text(1.01, t * P.TX_PER_USER_S, f"{t:,} users", fontsize=6.5, color=INK2, va="center",
                   transform=a.get_yaxis_transform())
        a.set_ylabel("Arrival rate\n(tx/s)"); a.set_yscale("log"); a.grid(True, axis="y")
        for i, m in enumerate(meths):
            ax = axes[i + 1]; c = np.array(tj[m]["c"])
            for p, name in enumerate(P.PROTOCOLS):
                on = (c == p).astype(float)
                ax.fill_between(hrs, 0, 1, where=on > 0, color=PCOL[name], step="post", lw=0)
            sw = int(np.sum(c[1:] != c[:-1]))
            ax.set_yticks([]); ax.set_ylim(0, 1)
            ax.text(-0.01, 0.5, m, transform=ax.transAxes, ha="right", va="center", fontsize=7.5, color=INK)
            ax.text(1.01, 0.5, f"{sw} switches", transform=ax.transAxes, ha="left", va="center", fontsize=6.8, color=INK2)
            for s in ["left", "bottom"]: ax.spines[s].set_visible(False)
        axes[-1].set_xlabel("Time (h)")
        handles = [plt.Rectangle((0, 0), 1, 1, color=PCOL[p]) for p in P.PROTOCOLS]
        axes[0].legend(handles, P.PROTOCOLS, ncol=5, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
        save(fig, "fig6_protocol_timeline_W3")

    # ---- Fig 6b: protocol per epoch under W4 (adversarial), from fig6_w4_policy.py
    p6 = os.path.join(RES, "w4_timelines_s0.pkl")
    if os.path.exists(p6):
        w4 = pickle.load(open(p6, "rb"))
        atts = [a for a in ["stake", "crash", "combined"] if a in w4]
        meths = ["VERAONET-Rule", "VERAONET-Hyst", "PBFT", "AURORA", "Oracle"]
        fig, axes = plt.subplots(len(meths) + 1, len(atts), figsize=(7.2, 4.8), sharex=True,
                                 gridspec_kw=dict(height_ratios=[1.8] + [0.5] * len(meths), hspace=0.3, wspace=0.12))
        for j, att in enumerate(atts):
            d = w4[att]; rho = np.array(d["rho"]); K = len(rho); hrs = np.arange(K) * P.EPOCH_S / 3600
            a = axes[0, j]
            a.plot(hrs, rho[:, P.POS], color=PCOL["PoS"], lw=1.2, label="faulty share, PoS")
            a.plot(hrs, rho[:, P.PBFT], color=PCOL["PBFT"], lw=1.2, label="faulty share, PBFT")
            a.plot(hrs, rho[:, P.POW], color=PCOL["PoW"], lw=1.2, label="faulty share, PoW")
            a.axhline(1 / 3, color=INK2, lw=0.7, ls="--"); a.set_ylim(0, 0.7); a.grid(True, axis="y")
            a.set_title({"stake": "Stake concentration", "crash": "Validator crashes", "combined": "Stake + crashes"}[att], fontsize=8.5)
            if j == 0: a.set_ylabel("Faulty share")
            else: a.set_yticklabels([])
            for i, m in enumerate(meths):
                ax = axes[i + 1, j]; c = np.array(d[m]["c"])
                for p, name in enumerate(P.PROTOCOLS):
                    ax.fill_between(hrs, 0, 1, where=(c == p), color=PCOL[name], step="post", lw=0)
                ax.set_yticks([]); ax.set_ylim(0, 1)
                for s_ in ["left", "bottom"]: ax.spines[s_].set_visible(False)
                ax.text(1.0, 1.02, f"cost {d[m]['cum_cost']:.0f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=6, color=INK2)
                if j == 0:
                    ax.text(-0.03, 0.5, "PBFT (static)" if m == "PBFT" else m, transform=ax.transAxes, ha="right", va="center", fontsize=7.2)
            axes[-1, j].set_xlabel("Time (h)")
        handles = [plt.Rectangle((0, 0), 1, 1, color=PCOL[p]) for p in P.PROTOCOLS]
        fig.legend(handles, P.PROTOCOLS, ncol=5, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.01))
        axes[0, 0].legend(fontsize=6, frameon=False, loc="upper left")
        save(fig, "fig6b_protocol_timeline_W4")

    # ---- Fig 7: Pareto fronts
    par = rows[rows.experiment == "pareto"]
    if not par.empty:
        agg_fams = ["W2", "W3", "W4"]
        d = par[par.family.isin(agg_fams)]
        au = d[d.method == "AURORA"].groupby(["profile", "seed"])[["latency_s", "gas_gwei_per_tx", "mean_risk"]].mean().groupby("profile").mean()
        st = d[d.method.isin(P.PROTOCOLS + ["VERAONET-Rule", "VERAONET-Hyst"])].groupby("method")[["latency_s", "gas_gwei_per_tx", "mean_risk"]].mean()
        au.to_csv(os.path.join(RES, "pareto_aurora_points.csv")); st.to_csv(os.path.join(RES, "pareto_baseline_points.csv"))
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
        for ax, (yc, ylab) in zip(axes, [("gas_gwei_per_tx", "Gas per tx (gwei, log)"), ("mean_risk", "Mean security risk")]):
            pts = au[["latency_s", yc]].values
            nd = [i for i, p in enumerate(pts) if not any((q <= p).all() and (q < p).any() for q in pts)]
            front = pts[nd][np.argsort(pts[nd][:, 0])]
            ax.scatter(pts[:, 0], pts[:, 1], s=22, color=MCOL["AURORA"], alpha=0.45, lw=0, label="AURORA, swept w")
            ax.plot(front[:, 0], front[:, 1], color=MCOL["AURORA"], lw=1.6, marker="o", ms=4, label="AURORA front")
            for m, r in st.iterrows():
                col = PCOL.get(m, MCOL.get(m, INK2)); mk = "s" if m in P.PROTOCOLS else "^"
                ax.scatter(r["latency_s"], r[yc], s=34, marker=mk, color=col, edgecolor="white", lw=0.8, zorder=3)
                off = LABEL_OFF.get((yc, m), (4, 3))
                ax.annotate(m, (r["latency_s"], r[yc]), xytext=off, textcoords="offset points", fontsize=6.5, color=INK2,
                            ha="right" if off[0] < 0 else "left")
            ax.set_xscale("log"); ax.set_xlabel("Mean latency (s, log)"); ax.set_ylabel(ylab); ax.grid(True)
            if yc == "gas_gwei_per_tx": ax.set_yscale("log")
        axes[0].legend(fontsize=7, frameon=False, loc="center right")
        fig.tight_layout(); save(fig, "fig7_pareto")

    # ---- Fig 8: sensitivity to sigma and dwell (3 seeds per setting)
    sens = rows[rows.experiment.isin(["sens_sigma", "sens_dwell"])]
    base = bal.assign(experiment="base")
    if not sens.empty:
        fams = ["W2", "W3", "W4"]
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0))
        for col, (key, exp, xlab, baseval) in enumerate([("sigma", "sens_sigma", "Switching-cost scale σ", 1.0),
                                                         ("dwell", "sens_dwell", "Dwell time $T_{dw}$ (epochs)", P.DWELL)]):
            d = pd.concat([sens[sens.experiment == exp], base[base.seed < 3]])
            d = d[d.family.isin(fams)]
            levels = sorted(d[key].unique()); pos = {v: i for i, v in enumerate(levels)}
            for meth in ["AURORA", "VERAONET-Rule", "VERAONET-Hyst", "Greedy", "Oracle"]:
                dm = d[d.method == meth].groupby([key, "seed"])[["switches_per_1k", "cum_cost"]].mean()
                g = dm.groupby(level=0).agg(["mean", ci95])
                x = np.array([pos[v] for v in g.index.values])
                for row, met in enumerate(["switches_per_1k", "cum_cost"]):
                    m_, c_ = g[(met, "mean")].values, g[(met, "ci95")].values
                    lo = np.minimum(c_, m_) if met == "switches_per_1k" else c_
                    axes[row, col].errorbar(x, m_, yerr=[lo, c_], color=MCOL[meth], lw=1.6 if meth == "AURORA" else 1.1,
                                            marker="o", ms=3.5, capsize=2, label=meth)
            for row, lab in enumerate(["Switches per 1,000 epochs", "Cumulative cost per episode"]):
                ax = axes[row, col]; ax.set_ylabel(lab); ax.grid(True)
                ax.axvline(pos[baseval], color=INK2, lw=0.7, ls=":")
                ax.set_xticks(range(len(levels))); ax.set_xticklabels([f"{v:g}" for v in levels])
            axes[1, col].set_xlabel(xlab)
        axes[0, 0].legend(fontsize=6.8, frameon=False)
        fig.tight_layout(); save(fig, "fig8_sensitivity")
        sens_tab = []
        for key, exp in [("sigma", "sens_sigma"), ("dwell", "sens_dwell")]:
            d = pd.concat([sens[sens.experiment == exp], base[base.seed < 3]]); d = d[d.family.isin(fams)]
            t = d.groupby([key, "method", "seed"])[["switches_per_1k", "cum_cost"]].mean().groupby(level=[0, 1]).mean().reset_index()
            t.insert(0, "parameter", key); sens_tab.append(t.rename(columns={key: "value"}))
        pd.concat(sens_tab).to_csv(os.path.join(RES, "sensitivity.csv"), index=False)

    # ---- Fig 9: learning curves DDQN vs PPO
    curves = {}
    for lab, cond in [("Double DQN", lambda j: j["exp"] == "main" and j.get("profile") == "balanced"),
                      ("PPO", lambda j: j["exp"] == "ablation" and j.get("ppo"))]:
        logs = [pd.DataFrame(r["log"]) for r in res if cond(r["job"])]
        if logs: curves[lab] = logs
    if curves:
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
        for lab, logs in curves.items():
            col = MCOL["AURORA"] if lab == "Double DQN" else MCOL["PPO learner"]
            ep = logs[0].episode.values
            for ax, met, sc in [(axes[0], "val_return", 1), (axes[1], "val_viol", 100)]:
                M = np.stack([l[met].values * sc for l in logs])
                m, c = M.mean(0), np.array([ci95(M[:, i]) for i in range(M.shape[1])])
                ax.plot(ep, m, color=col, lw=1.6, label=f"{lab} (n={len(logs)})"); ax.fill_between(ep, np.maximum(m - c, 0) if met == 'val_viol' else m - c, m + c, color=col, alpha=0.18, lw=0)
        axes[0].set_ylabel("Validation return (−Σ J)"); axes[1].set_ylabel("Constraint-violation rate (%)")
        for ax in axes: ax.set_xlabel("Training episode (576 epochs each)"); ax.grid(True)
        axes[0].legend(fontsize=7, frameon=False, loc="lower right")
        fig.tight_layout(); save(fig, "fig9_learning_curves")


# ------------------------------------------------------------------------ hypotheses
def hypotheses(main_df, bal, abl, rows):
    out = []
    sig = pd.read_csv(os.path.join(RES, "significance_cum_cost.csv"))
    sb = sig[sig.profile == "balanced"]
    for fam in ["W2", "W3"]:
        s = sb[(sb.workload == fam) & sb.baseline.isin(P.PROTOCOLS + ["VERAONET-Rule"])]
        lower = s[(s.diff_pct < 0) & (s.p_holm < 0.05)].baseline.tolist()
        notlower = s[~s.baseline.isin(lower)][["baseline", "diff_pct", "p_holm"]].round(4).to_dict("records")
        out.append(dict(hypothesis="H1", workload=fam,
                        verdict="supported" if not notlower else "not supported",
                        detail=f"significantly lower than {lower}; not lower than {notlower}"))
    sm = seed_means(bal, keys=("method", "family"))
    for fam in ["W2", "W3"]:
        a = sm[(sm.method == "AURORA") & (sm.family == fam)].switches_per_1k.mean()
        r = sm[(sm.method == "VERAONET-Rule") & (sm.family == fam)].switches_per_1k.mean()
        h = sm[(sm.method == "VERAONET-Hyst") & (sm.family == fam)].switches_per_1k.mean()
        out.append(dict(hypothesis="H2", workload=fam, verdict="ratio reported (the paper sets no numeric threshold)",
                        detail=f"switches/1k: AURORA {a:.2f}, Rule {r:.2f} (ratio {r / max(a, 1e-9):.1f}x), Hyst {h:.2f}"))
    w4 = sm[sm.family == "W4"].groupby("method").frac_risk_over_max.mean()
    abl4 = abl[abl.family == "W4"].groupby("method").frac_risk_over_max.mean() if not abl.empty else pd.Series(dtype=float)
    out.append(dict(hypothesis="H3", workload="W4", verdict="see detail",
                    detail=f"% epochs R>Rmax: AURORA {100 * w4.get('AURORA', np.nan):.2f}, Rule {100 * w4.get('VERAONET-Rule', np.nan):.2f}, "
                           f"w/o shield {100 * abl4.get('w/o shield', np.nan):.2f}"))
    if not abl.empty:
        a = pd.read_csv(os.path.join(RES, "ablation_significance.csv"))
        out.append(dict(hypothesis="H4", workload="W3", verdict="see detail", detail=a.round(4).to_dict("records")))
    w1 = bal[bal.family == "W1"]
    g = w1.groupby(["variant", "method"]).cum_cost.mean().unstack()
    best = g[[c for c in P.PROTOCOLS if c in g]].min(axis=1)
    gap = 100 * (g["AURORA"] - best) / best
    sw = w1[w1.method == "AURORA"].groupby("variant").switches_per_1k.mean()
    out.append(dict(hypothesis="H5", workload="W1", verdict="gap per load level reported (the paper sets no numeric threshold)",
                    detail={k: dict(gap_to_best_static_pct=round(float(gap[k]), 2), aurora_switches_per_1k=round(float(sw[k]), 2))
                            for k in gap.index}))
    pd.DataFrame(out).to_csv(os.path.join(RES, "hypotheses.csv"), index=False)
    with open(os.path.join(RES, "hypotheses.md"), "w") as f:
        for r in out:
            f.write(f"**{r['hypothesis']} ({r['workload']})**: {r['verdict']}. {r['detail']}\n\n")


if __name__ == "__main__":
    main()
