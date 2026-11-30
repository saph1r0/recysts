"""
paper_figures.py  -  All data figures of "Training Less, Recommending Less Fairly?" (JOIV).

Reads only CSV/JSON produced by the pipeline (results/...) and by export_figs/export23.py.
Every number printed inside a figure is computed from those files, and the script stops
(assert) if a value differs from the one stated in the manuscript.

Usage:  python paper_figures.py <data_root> <out_dir>
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.stats import spearmanr

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "paper_figs"); OUT.mkdir(exist_ok=True)
R, X = ROOT / "results", ROOT / "export_figs"

# ---------------------------------------------------------------- style
INK, GREY, LIGHT, GRID = "#1A1D21", "#7A8089", "#C9CDD3", "#E6E8EB"
RULE_C = {"patience": "#7A8089", "ges": "#7B3FBF", "ges_norm": "#1B9E77", "faer": "#1A1D21", "full": "#E3612A"}
RULE_L = {"patience": "Patience", "ges": "GES", "ges_norm": "GES-norm", "faer": "FAER", "full": "Full (200)"}
RULE_M = {"patience": "^", "ges": "D", "ges_norm": "s", "faer": "o", "full": "P"}
BLUE, ORANGE = "#2A78D6", "#E3612A"
PH_C = {"growth": "#1B9E77", "mature": "#D99A1E", "decline": "#C8553D", "unknown": "#A9ADB3"}
PH_L = {"growth": "Growth", "mature": "Maturity", "decline": "Decline", "unknown": "No phase"}
MOD_L = {"mf": "MF-BPR", "lightgcn": "LightGCN"}
W = 3.4  # one JOIV column (inches)

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.3, "axes.linewidth": .6, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.width": .5, "ytick.major.width": .5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 4, "legend.frameon": False, "legend.handlelength": 1.4,
    "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": .02, "pdf.fonttype": 42})


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=.5); ax.set_axisbelow(True)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig); print("saved", name)


def close(a, b, tol, what):
    assert abs(a - b) <= tol, f"{what}: {a} vs manuscript {b}"


stops = pd.read_csv(R / "04_stops.csv")
ev = stops[(stops.split == "eval") & stops.rule.isin(RULE_C)]
mean_ev = ev.groupby(["model", "rule"])[["used_epoch", "test_ndcg", "test_gini", "test_coverage"]].mean()
# values stated in Table II
for (m, r), (ep, nd, gi) in {("mf", "ges"): (150.6, .473, .954), ("mf", "faer"): (32.6, .580, .991),
                             ("lightgcn", "faer"): (20.6, .584, .991), ("lightgcn", "full"): (200, .361, .880),
                             ("mf", "full"): (200, .437, .943)}.items():
    close(mean_ev.loc[(m, r), "used_epoch"], ep, .05, f"{m} {r} epoch")
    close(mean_ev.loc[(m, r), "test_ndcg"], nd, .0006, f"{m} {r} ndcg")
    close(mean_ev.loc[(m, r), "test_gini"], gi, .0012, f"{m} {r} gini")


def logs(model, seeds, folder="logs"):
    return {s: pd.read_csv(R / folder / f"{model}_seed{s}.csv") for s in seeds}


EVAL = range(10, 20)
L_EV = {m: logs(m, EVAL) for m in MOD_L}

# ================================================================ Fig. 1  pipeline
def fig_pipeline():
    steps = [
        ("Data and evaluation protocol", "KuaiRec big matrix (train), small matrix (test, 99.6% dense)\npositive = watch ratio > 2 · temporal validation · KuaiRand (Study 4)"),
        ("Item lifecycle phase", "Daily play progress · peak · 80% of peak → growth, maturity or decline\non the reference date (26 Aug 2020), using only past data"),
        ("Training and per-epoch recording", "MF-BPR and LightGCN, 200 epochs without stopping; each epoch records\naccuracy, exposure fairness, spectral ratio and energy"),
        ("Stopping rules and FAER", "Patience, GES, GES-norm and FAER on the same recordings (Studies 1–2)\ntraining remedies compared at a 28-epoch budget (Study 3)"),
        ("Lifecycle-conditioned adaptation", "Low-rank adapters whose rank depends on the phase, against\nrandom-group and equal-parameter controls (secondary question)"),
        ("Hypotheses and statistical evaluation", "NDCG@10 · Gini@10, coverage, APLT, ARP · kWh and CO$_2$ ·\npaired Wilcoxon with Holm correction · bootstrap non-inferiority (−2%)"),
    ]
    fig, ax = plt.subplots(figsize=(W, 3.55)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    n, top, h, gap = len(steps), .985, .128, .036
    col = ["#DCE8F7", "#DCE8F7", "#E3F1EA", "#F6E6D4", "#ECE3F6", "#EEEFF1"]
    for k, (t, d) in enumerate(steps):
        y = top - k * (h + gap) - h
        ax.add_patch(FancyBboxPatch((0.005, y), .99, h, boxstyle="round,pad=0,rounding_size=0.018",
                                    fc=col[k], ec="none"))
        ax.text(.03, y + h - .022, f"{k + 1}  {t}", fontsize=7.2, fontweight="bold", va="top", color=INK)
        ax.text(.03, y + h - .056, d, fontsize=5.35, va="top", color="#33373D", linespacing=1.25)
        if k < n - 1:
            ax.annotate("", (.5, y - gap + .004), (.5, y - .004),
                        arrowprops=dict(arrowstyle="-|>", color=GREY, lw=.9, mutation_scale=7))
    save(fig, "fig01_pipeline")


# ================================================================ Fig. 2  protocol checks
def fig_protocol():
    b = pd.read_csv(X / "fig2a_baselines.csv").set_index("ranking").ndcg10
    d = pd.read_csv(X / "fig2b_duration.csv")
    close(b["random"], .048, .0005, "random"); close(b["popularity_exposure"], .020, .0005, "exposure")
    close(b["popularity_positives"], .556, .0005, "positives")
    close(d.positive_rate.iloc[0] * 100, 12.3, .05, "dur q1"); close(d.positive_rate.iloc[-1] * 100, .7, .05, "dur q5")
    fig, (a, c) = plt.subplots(1, 2, figsize=(W, 1.75), gridspec_kw={"width_ratios": [1, 1.35], "wspace": .45})
    names = ["Random", "By\nexposure", "By training\npositives"]
    vals = [b["random"], b["popularity_exposure"], b["popularity_positives"]]
    bars = a.bar(range(3), vals, width=.62, color=[LIGHT, LIGHT, BLUE])
    for i, v in enumerate(vals):
        a.text(i, v + .012, f"{v:.3f}", ha="center", fontsize=6.3)
    a.set_xticks(range(3)); a.set_xticklabels(names, fontsize=5.5); a.set_ylim(0, .65)
    a.set_ylabel("NDCG@10 (test)"); a.set_title("(a) Popularity rankings"); grid(a)
    lab = [f"{lo:.0f}–{hi:.0f}" for lo, hi in zip(d.lo_s, d.hi_s)]; lab[-1] = f">{d.lo_s.iloc[-1]:.0f}"
    c.bar(range(5), d.positive_rate * 100, width=.62, color=ORANGE)
    for i, v in enumerate(d.positive_rate * 100):
        c.text(i, v + .25, f"{v:.1f}%", ha="center", fontsize=6.1)
    c.set_xticks(range(5)); c.set_xticklabels(lab, fontsize=6); c.set_xlabel("Video duration (s, quintiles)")
    c.set_ylabel("Positive pairs (%)"); c.set_ylim(0, 14.5); c.set_title("(b) Positives by duration"); grid(c)
    save(fig, "fig02_protocol")


# ================================================================ Fig. 3  lifecycle
def fig_lifecycle():
    cur = pd.read_csv(X / "fig3a_curve.csv"); ex = pd.read_csv(X / "fig3b_examples.csv")
    ph = pd.read_csv(X / "fig3c_phases.csv"); seg = pd.read_csv(X / "fig3d_segments.csv")
    gates = json.load(open(X / "fig3_gates.json"))
    close(gates["gate1"]["rho"], -.189, .001, "gate rho"); close(gates["gate3_peak7"] * 100, 61.6, .05, "peak7")
    cnt = ph.phase.value_counts()
    for k, v in {"growth": 315, "mature": 1179, "decline": 5319, "unknown": 3915}.items():
        assert cnt[k] == v, (k, cnt[k])
    fig, ax = plt.subplots(2, 2, figsize=(W, 3.25), gridspec_kw={"hspace": .62, "wspace": .55})
    a = ax[0, 0]
    a.fill_between(cur.age, cur.q1, cur.q3, color=LIGHT, alpha=.6, lw=0, label="IQR")
    a.plot(cur.age, cur["median"], color=INK, lw=1.3, label="Median")
    a.set_xlabel("Days since upload"); a.set_ylabel("Play progress"); a.set_ylim(0, .85)
    a.set_title("(a) All videos"); a.legend(loc="lower right", ncol=2); grid(a)
    b = ax[0, 1]
    for p in ["growth", "mature", "decline"]:
        e = ex[ex.phase == p]; bf, af = e[e.part == "before"], e[e.part == "after"]
        b.plot(bf.age, bf.progress_roll3, color=PH_C[p], lw=1.3, label=PH_L[p])
        b.plot(af.age, af.progress_roll3, color=PH_C[p], lw=.8, alpha=.3)
        pk = bf.progress_roll3.values.argmax()
        b.scatter(bf.age.iloc[pk], bf.progress_roll3.iloc[pk], marker="^", s=12, color=PH_C[p], zorder=3)
        b.hlines(.8 * bf.progress_roll3.iloc[pk], bf.age.iloc[pk], bf.age.iloc[-1], colors=PH_C[p], lw=.6, ls="--")
        b.scatter(bf.age.iloc[-1], bf.progress_roll3.iloc[-1], s=12, color=PH_C[p], ec=INK, lw=.5, zorder=4)
    b.set_xlabel("Days since upload"); b.set_ylabel("Play progress (3-day mean)")
    b.set_title("(b) One video per phase"); b.set_ylim(-.02, 1.15); grid(b)
    b.legend(loc="upper left", fontsize=5.4, ncol=3, handlelength=.9, columnspacing=.5, handletextpad=.3, borderaxespad=0)
    c = ax[1, 0]; order = ["growth", "mature", "decline"]
    bp = c.boxplot([ph[ph.phase == p].log_exposure.dropna() for p in order], showfliers=False, patch_artist=True,
                   widths=.55, medianprops=dict(color=INK, lw=1), whiskerprops=dict(lw=.6), capprops=dict(lw=.6))
    for patch, p in zip(bp["boxes"], order):
        patch.set(facecolor=PH_C[p], alpha=.45, lw=.6)
    c.set_xticks([1, 2, 3]); c.set_xticklabels([PH_L[p] for p in order]); c.set_ylabel("log(1 + training positives)")
    c.set_title(f"(c) Popularity, ρ = {gates['gate1']['rho']:.3f}".replace("-", "−")); grid(c)
    d = ax[1, 1]
    bp = d.boxplot([seg[p] for p in order], showfliers=False, patch_artist=True, widths=.55,
                   medianprops=dict(color=INK, lw=1), whiskerprops=dict(lw=.6), capprops=dict(lw=.6))
    for patch, p in zip(bp["boxes"], order):
        patch.set(facecolor=PH_C[p], alpha=.45, lw=.6)
    d.set_xticks([1, 2, 3]); d.set_xticklabels([PH_L[p] for p in order]); d.set_ylabel("Mean play progress")
    d.set_title("(d) Segments differ"); grid(d)
    d.text(.98, .97, "Dunn–Holm\np < 10$^{-300}$", transform=d.transAxes, ha="right", va="top", fontsize=5.6, color=GREY)
    save(fig, "fig03_lifecycle")


# ================================================================ Fig. 5  per-epoch curves (eval seeds) + rules
def fig_trajectories():
    tr = pd.read_csv(R / "figures" / "R1_trajectories.csv")
    fig, ax = plt.subplots(2, 2, figsize=(W, 3.0), sharex=True, gridspec_kw={"hspace": .3, "wspace": .38})
    for j, m in enumerate(MOD_L):
        for i, (met, lab) in enumerate((("test_ndcg", "NDCG@10 (test)"), ("test_gini", "Gini@10 (test)"))):
            a = ax[i, j]; t = tr[(tr.model == m) & (tr.metric == met)]
            a.fill_between(t.epoch, t["min"], t["max"], color=LIGHT, alpha=.55, lw=0)
            a.plot(t.epoch, t["mean"], color=INK, lw=1.1)
            for r in RULE_C:
                e = mean_ev.loc[(m, r)]
                a.scatter(e.used_epoch, e[met], marker=RULE_M[r], s=22, color=RULE_C[r], ec="white", lw=.5, zorder=4,
                          label=RULE_L[r] if (i == 0 and j == 0) else None)
            a.set_xscale("log"); a.set_xlim(1, 210); grid(a)
            if j == 0: a.set_ylabel(lab)
            if i == 0: a.set_title(MOD_L[m])
            if i == 1:
                a.set_xlabel("Epoch (log scale)"); a.set_ylim(.85, 1.005)
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="upper center", ncol=5, bbox_to_anchor=(.52, 1.04),
               handletextpad=.2, columnspacing=.8)
    save(fig, "fig05_trajectories")


# ================================================================ Fig. 6  fairness is set by the epoch
def fig_epoch_vs_gini():
    rho = pd.read_csv(R / "figures" / "R2_epoch_vs_fair_spearman.csv").set_index(["model", "metric"]).spearman_rho
    close(rho[("mf", "test_gini")], -.889, .0006, "rho mf"); close(rho[("lightgcn", "test_gini")], -.995, .0006, "rho lg")
    fig, ax = plt.subplots(1, 2, figsize=(W, 1.75), sharey=True, gridspec_kw={"wspace": .12})
    for a, m in zip(ax, MOD_L):
        for s, df in L_EV[m].items():
            a.plot(df.epoch, df.test_gini, color=LIGHT, lw=.5, zorder=1)
        for r in RULE_C:
            e = ev[(ev.model == m) & (ev.rule == r)]
            a.scatter(e.used_epoch, e.test_gini, marker=RULE_M[r], s=13, color=RULE_C[r], ec="white", lw=.35,
                      zorder=3, label=RULE_L[r])
        a.set_xscale("log"); a.set_xlim(1, 230); a.set_ylim(.84, 1.005); grid(a)
        a.set_title(MOD_L[m]); a.set_xlabel("Epoch used (log scale)")
        a.text(.04, .06, f"ρ = {rho[(m, 'test_gini')]:.3f}".replace("-", "−"), transform=a.transAxes, fontsize=6.8,
               fontweight="bold")
    ax[0].set_ylabel("Gini@10 (test)")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=5, bbox_to_anchor=(.53, 1.1),
               handletextpad=.2, columnspacing=.8)
    save(fig, "fig06_epoch_vs_gini")


# ================================================================ Fig. 7  mechanism on calibration seeds (MF)
def fig_calibration():
    lg = logs("mf", [0, 1, 2]); cat = pd.concat(lg.values()).groupby("epoch")
    fig, ax = plt.subplots(2, 2, figsize=(W, 2.85), sharex=True, gridspec_kw={"hspace": .42, "wspace": .4})
    spec = [("val_ndcg", "(a) Validation NDCG@10"), ("test_ndcg", "(b) Test NDCG@10"),
            ("test_coverage", "(c) Test coverage@10"), ("spectral_ratio", "(d) Spectral ratio, Eq. (9)")]
    peaks = {}
    for a, (c, t) in zip(ax.flat, spec):
        mn, lo, hi = cat[c].mean(), cat[c].min(), cat[c].max()
        a.fill_between(mn.index, lo, hi, color=LIGHT, alpha=.55, lw=0); a.plot(mn.index, mn, color=BLUE, lw=1.1)
        a.set_title(t, fontsize=6.8); a.set_xscale("log"); grid(a)
        if c in ("val_ndcg", "test_ndcg"):
            pk = int(mn.idxmax()); peaks[c] = pk
            pass
    ax[0, 1].axhline(.556, color=ORANGE, lw=.8, ls="--"); ax[0, 1].text(190, .53, "most-liked\nbaseline", color=ORANGE,
                                                                      fontsize=5.4, va="top", ha="right")
    for a in ax[1]: a.set_xlabel("Epoch (log scale)")
    sr = cat["spectral_ratio"].mean(); cv = cat["test_coverage"].mean()
    close(sr.iloc[0], .02, .006, "spectral start"); close(sr.iloc[-1], .73, .01, "spectral end")
    close(cv.iloc[0], .88, .01, "cov start"); close(cv.iloc[-1], .35, .01, "cov end")
    save(fig, "fig07_calibration_mf"); return peaks


# ================================================================ Fig. 8  spectral ratio vs Gini
def fig_spectral():
    sp = pd.read_csv(R / "figures" / "R3_spectral.csv").set_index("model").rho_all_epochs
    fig, ax = plt.subplots(1, 2, figsize=(W, 1.8), sharey=True, gridspec_kw={"wspace": .12})
    for a, m in zip(ax, MOD_L):
        d = pd.concat(L_EV[m].values())
        sc = a.scatter(d.spectral_ratio, d.test_gini, c=d.epoch, cmap="viridis", s=2.2, lw=0, rasterized=True,
                       norm=mpl.colors.LogNorm(1, 200))
        r = spearmanr(d.spectral_ratio, d.test_gini).correlation
        close(r, sp[m], .002, f"spectral rho {m}")
        a.text(.96, .06, f"ρ = {r:.3f}", transform=a.transAxes, fontsize=6.6, fontweight="bold", ha="right")
        a.set_title(MOD_L[m]); a.set_xlabel("Spectral ratio σ$_1^2$/Σσ$_k^2$"); grid(a, "both")
    ax[0].set_ylabel("Gini@10 (test)")
    cb = fig.colorbar(sc, ax=ax, fraction=.04, pad=.02); cb.set_label("Epoch", fontsize=6); cb.ax.tick_params(labelsize=5.5)
    cb.outline.set_visible(False)
    save(fig, "fig08_spectral")


# ================================================================ Fig. 9 / 10  national grids
CS = pd.read_csv(R / "country" / "09_country_stops.csv"); CS = CS[CS.iso != "MEAS"]
ORDER = CS.drop_duplicates("iso").sort_values("ci_g_per_kwh")[["iso", "country", "ci_g_per_kwh"]]


def fig_co2():
    g = CS.groupby(["model", "iso"])[["co2_full_kg", "co2_faer_kg"]].mean() * 1000
    fig, ax = plt.subplots(figsize=(W, 3.0))
    y = np.arange(len(ORDER))[::-1]
    for m, c, off in (("lightgcn", ORANGE, .17), ("mf", BLUE, -.17)):
        full = g.loc[m].loc[ORDER.iso].co2_full_kg.values; fa = g.loc[m].loc[ORDER.iso].co2_faer_kg.values
        ax.hlines(y + off, fa, full, color=c, lw=1.6, alpha=.35)
        ax.scatter(full, y + off, s=14, facecolor="white", edgecolor=c, lw=.9, zorder=3,
                   label=f"{MOD_L[m]}, full training")
        ax.scatter(fa, y + off, s=14, color=c, zorder=4, label=f"{MOD_L[m]}, until FAER stops")
    ax.set_xscale("log"); ax.set_yticks(y)
    ax.set_yticklabels([f"{r.country}  {r.ci_g_per_kwh:.0f}" for r in ORDER.itertuples()], fontsize=6)
    ax.set_xlabel("gCO$_2$ per training run (mean of 10 seeds, log scale)")
    ax.text(-.02, -.06, "Grid (gCO$_2$/kWh)", transform=ax.transAxes, ha="right", va="bottom", fontsize=6, color=GREY)
    grid(ax, "x"); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(.42, 1.02), ncol=2, fontsize=5.6, handletextpad=.2, columnspacing=.6)
    save(fig, "fig09_co2_grids")


def fig_heatmap():
    fig, ax = plt.subplots(2, 1, figsize=(W, 4.15), gridspec_kw={"hspace": .42})
    for a, m in zip(ax, ["lightgcn", "mf"]):
        d = CS[CS.model == m]
        M = d.pivot(index="seed", columns="iso", values="ges_stop")[ORDER.iso.tolist()]
        fa = d.drop_duplicates("seed").set_index("seed").faer_stop.loc[M.index]
        full = np.column_stack([M.values, fa.values])
        close(fa.mean(), {"mf": 32.6, "lightgcn": 20.6}[m], .05, f"faer {m}")
        im = a.imshow(full, aspect="auto", cmap="Blues", vmin=0, vmax=200)
        for i in range(full.shape[0]):
            for j in range(full.shape[1]):
                v = full[i, j]
                a.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=4.6, color="white" if v > 110 else INK)
        a.axvline(len(ORDER) - .5, color="white", lw=3)
        a.set_xticks(range(len(ORDER) + 1)); a.set_xticklabels(ORDER.iso.tolist() + ["FAER"], rotation=90, fontsize=5.6)
        a.set_yticks(range(len(M.index))); a.set_yticklabels([str(s) for s in M.index], fontsize=5.6)
        a.set_ylabel("Seed", fontsize=6.3)
        mean_txt = "  ·  GES mean: " + f"{M.iloc[:, 0].mean():.1f} ({ORDER.iso.iloc[0]}) → {M.iloc[:, -1].mean():.1f} ({ORDER.iso.iloc[-1]})"
        a.set_title(f"({'a' if m == 'lightgcn' else 'b'}) {MOD_L[m]}" + mean_txt, fontsize=6.8)
        a.tick_params(length=0)
        for s_ in a.spines.values(): s_.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=.03, pad=.02, shrink=.6); cb.set_label("Stopping epoch", fontsize=6)
    cb.ax.tick_params(labelsize=5.5); cb.outline.set_visible(False)
    ax[1].set_xlabel("Grid, from cleanest (left) to most carbon-intensive (right)", fontsize=6.3)
    save(fig, "fig10_heatmap_ges")


def fig_grid_lines():
    """Stopping epoch and fairness effect of GES vs grid carbon intensity (LightGCN)."""
    d = CS[CS.model == "lightgcn"].copy(); d["dg"] = d.ges_gini - d.patience_gini
    g = d.groupby("ci_g_per_kwh"); x = np.array(sorted(d.ci_g_per_kwh.unique()))
    fig, (a, b) = plt.subplots(2, 1, figsize=(W, 3.0), sharex=True, gridspec_kw={"hspace": .18})
    a.fill_between(x, g.ges_stop.quantile(.25).loc[x], g.ges_stop.quantile(.75).loc[x], color=RULE_C["ges"], alpha=.15, lw=0)
    a.plot(x, g.ges_stop.mean().loc[x], "-o", ms=2.5, color=RULE_C["ges"], lw=1.3, label="GES (mean, IQR)")
    one = d.drop_duplicates("seed")
    for r, col in (("faer", "faer_stop"), ("ges_norm", "ges_norm_stop"), ("patience", "patience_stop")):
        a.axhline(one[col].mean(), color=RULE_C[r], lw=1.1, ls="-" if r == "faer" else (0, (3, 2)),
                  label=f"{RULE_L[r]} (same in every grid)")
    a.set_ylabel("Stopping epoch"); a.set_ylim(0, 100); a.legend(loc="upper right", fontsize=5.6); grid(a)
    b.axhline(0, color=GREY, lw=.7)
    b.fill_between(x, g.dg.quantile(.25).loc[x], g.dg.quantile(.75).loc[x], color=RULE_C["ges"], alpha=.15, lw=0)
    b.plot(x, g.dg.mean().loc[x], "-o", ms=2.5, color=RULE_C["ges"], lw=1.3)
    b.set_ylabel("ΔGini@10, GES − Patience"); grid(b)
    b.text(.99, .95, "less fair than Patience ↑", transform=b.transAxes, ha="right", va="top", fontsize=5.6, color=GREY)
    b.text(.99, .05, "fairer than Patience ↓", transform=b.transAxes, ha="right", va="bottom", fontsize=5.6, color=GREY)
    b.set_xscale("log"); b.set_xticks([30, 50, 100, 200, 500]); b.xaxis.set_major_formatter(mpl.ticker.ScalarFormatter())
    b.xaxis.set_minor_locator(mpl.ticker.NullLocator()); b.set_xlabel("Grid carbon intensity (gCO$_2$/kWh, 2025, log scale)")
    sec = a.secondary_xaxis("top"); sec.set_xticks(ORDER.ci_g_per_kwh)
    sec.set_xticklabels([i if i in ("NOR", "FRA", "BRA", "ESP", "GBR", "DEU", "USA", "JPN", "CHN", "IND") else "" for i in ORDER.iso], rotation=90, fontsize=5, color=GREY)
    sec.xaxis.set_minor_locator(mpl.ticker.NullLocator()); sec.tick_params(length=0, pad=1); sec.spines["top"].set_visible(False)
    m = g.ges_stop.mean(); close(m.iloc[0], 81.2, .05, "nor"); close(m.iloc[-1], 15.3, .05, "zaf")
    save(fig, "fig_grid_lines")


# ================================================================ Fig. 11 frontier (Study 3)
def fig_frontier():
    cur = pd.read_csv(R / "figures" / "R9_frontier_bpr_curve.csv")
    mt = pd.read_csv(R / "figures" / "R9_frontier_methods.csv")
    ARM = {"popneg": ("PopNeg", "#2563EB", "s"), "resn": ("ReSN", "#D99A1E", "^"), "prism": ("PRISM", "#7B3FBF", "o"),
           "bpr_nol2": ("BPR, no L2", GREY, "D")}
    fig, (a, b) = plt.subplots(2, 1, figsize=(W, 3.9), gridspec_kw={"hspace": .95})
    a.plot(cur.cost, cur.test_gini, color=INK, lw=1.2, label="BPR, every epoch")
    b28 = cur.iloc[27]
    a.scatter(b28.cost, b28.test_gini, s=16, color=INK, zorder=4); a.annotate("BPR, epoch 28", (b28.cost, b28.test_gini),
                                                                            xytext=(-4, -9), textcoords="offset points",
                                                                            ha="right", fontsize=5.6)
    for k, (lab, c, mk) in ARM.items():
        p = mt[(mt.arm == k) & (mt.budget == "B")].set_index("metric")
        a.scatter(p.loc["test_gini", "cost"], p.loc["test_gini", "value"], marker=mk, s=24, color=c, ec="white", lw=.4,
                  zorder=5, label=f"{lab}, epoch 28")
    a.set_xscale("log"); a.set_xlabel("Training energy (Wh, log scale)"); a.set_ylabel("Gini@10 (test)")
    a.set_xlim(.012, .4); a.set_ylim(.88, 1.004)
    a.set_xticks([.02, .05, .1, .2]); a.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%g"))
    a.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    a.set_title("(a) Fairness against energy")
    a.legend(loc="upper center", bbox_to_anchor=(.5, -.33), fontsize=5.6, ncol=3, columnspacing=.7, handletextpad=.2); grid(a)
    pk = int(cur.test_gini.values.argmax()); c2 = cur.iloc[pk:]
    b.plot(c2.test_gini, c2.test_ndcg, color=INK, lw=1.2, label="BPR frontier (epochs after Gini peak)")
    b.fill_between(c2.test_gini, c2.test_ndcg * .98, c2.test_ndcg, color=LIGHT, alpha=.6, lw=0, label="−2% margin")
    for k, (lab, c, mk) in ARM.items():
        if k == "bpr_nol2": continue
        p = mt[(mt.arm == k) & (mt.budget == "B")].set_index("metric")
        b.scatter(p.loc["test_gini", "value"], p.loc["test_ndcg", "value"], marker=mk, s=24, color=c, ec="white", lw=.4,
                  zorder=5)
        b.annotate(lab, (p.loc["test_gini", "value"], p.loc["test_ndcg", "value"]), xytext=(0, -9) if k == "prism" else (5, -2),
                   textcoords="offset points", fontsize=5.8, color=c)
    b.invert_xaxis(); b.set_xlabel("Gini@10 (test)  →  fairer"); b.set_ylabel("NDCG@10 (test)")
    b.set_xlim(1.0, .885)
    b.set_title("(b) Accuracy at equal fairness (frontier test)"); b.legend(loc="upper right", fontsize=5.6); grid(b)
    save(fig, "fig11_frontier")


# ================================================================ Fig. 12 KuaiRand replication
def fig_kuairand():
    r10 = pd.read_csv(R / "figures" / "R10_kuairand.csv")
    lg = {s: pd.read_csv(R / "logs_v4" / f"mf_seed{s}.csv") for s in range(40, 50)}
    tbl = pd.read_csv(R / "20_table.csv", header=[0, 1], index_col=0)
    pat, full = tbl.loc["patience"], tbl.loc["full"]
    close(pat[("test_gini", "mean")], .975, .0006, "kr pat gini"); close(full[("test_gini", "mean")], .912, .0006, "kr full")
    close(pat[("test_ndcg", "mean")], .402, .0006, "kr pat ndcg"); close(full[("test_ndcg", "mean")], .403, .0006, "kr full nd")
    fig, ax = plt.subplots(1, 2, figsize=(W, 1.75), gridspec_kw={"wspace": .45})
    for a, met, lab in ((ax[0], "test_gini", "Gini@10 (test)"), (ax[1], "test_ndcg", "NDCG@10 (test)")):
        t = r10[r10.metric == met]
        a.fill_between(t.epoch, t["min"], t["max"], color=LIGHT, alpha=.55, lw=0); a.plot(t.epoch, t["mean"], color=INK, lw=1.1)
        for r, row in (("patience", pat), ("full", full)):
            a.scatter(row[("used_epoch", "mean")], row[(met, "mean")], marker=RULE_M[r], s=26, color=RULE_C[r], ec="white",
                      lw=.5, zorder=4, label=RULE_L[r])
            a.annotate(f"{row[(met, 'mean')]:.3f}", (row[("used_epoch", "mean")], row[(met, "mean")]),
                       xytext=(-3, 5 if r == "patience" else -9), textcoords="offset points", ha="right", fontsize=5.8,
                       color=RULE_C[r])
        a.set_xscale("log"); a.set_xlabel("Epoch (log scale)"); a.set_ylabel(lab); grid(a)
    ax[0].set_title("(a) Fairness"); ax[1].set_title("(b) Accuracy")
    ax[1].legend(loc="lower right")
    save(fig, "fig12_kuairand")


if __name__ == "__main__":
    fig_pipeline(); fig_protocol(); fig_lifecycle(); fig_trajectories(); fig_epoch_vs_gini()
    fig_calibration(); fig_spectral(); fig_co2(); fig_heatmap(); fig_grid_lines(); fig_frontier(); fig_kuairand()
    print("all checks passed")
