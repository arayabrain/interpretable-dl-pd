"""
Statistical tests on feature attribution scores (IG & Occlusion).

Figure 1 (Main):
  Vertical grouped bar plot (rising / horizontal / falling) matching the
  original Fig 2a/2b style, with 1-sample Wilcoxon signed-rank test
  significance markers above each feature group.

Figure S – Combined:
  Ranked horizontal bar plot (median, all phases combined) with pairwise
  Wilcoxon signed-rank (paired) brackets between adjacent features.

Figures S – Per Phase (separate files):
  Ranked horizontal bar plot for rising / horizontal / falling individually.
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
import warnings

matplotlib.rcParams["font.family"] = "Times New Roman"
matplotlib.rcParams["mathtext.fontset"] = "stix"

# ── Feature labels ────────────────────────────────────────────────────────────
feature_labels = [
    "Pressure",
    "Angle",
    "Gyro X",
    "Gyro Y",
    "Gyro Z",
    "Gyro X * Gyro Y * Gyro Z",
    r"SQRT(GyroX$^2$ + GyroY$^2$ + GyroZ$^2$)",
    "Accel X",
    "Accel Y",
    "Accel Z",
    "Accel X * Accel Y * Accel Z",
    r"SQRT(AccelX$^2$ + AccelY$^2$ + AccelZ$^2$)",
    "Velocity X",
    "Velocity Y",
    "Velocity Z",
    r"SQRT(VelocityX$^2$ + VelocityY$^2$ + VelocityZ$^2$)",
    "Position X",
    "Position Y",
    "Position Z",
    r"SQRT(PosX$^2$ + PosY$^2$ + PosZ$^2$)",
]

feature_labels_short = [
    "Pressure",
    "Angle",
    "Gyro X",
    "Gyro Y",
    "Gyro Z",
    "Gyro X*Y*Z",
    r"$\|\mathbf{Gyro}\|$",
    "Accel X",
    "Accel Y",
    "Accel Z",
    "Accel X*Y*Z",
    r"$\|\mathbf{Accel}\|$",
    "Velocity X",
    "Velocity Y",
    "Velocity Z",
    r"$\|\mathbf{Velocity}\|$",
    "Position X",
    "Position Y",
    "Position Z",
    r"$\|\mathbf{Position}\|$",
]

N_FEATURES = 20
phase_keys = ["rising", "middle", "falling"]
legend_labels = ["rising", "horizontal", "falling"]
phase_colors_bar = ["#1f77b4", "#ff7f0e", "#2ca02c"]

GROUP_MAP = {
    "Pressure": "#E74C3C",
    "Angle": "#E67E22",
    "Gyro": "#3498DB",
    "Accel": "#2ECC71",
    "Velocity": "#9B59B6",
    "Position": "#1ABC9C",
}


def _get_group_color(feat_idx):
    lab = feature_labels_short[feat_idx]
    for key, color in GROUP_MAP.items():
        if key in lab:
            return color
    return "#95A5A6"


# ── Statistical helpers ───────────────────────────────────────────────────────
def wilcoxon_test_per_feature(abs_attr):
    n_features = abs_attr.shape[1]
    pvals = np.ones(n_features)
    for j in range(n_features):
        col = abs_attr[:, j]
        col = col[~np.isnan(col)]
        col_nz = col[col != 0]
        if len(col_nz) < 10:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, p = wilcoxon(col_nz, alternative="greater")
        pvals[j] = p
    return pvals


def significance_marker(p):
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    return "n.s."


def pairwise_wilcoxon(abs_attr, rank_order):
    """
    Paired Wilcoxon signed-rank test between adjacent features in rank_order.
    Each row is the same sample, so features are paired.
    Returns list of (feat_i, feat_j, p_corrected, marker).
    """
    n_comp = len(rank_order) - 1
    results = []
    for idx in range(n_comp):
        i, j = rank_order[idx], rank_order[idx + 1]
        ci, cj = abs_attr[:, i], abs_attr[:, j]
        mask = ~(np.isnan(ci) | np.isnan(cj))
        diff = ci[mask] - cj[mask]
        diff_nz = diff[diff != 0]
        if len(diff_nz) < 10:
            results.append((i, j, 1.0, "n.s."))
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, p = wilcoxon(diff_nz, alternative="two-sided")
        p_corr = min(p * n_comp, 1.0)
        results.append((i, j, p_corr, significance_marker(p_corr)))
    return results


# ─────────────────────────────────────────────────────────────────────────────
#  Core ranked bar-plot (mean-based, with SEM error bars)
# ─────────────────────────────────────────────────────────────────────────────
def plot_ranked_barh(abs_attr, title, panel_label, fname_stem, ax=None):
    """
    Standalone ranked horizontal bar plot.
    Bar height = mean, error bars = SEM.
    Sorted by mean descending.  Pairwise Wilcoxon signed-rank (paired) brackets.
    If ax is provided, draw into that axes (for combined figure).
    """
    standalone = ax is None
    means = np.nanmean(abs_attr, axis=0)
    n_valid = np.sum(~np.isnan(abs_attr), axis=0)
    sems = np.nanstd(abs_attr, axis=0, ddof=1) / np.sqrt(n_valid)

    rank_order = np.argsort(means)[::-1]
    ranked_means = means[rank_order]
    ranked_sems = sems[rank_order]
    ranked_labels = [feature_labels[i] for i in rank_order]
    group_colors = [_get_group_color(i) for i in rank_order]

    if standalone:
        fig, ax = plt.subplots(figsize=(11, 8), dpi=150)
    y_pos = np.arange(N_FEATURES)

    ax.barh(
        y_pos,
        ranked_means,
        xerr=ranked_sems,
        color=group_colors,
        edgecolor="black",
        linewidth=0.4,
        capsize=2,
        error_kw={"elinewidth": 0.8, "capthick": 0.8},
        height=0.7,
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(ranked_labels, fontsize=12, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Mean |Attribution|  (error bars: SEM)", fontsize=14, fontweight="bold")
    ax.tick_params(axis="x", labelsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel label (skip if empty)
    if panel_label:
        ax.text(-0.02, 1.03, f"{panel_label}", transform=ax.transAxes,
                fontsize=20, fontweight="bold", va="bottom")

    # ── Pairwise brackets ─────────────────────────────────────────────────────
    pw_results = pairwise_wilcoxon(abs_attr, rank_order)
    x_max = ax.get_xlim()[1]
    bx_start = x_max * 1.02
    bx_mid = x_max * 1.06

    for ri, (fi, fj, p_c, mk) in enumerate(pw_results):
        y1, y2, ym = ri, ri + 1, ri + 0.5
        if mk == "***":
            bc = "#C0392B"
        elif mk == "**":
            bc = "#E74C3C"
        elif mk == "*":
            bc = "#E67E22"
        else:
            bc = "#BDC3C7"
        ax.plot([bx_start, bx_mid, bx_mid, bx_start], [y1, y1, y2, y2],
                color=bc, linewidth=1.0, clip_on=False)
        ax.text(bx_mid + x_max * 0.005, ym, mk,
                va="center", ha="left", fontsize=9,
                fontweight="bold", color=bc, clip_on=False)

    ax.set_xlim(ax.get_xlim()[0], ax.get_xlim()[1] * 1.25)

    if standalone:
        plt.tight_layout()
        plt.savefig(f"png/{fname_stem}.png", dpi=300, bbox_inches="tight")
        plt.savefig(f"pdf/{fname_stem}.pdf", bbox_inches="tight")
        plt.show()
        print(f"Saved: {fname_stem}.png / .pdf")

    # ── Console output ────────────────────────────────────────────────────────
    n_comp = len(pw_results)
    print(f"\n  Pairwise Wilcoxon signed-rank (paired) (Bonferroni k={n_comp})")
    print(f"  {'-'*65}")
    for ri, (fi, fj, p_c, mk) in enumerate(pw_results):
        print(f"  Rank {ri+1:>2} vs {ri+2:<2}: "
              f"{feature_labels_short[fi]:<22} vs "
              f"{feature_labels_short[fj]:<22} p={p_c:.2e}  {mk}")

    return rank_order, pw_results


# ─────────────────────────────────────────────────────────────────────────────
#  Helper: draw vertical grouped bar into a given axes
# ─────────────────────────────────────────────────────────────────────────────
def plot_grouped_bar_on_ax(ax, means_phase, sems_phase, pvals_corr,
                           panel_label, title, ylim_top, ylim_bottom=0):
    """Draw the per-phase vertical grouped bar chart onto *ax*."""
    n_f = means_phase.shape[1]
    x = np.arange(n_f)
    width = 0.26

    for i, (label, color) in enumerate(zip(legend_labels, phase_colors_bar)):
        ax.bar(x + (i - 1) * width, means_phase[i], width,
               yerr=sems_phase[i], label=label, color=color,
               edgecolor="black", linewidth=0.4, capsize=2,
               error_kw={"elinewidth": 0.8, "capthick": 0.8})

    for j in range(n_f):
        mh = max(means_phase[i, j] + sems_phase[i, j] for i in range(3))
        mk = significance_marker(pvals_corr[j])
        if mk != "n.s.":
            ax.text(x[j], mh + ylim_top * 0.015, mk,
                    ha="center", va="bottom", fontsize=7,
                    fontweight="bold", color="#C0392B")

    ax.set_xticks(x)
    ax.set_xticklabels(feature_labels, rotation=45, ha="right", fontsize=13)
    ax.set_ylabel("Attribution", fontsize=17)
    ax.set_ylim(ylim_bottom, ylim_top)
    if ylim_bottom < 0:
        ax.axhline(y=0, color="black", linewidth=0.5)
    ax.tick_params(axis="y", labelsize=14)
    ax.legend(fontsize=10, frameon=True, loc="upper right",
              edgecolor="black", fancybox=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if title:
        ax.set_title(title, fontsize=15, fontweight="bold", pad=10)
    if panel_label:
        ax.text(-0.04, 1.04, f"{panel_label}", transform=ax.transAxes,
                fontsize=20, fontweight="bold", va="bottom")


# ═══════════════════════════════════════════════════════════════════════════════
#  Helper: load & prepare data for one method
# ═══════════════════════════════════════════════════════════════════════════════
def _load_method_data(npz_path, method_name):
    """Return dict with everything needed for plotting one method."""
    data = np.load(npz_path, allow_pickle=True)

    means_phase, sems_phase = [], []
    for key in phase_keys:
        arr = data[key]
        nv = np.sum(~np.isnan(arr), axis=0)
        means_phase.append(np.nanmean(arr, axis=0))
        sems_phase.append(np.nanstd(arr, axis=0, ddof=1) / np.sqrt(nv))
    means_phase = np.array(means_phase)
    sems_phase = np.array(sems_phase)

    combined = np.concatenate([data[k] for k in phase_keys], axis=0)
    abs_attr = np.abs(combined)

    pvals_raw = wilcoxon_test_per_feature(abs_attr)
    pvals_corr = np.minimum(pvals_raw * N_FEATURES, 1.0)

    overall_means = np.nanmean(abs_attr, axis=0)
    overall_medians = np.nanmedian(abs_attr, axis=0)
    rank_order = np.argsort(overall_means)[::-1]

    # Print Wilcoxon table
    print(f"\n{'='*70}")
    print(f"  {method_name}: Wilcoxon signed-rank test (H0: median=0)")
    print(f"  Bonferroni correction (k={N_FEATURES})")
    print(f"{'='*70}")
    print(f"  {'Rank':<5} {'Feature':<25} {'Mean':>8} {'Median':>8} "
          f"{'p_corr':>10} {'Sig':>5}")
    print(f"  {'-'*63}")
    for r, idx in enumerate(rank_order, 1):
        print(f"  {r:<5} {feature_labels_short[idx]:<25} "
              f"{overall_means[idx]:8.4f} {overall_medians[idx]:8.4f} "
              f"{pvals_corr[idx]:10.2e} "
              f"{significance_marker(pvals_corr[idx]):>5}")

    return dict(data=data, means_phase=means_phase, sems_phase=sems_phase,
                abs_attr=abs_attr, pvals_corr=pvals_corr)


# ═══════════════════════════════════════════════════════════════════════════════
#  Main routine – individual plots (standalone)
# ═══════════════════════════════════════════════════════════════════════════════
def make_plots(npz_path, method_name, short_title, panel_label,
               ylim_top, ylim_bottom=0):
    d = _load_method_data(npz_path, method_name)
    means_phase = d["means_phase"]
    sems_phase = d["sems_phase"]
    abs_attr = d["abs_attr"]
    pvals_corr = d["pvals_corr"]
    data = d["data"]

    # ── Main – vertical grouped bar ──────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(14, 5.5), dpi=150)
    plot_grouped_bar_on_ax(ax, means_phase, sems_phase, pvals_corr,
                           panel_label=panel_label, title="",
                           ylim_top=ylim_top, ylim_bottom=ylim_bottom)
    plt.tight_layout()
    fn = f"Fig_stat_{method_name.replace(' ', '_')}_Wilcoxon"
    plt.savefig(f"png/{fn}.png", dpi=300, bbox_inches="tight")
    plt.savefig(f"pdf/{fn}.pdf", bbox_inches="tight")
    plt.show()
    print(f"Saved: {fn}.png / .pdf")

    # ── Supplementary – Combined ─────────────────────────────────────────────
    mn = method_name.replace(" ", "_")
    print(f"\n--- {method_name}: Combined (all phases) ---")
    plot_ranked_barh(
        abs_attr,
        title=f"{method_name}: Feature Ranking (all phases)",
        panel_label="",
        fname_stem=f"FigS_stat_{mn}_Wilcoxon_paired_combined",
    )

    # ── Supplementary – Per Phase ────────────────────────────────────────────
    for phase_idx, (key, phase_name) in enumerate(
        zip(phase_keys, legend_labels)
    ):
        phase_data = np.abs(data[key])
        print(f"\n--- {method_name}: {phase_name} ---")
        plot_ranked_barh(
            phase_data,
            title=f"{method_name}: Feature Ranking – {phase_name}",
            panel_label="",
            fname_stem=f"FigS_stat_{mn}_Wilcoxon_paired_{phase_name}",
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  Combined 4-panel Figure 2
# ═══════════════════════════════════════════════════════════════════════════════
def make_combined_figure(base="."):
    """
    Create a single 4-panel figure:
      a: IG ranked barh (all phases combined)
      b: Occlusion ranked barh (all phases combined)
      c: IG vertical grouped bar (per-phase)
      d: Occlusion vertical grouped bar (per-phase)
    """
    ig = _load_method_data(f"{base}/Fig2a_IG_phases.npz", "Integrated Gradients")
    oc = _load_method_data(f"{base}/Fig2b_Occlusion_phases.npz", "Occlusion")

    # ── Layout: 2 rows ───────────────────────────────────────────────────────
    # Row 1: two ranked horizontal bar plots  (a, b) – tall
    # Row 2: two vertical grouped bar plots   (c, d) – shorter
    fig = plt.figure(figsize=(24, 22), dpi=150)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1],
                          hspace=0.35, wspace=0.35)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # ── a: IG ranked barh ────────────────────────────────────────────────────
    plot_ranked_barh(
        ig["abs_attr"],
        title="Integrated Gradients: Feature Ranking (all phases)",
        panel_label="a",
        fname_stem="",
        ax=ax_a,
    )

    # ── b: Occlusion ranked barh ─────────────────────────────────────────────
    plot_ranked_barh(
        oc["abs_attr"],
        title="Occlusion: Feature Ranking (all phases)",
        panel_label="b",
        fname_stem="",
        ax=ax_b,
    )

    # ── c: IG vertical grouped bar ───────────────────────────────────────────
    plot_grouped_bar_on_ax(
        ax_c, ig["means_phase"], ig["sems_phase"], ig["pvals_corr"],
        panel_label="c", title="Integrated Gradient",
        ylim_top=0.42, ylim_bottom=0,
    )

    # ── d: Occlusion vertical grouped bar ────────────────────────────────────
    plot_grouped_bar_on_ax(
        ax_d, oc["means_phase"], oc["sems_phase"], oc["pvals_corr"],
        panel_label="d", title="Occlusion",
        ylim_top=0.42, ylim_bottom=-0.1,
    )

    plt.savefig("png/Fig2_combined.png", dpi=300, bbox_inches="tight")
    plt.savefig("pdf/Fig2_combined.pdf", bbox_inches="tight")
    plt.show()
    print("Saved: Fig2_combined.png / .pdf")


# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    base = "."

    # Individual plots (standalone)
    make_plots(
        f"{base}/Fig2a_IG_phases.npz",
        method_name="Integrated Gradients",
        short_title="IG",
        panel_label="",
        ylim_top=0.42,
    )

    make_plots(
        f"{base}/Fig2b_Occlusion_phases.npz",
        method_name="Occlusion",
        short_title="Occlusion",
        panel_label="",
        ylim_top=0.42,
        ylim_bottom=-0.1,
    )

    # Combined 4-panel Figure 2
    make_combined_figure(base)
