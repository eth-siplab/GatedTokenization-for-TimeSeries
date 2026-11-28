# analyze_insights_v3.py
import os, json, argparse, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import font_manager, rcParams
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages

def ensure_dir(p): os.makedirs(p, exist_ok=True)

def _slugify(text):
    text = re.sub(r"[^a-zA-Z0-9]+", "_", str(text).strip().lower())
    return text.strip("_")

def configure_plot_style():
    sns.set_theme(style="whitegrid")

    font_candidates = [
        os.path.join(os.path.dirname(__file__), "Raleway", "static", "Raleway-Regular.ttf"),
        os.path.join(os.path.dirname(__file__), "Raleway", "Raleway-VariableFont_wght.ttf"),
    ]

    font_path = next((p for p in font_candidates if os.path.exists(p)), None)
    if font_path:
        font_manager.fontManager.addfont(font_path)
        font_name = font_manager.FontProperties(fname=font_path).get_name()
        rcParams["font.family"] = [font_name]
        rcParams["font.sans-serif"] = [font_name]

    rcParams["pdf.fonttype"] = 42
    rcParams["ps.fonttype"] = 42
    rcParams["svg.fonttype"] = "none"
    rcParams["font.size"] = 15
    rcParams["axes.titlesize"] = 15
    rcParams["axes.labelsize"] = 15
    rcParams["xtick.labelsize"] = 15
    rcParams["ytick.labelsize"] = 15
    rcParams["legend.fontsize"] = 15
    rcParams["legend.title_fontsize"] = 15
    rcParams["figure.titlesize"] = 15

def add_hue_and_exp_legend(fig, hue_values, hue_title, exp_labels=("A", "B")):
    handles = []

    palette = sns.color_palette(n_colors=len(hue_values))
    for color, hue_value in zip(palette, hue_values):
        handles.append(
            Line2D([0], [0], color=color, lw=2, label=f"{hue_title}: {hue_value}")
        )

    handles.extend([
        Line2D([0], [0], color="black", lw=2, linestyle="-", label=f"Solid = Exp {exp_labels[0]}"),
        Line2D([0], [0], color="black", lw=2, linestyle="--", label=f"Dashed = Exp {exp_labels[1]}"),
    ])

    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=min(4, len(handles)),
        frameon=True,
        title="Legend",
    )

def move_facet_legend_bottom(g, ncol=None, y=0.02):
    legend = getattr(g, "_legend", None)
    if legend is None:
        return

    legend.set_bbox_to_anchor((0.5, y), transform=g.fig.transFigure)
    legend._loc = 8
    legend.set_frame_on(True)

    if ncol is not None:
        try:
            legend.set_ncols(ncol)
        except AttributeError:
            legend._ncols = ncol

def export_figures(figures, pdf):
    for _, fig in figures:
        pdf.savefig(fig)
        plt.close(fig)
    return len(figures)

def variant_name(v):
    # NOTE: In curious.py, variant=4 is "FreqBands + bursty non-stationary noise"
    # (If you also have older runs where v4 meant something else, rename this mapping accordingly.)
    return {
        1: "FreqBands (AWGN)",
        2: "PhaseBins",
        3: "Waveforms",
        4: "FreqBands (Bursty)",
    }.get(int(v), f"Var{v}")

def pretty_variant_label(value):
    mapping = {
        "FreqBands (AWGN)": "Freq. (AWGN)",
        "PhaseBins": "Phase",
        "Waveforms": "Waveforms",
        "FreqBands (Bursty)": "Freq. (Bursty)",
    }
    return mapping.get(str(value), str(value))

def pretty_model_label(value):
    return str(value)

def pretty_snr_label(value):
    return f"{float(value):g} dB"

def apply_facet_titles(g, row_var=None, col_var=None):
    row_names = list(getattr(g, "row_names", []) or [])
    col_names = list(getattr(g, "col_names", []) or [])
    axes = np.atleast_2d(g.axes)

    if not row_names:
        row_names = [None] * axes.shape[0]
    if not col_names:
        col_names = [None] * axes.shape[1]

    for i, row_name in enumerate(row_names):
        for j, col_name in enumerate(col_names):
            ax = axes[i, j]
            parts = []

            if row_var == "variant_label" and row_name is not None:
                parts.append(f"variant = {pretty_variant_label(row_name)}")
            elif row_var == "model_size" and row_name is not None:
                parts.append(f"model = {pretty_model_label(row_name)}")
            elif row_var == "exp" and row_name is not None:
                parts.append(f"exp = {row_name}")
            elif row_var == "snr_db" and row_name is not None:
                parts.append(f"snr = {pretty_snr_label(row_name)}")

            if col_var == "variant_label" and col_name is not None:
                parts.append(f"variant = {pretty_variant_label(col_name)}")
            elif col_var == "model_size" and col_name is not None:
                parts.append(f"model = {pretty_model_label(col_name)}")
            elif col_var == "exp" and col_name is not None:
                parts.append(f"exp = {col_name}")
            elif col_var == "snr_db" and col_name is not None:
                parts.append(f"snr = {pretty_snr_label(col_name)}")

            ax.set_title(" | ".join(parts))

def _apply_log2_xticks(g_or_axes, df, xcol="baseP_log2"):
    """
    Ensure log2(baseP) plots have evenly spaced integer ticks like 0,1,2,3,...
    Works for seaborn FacetGrid (g.axes) or a single matplotlib Axes.
    """
    if xcol not in df.columns:
        return

    ticks = sorted(pd.Series(df[xcol]).dropna().unique().astype(int).tolist())
    if not ticks:
        return

    axes = getattr(g_or_axes, "axes", None)
    if axes is None:
        axes = np.array([g_or_axes])
    axes = np.array(axes).ravel()

    for ax in axes:
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])

def add_derived_cols(df):
    df = df.copy()
    # Exp A: baseP = P. Exp B: baseP = P/2.
    df["baseP"] = df.apply(lambda r: int(r["P"]) if r["exp"]=="A" else int(r["P"])//2, axis=1)

    # Convert types for plotting
    df["snr_db"] = df["snr_db"].astype(float)
    df["variant_label"] = df["variant"].apply(variant_name)

    # log2 x-axis for even spacing (1,2,4,8 -> 0,1,2,3)
    df["baseP_log2"] = np.log2(df["baseP"].clip(lower=1)).astype(int)

    if "dim" in df.columns:
        df["dim"] = pd.to_numeric(df["dim"], errors="coerce")

    # NEW (safe): ensure n_classes is numeric if present
    if "n_classes" in df.columns:
        df["n_classes"] = pd.to_numeric(df["n_classes"], errors="coerce")

    # Sort model sizes logically
    size_map = {"small": 0, "medium": 1, "large": 2}
    df["size_rank"] = df["model_size"].map(size_map)
    return df.sort_values(["variant", "size_rank", "snr_db", "baseP"])

# ---------------------------------------------------------
# INSIGHT 1: The Scaling Law (Model Size vs. Patch Size)
# ---------------------------------------------------------
def _safe_facet_lineplot(data, x, y, **kwargs):
    """
    Workaround for seaborn FacetGrid/map_dataframe legend-label collision.
    """
    kwargs.pop("label", None)  # avoid "multiple values for keyword argument 'label'"
    return sns.lineplot(
        data=data,
        x=x,
        y=y,
        errorbar=None,
        legend=False,
        **kwargs,
    )

def _exp_style_kwargs():
    return {
        "style": "exp",
        "style_order": ["A", "B"],
        "markers": True,
        "dashes": {"A": "", "B": (3, 2)},
    }

def plot_scaling_laws(df):
    g = sns.FacetGrid(
        df,
        row="variant_label",
        col="model_size",
        hue="snr_db",
        col_order=["small", "medium", "large"],
        sharey="row",
        height=4,
        aspect=1.2,
    )
    g.map_dataframe(
        _safe_facet_lineplot,
        x="baseP_log2",
        y="test_acc",
        **_exp_style_kwargs(),
    )

    g.set_axis_labels("log2(window size)", "Test Accuracy")
    _apply_log2_xticks(g, df, xcol="baseP_log2")
    apply_facet_titles(g, row_var="variant_label", col_var="model_size")
    add_hue_and_exp_legend(
        g.fig,
        [f"{snr:g} dB" for snr in sorted(df["snr_db"].dropna().unique().tolist())],
        "Color",
    )

    g.fig.subplots_adjust(top=0.9, bottom=0.14)
    g.fig.suptitle("Insight 1: Do Larger Models improve Small-Patch (P=1) performance?", fontsize=16)
    return [("insight_1_scaling_laws", g.fig)]

# ---------------------------------------------------------
# INSIGHT 2: The Optimal Patch Heatmap
# ---------------------------------------------------------
def plot_optimal_patch_map(df):
    """
    Heatmap showing which Patch Size was 'best' for every SNR/Size combo.
    """
    variants = sorted(df["variant"].unique())
    fig, axes = plt.subplots(1, len(variants), figsize=(6 * len(variants), 5))
    axes = np.atleast_1d(axes)

    for i, v in enumerate(variants):
        sub = df[df["variant"] == v]
        idx = sub.groupby(["model_size", "snr_db"])["test_acc"].idxmax()
        best = sub.loc[idx, ["model_size", "snr_db", "baseP"]]
        
        piv = best.pivot(index="snr_db", columns="model_size", values="baseP")
        model_order = [name for name in ["small", "medium", "large"] if name in piv.columns]
        piv = piv.reindex(columns=model_order).sort_index(ascending=False)
        
        sns.heatmap(piv, annot=True, cmap="YlGnBu", ax=axes[i], cbar_kws={'label': 'Best baseP'})
        axes[i].set_title(f"Best Patch Size: {variant_name(v)}")
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.85)
    fig.suptitle("Insight 2: Strategic Choice of Patch Size per Condition", fontsize=16)
    return [("insight_2_optimal_patch_map", fig)]

# ---------------------------------------------------------
# INSIGHT 3: Confidence & Calibration (Entropy)
# ---------------------------------------------------------
def plot_uncertainty(df):
    """
    Even if accuracy is the same, does patch size affect confidence?
    Exp A/B are plotted separately (style), no pooled A+B line.
    """
    if "test_entropy" not in df.columns:
        return []

    g = sns.FacetGrid(
        df,
        row="variant_label",
        col="model_size",
        hue="snr_db",
        col_order=[c for c in ["small", "medium", "large"] if c in df["model_size"].unique()],
        sharey="row",
        height=3.4,
        aspect=1.2,
    )
    g.map_dataframe(
        _safe_facet_lineplot,
        x="baseP_log2",
        y="test_entropy",
        **_exp_style_kwargs(),
    )

    g.set_axis_labels("log2(window size)", "Predictive Entropy")
    _apply_log2_xticks(g, df, xcol="baseP_log2")
    apply_facet_titles(g, row_var="variant_label", col_var="model_size")
    add_hue_and_exp_legend(
        g.fig,
        [f"{snr:g} dB" for snr in sorted(df["snr_db"].dropna().unique().tolist())],
        "Color",
    )

    g.fig.suptitle("Insight 3: Predictive Entropy", fontsize=16)
    g.fig.subplots_adjust(top=0.94, bottom=0.08)
    return [("insight_3_uncertainty", g.fig)]

# ---------------------------------------------------------
# INSIGHT 4: Exp A vs B (Sampling Resolution Benefit)
# ---------------------------------------------------------
def plot_resolution_delta(df):
    """
    Plotting B-A. Shows the benefit of doubling internal resolution.
    """
    A = df[df["exp"]=="A"].set_index(["variant", "model_size", "snr_db", "n_classes", "baseP"])["test_acc"]
    B = df[df["exp"]=="B"].set_index(["variant", "model_size", "snr_db", "n_classes", "baseP"])["test_acc"]

    delta = (B - A).reset_index().rename(columns={"test_acc": "delta_acc"})
    delta["variant_label"] = delta["variant"].apply(variant_name)
    delta["baseP_log2"] = np.log2(delta["baseP"].clip(lower=1)).astype(int)

    g = sns.FacetGrid(
        delta,
        row="variant_label",
        col="model_size",
        hue="snr_db",
        col_order=[c for c in ["small", "medium", "large"] if c in delta["model_size"].unique()],
        sharey="row",
        height=3.4,
        aspect=1.2,
    )
    g.map(plt.axhline, y=0, color='black', linestyle='--', alpha=0.5)
    g.map_dataframe(
        sns.lineplot,
        x="baseP_log2",
        y="delta_acc",
        marker="s",
        errorbar=None,   # CHANGED
    )

    g.set_axis_labels("log2(window size)", "Acc Δ (High fs - Base fs)")
    _apply_log2_xticks(g, delta, xcol="baseP_log2")
    apply_facet_titles(g, row_var="variant_label", col_var="model_size")

    g.fig.subplots_adjust(top=0.96)
    return [("insight_4_resolution_delta", g.fig)]

# ---------------------------------------------------------
# INSIGHT 5: Transformer Dimension Sweep (Information Bottleneck)
# ---------------------------------------------------------
def plot_dim_bottleneck(df):
    """
    Uses the dim sweep in final.csv (from curious.py) to show whether width is the bottleneck.
    Two pages:
      (a) P=1 only (hardest tokenization)
      (b) Best vs worst window size for each condition
    """
    if "dim" not in df.columns or df["dim"].isna().all():
        return []

    figures = []

    snr_low = float(df["snr_db"].min())
    sub = df[df["snr_db"] == snr_low].copy()

    # --- (a) P=1 ---
    sub_p1 = sub[sub["baseP"] == 1].copy()
    if len(sub_p1) > 0:
        p1 = (
            sub_p1.groupby(["variant_label", "model_size", "exp", "dim"], dropna=False)["test_acc"]
            .mean()
            .reset_index()
            .sort_values(["variant_label", "model_size", "exp", "dim"])
        )

        g = sns.FacetGrid(
            p1,
            row="variant_label",
            col="model_size",
            hue="exp",
            col_order=[c for c in ["small", "medium", "large"] if c in p1["model_size"].unique()],
            height=3.2,
            aspect=1.25,
            sharex=True,
            sharey="row",
        )
        g.map(sns.lineplot, "dim", "test_acc", marker="o")
        g.add_legend(title="Exp")
        move_facet_legend_bottom(g, ncol=2, y=0.03)
        g.set_axis_labels("Transformer dim", f"Test Acc @ baseP=1 (SNR={snr_low} dB)")
        apply_facet_titles(g, row_var="variant_label", col_var="model_size")

        g.fig.subplots_adjust(top=0.9, bottom=0.1)
        g.fig.suptitle("Insight 5a: Width Bottleneck under Finest Tokenization (baseP=1)", fontsize=14)
        figures.append(("insight_5a_dim_bottleneck_p1", g.fig))

    # --- (b) Best vs worst window size at highest and lowest SNR ---
    snr_extremes = sorted(df["snr_db"].dropna().unique().tolist())
    if snr_extremes:
        snr_extremes = [snr_extremes[-1], snr_extremes[0]]
    compare = df[df["snr_db"].isin(snr_extremes)].copy()

    window_rank = (
        compare.groupby(["snr_db", "variant_label", "model_size", "exp", "baseP"], dropna=False)["test_acc"]
        .mean()
        .reset_index()
    )
    if len(window_rank) > 0:
        best_idx = window_rank.groupby(["snr_db", "variant_label", "model_size", "exp"], dropna=False)["test_acc"].idxmax()
        worst_idx = window_rank.groupby(["snr_db", "variant_label", "model_size", "exp"], dropna=False)["test_acc"].idxmin()

        best_windows = window_rank.loc[best_idx].copy()
        best_windows["window_case"] = "Best window"

        worst_windows = window_rank.loc[worst_idx].copy()
        worst_windows["window_case"] = "Worst window"

        selected_windows = pd.concat([best_windows, worst_windows], ignore_index=True)
        selected = compare.merge(
            selected_windows[["snr_db", "variant_label", "model_size", "exp", "baseP", "window_case"]],
            on=["snr_db", "variant_label", "model_size", "exp", "baseP"],
            how="inner",
        )

        fixed_windows = (
            selected.groupby(
                ["snr_db", "variant_label", "model_size", "exp", "dim", "window_case"],
                dropna=False,
            )["test_acc"]
            .mean()
            .reset_index()
            .sort_values(["variant_label", "snr_db", "model_size", "window_case", "exp", "dim"])
        )
        fixed_windows["snr_model_label"] = fixed_windows.apply(
            lambda r: f"snr = {pretty_snr_label(r['snr_db'])} | model = {pretty_model_label(r['model_size'])}",
            axis=1,
        )

        col_order = []
        model_order = [c for c in ["small", "medium", "large"] if c in fixed_windows["model_size"].unique()]
        for snr in snr_extremes:
            for model_size in model_order:
                label = f"snr = {pretty_snr_label(snr)} | model = {pretty_model_label(model_size)}"
                if label in fixed_windows["snr_model_label"].values:
                    col_order.append(label)

        g = sns.FacetGrid(
            fixed_windows,
            row="variant_label",
            col="snr_model_label",
            hue="window_case",
            col_order=col_order,
            height=2.0,
            aspect=0.8,
            sharex=True,
            sharey="row",
        )
        g.map_dataframe(
            _safe_facet_lineplot,
            x="dim",
            y="test_acc",
            **_exp_style_kwargs(),
        )
        add_hue_and_exp_legend(g.fig, ["Best window", "Worst window"], "Color")
        g.set_axis_labels("dim", "Test Acc")
        for i, row_name in enumerate(g.row_names):
            for j, col_name in enumerate(g.col_names):
                ax = g.axes[i, j]
                if i == 0:
                    model_name = col_name.split(" | model = ")[-1]
                    ax.set_title(f"model = {model_name}")
                else:
                    ax.set_title("")
                if j == 0:
                    ax.text(
                        -0.18,
                        1.02,
                        f"variant = {pretty_variant_label(row_name)}",
                        transform=ax.transAxes,
                        ha="left",
                        va="bottom",
                    )

        if len(snr_extremes) >= 2 and len(model_order) > 0:
            g.fig.text(0.26, 0.985, f"Left: higher SNR ({pretty_snr_label(snr_extremes[0])})", ha="center", va="top")
            g.fig.text(0.74, 0.985, f"Right: lower SNR ({pretty_snr_label(snr_extremes[1])})", ha="center", va="top")

        g.fig.subplots_adjust(top=0.93, bottom=0.14, wspace=0.08, hspace=0.18)
        figures.append(("insight_5b_dim_bottleneck_best_vs_worst_window", g.fig))

    return figures

# ---------------------------------------------------------
# INSIGHT 6: n_classes Sweep (Task Difficulty Sensitivity)
# ---------------------------------------------------------
def plot_nclasses_sensitivity(df):
    """
    Uses n_classes explicitly (since curious.py sweeps it).
    Plots: best achievable accuracy (max over baseP) vs n_classes,
    separately for Exp A/B, with model size as hue.
    Two pages: highest SNR and lowest SNR.
    """
    if "n_classes" not in df.columns or df["n_classes"].isna().all():
        return []

    snr_vals = sorted(df["snr_db"].dropna().unique().tolist())
    if not snr_vals:
        return []

    figures = []

    for snr_pick in (snr_vals[-1], snr_vals[0]):  # (high SNR, low SNR)
        sub = df[df["snr_db"] == snr_pick].copy()
        if sub.empty:
            continue

        best = (
            sub.groupby(["variant_label", "exp", "model_size", "n_classes"], dropna=False)["test_acc"]
            .max()  # max over baseP within each condition
            .reset_index(name="best_test_acc")
            .sort_values(["variant_label", "exp", "model_size", "n_classes"])
        )

        # If only one n_classes value, this insight isn't informative.
        if best["n_classes"].nunique() < 2:
            continue

        g = sns.FacetGrid(
            best,
            row="variant_label",
            col="exp",
            hue="model_size",
            hue_order=[c for c in ["small", "medium", "large"] if c in best["model_size"].unique()],
            height=3.2,
            aspect=1.25,
            sharex=True,
            sharey="row",
        )
        g.map(sns.lineplot, "n_classes", "best_test_acc", marker="o")
        g.add_legend(title="Model Size")
        move_facet_legend_bottom(g, ncol=3, y=0.03)
        g.set_axis_labels("n_classes (K)", "Best-over-baseP Test Accuracy")
        apply_facet_titles(g, row_var="variant_label", col_var="exp")

        g.fig.subplots_adjust(top=0.9, bottom=0.1)
        g.fig.suptitle(f"Insight 6: Sensitivity to #Classes (K) @ SNR={snr_pick} dB", fontsize=14)
        figures.append((f"insight_6_nclasses_sensitivity_snr_{_slugify(snr_pick)}db", g.fig))

    return figures

# ---------------------------------------------------------
# INSIGHT 7: Variant-1 (FreqBands) Class-based performance vs Patch
# ---------------------------------------------------------
def plot_variant1_class_vs_patch(df):
    """
    Variant 1 diagnostic:
      - Computes mean accuracy for LOW-frequency classes (first quartile of class ids)
      - Computes mean accuracy for HIGH-frequency classes (last quartile)
      - Plots these vs log2(baseP) to see if coarse patching hurts one end more.

    Uses `test_per_class_acc` from final.csv (JSON list).
    """
    if "test_per_class_acc" not in df.columns:
        return []

    df1 = df[df["variant"].astype(int) == 1].copy()
    if df1.empty:
        return []

    # Parse per-class acc JSON safely
    def _parse_list(v):
        if isinstance(v, (list, tuple, np.ndarray)):
            return list(v)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return None
        try:
            x = json.loads(v)
            return list(x) if isinstance(x, (list, tuple)) else None
        except Exception:
            return None

    df1["per_class"] = df1["test_per_class_acc"].apply(_parse_list)
    df1 = df1[df1["per_class"].notna()].copy()
    if df1.empty:
        return []

    figures = []

    def _low_high_gap(per_class):
        pc = np.asarray(per_class, dtype=float)
        K = pc.shape[0]
        q = max(1, K // 4)
        low = float(np.mean(pc[:q]))
        high = float(np.mean(pc[-q:]))
        gap = low - high
        return low, high, gap, K

    stats = df1["per_class"].apply(_low_high_gap)
    df1["low_freq_acc"] = stats.apply(lambda t: t[0])
    df1["high_freq_acc"] = stats.apply(lambda t: t[1])
    df1["low_minus_high"] = stats.apply(lambda t: t[2])
    df1["K_from_list"] = stats.apply(lambda t: t[3])

    # -------- Page 7a: Low vs High vs Patch (facet by snr, model_size) --------
    long = df1.melt(
        id_vars=["model_size", "exp", "snr_db", "baseP_log2", "baseP"],
        value_vars=["low_freq_acc", "high_freq_acc", "low_minus_high"],
        var_name="band_metric",
        value_name="value",
    )
    name_map = {
        "low_freq_acc": "Low-freq (lowest quartile classes)",
        "high_freq_acc": "High-freq (highest quartile classes)",
        "low_minus_high": "Gap (low - high)",
    }
    long["band_metric"] = long["band_metric"].map(name_map)

    g = sns.FacetGrid(
        long,
        row="snr_db",
        col="model_size",
        hue="band_metric",
        row_order=sorted(long["snr_db"].dropna().unique().tolist(), reverse=True),
        col_order=[c for c in ["small", "medium", "large"] if c in long["model_size"].unique()],
        height=3.0,
        aspect=1.35,
        sharex=True,
        sharey=False,
    )
    g.map_dataframe(
        _safe_facet_lineplot,
        x="baseP_log2",
        y="value",
        **_exp_style_kwargs(),
    )
    g.set_axis_labels("log2(window size)", "Accuracy / Gap")
    _apply_log2_xticks(g, long, xcol="baseP_log2")
    apply_facet_titles(g, row_var="snr_db", col_var="model_size")
    add_hue_and_exp_legend(g.fig, list(name_map.values()), "Metric")

    g.fig.subplots_adjust(top=0.96, bottom=0.12)
    figures.append(("insight_7a_variant1_low_high_vs_patch", g.fig))

    # -------- Page 7b: Per-class heatmap vs Patch (one figure per exp) --------
    # Use the largest K present so class index maps best to frequency ordering.
    K_target = int(pd.Series(df1["K_from_list"]).dropna().max())
    heat = df1[df1["K_from_list"] == K_target].copy()
    if not heat.empty:
        snr_order = sorted(heat["snr_db"].dropna().unique().tolist(), reverse=True)
        model_order = [c for c in ["small", "medium", "large"] if c in heat["model_size"].unique()]
        exp_order = [c for c in ["A", "B"] if c in heat["exp"].unique()]

        for exp_pick in exp_order:
            exp_heat = heat[heat["exp"] == exp_pick].copy()
            if exp_heat.empty:
                continue

            fig, axes = plt.subplots(
                len(snr_order),
                len(model_order),
                figsize=(4.2 * max(1, len(model_order)), 2.3 * max(1, len(snr_order))),
                sharex=True,
                sharey=True,
                squeeze=False,
            )

            cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
            any_drawn = False

            for i, snr_pick in enumerate(snr_order):
                for j, size_pick in enumerate(model_order):
                    ax = axes[i, j]
                    sub = exp_heat[
                        (exp_heat["snr_db"] == snr_pick) &
                        (exp_heat["model_size"] == size_pick)
                    ].copy()

                    if sub.empty:
                        ax.set_axis_off()
                        continue

                    rows = []
                    for bp2, g2 in sub.groupby("baseP_log2"):
                        pcs = np.stack([np.asarray(v, dtype=float) for v in g2["per_class"].values], axis=0)
                        mu = pcs.mean(axis=0)
                        for ci in range(K_target):
                            rows.append(
                                {
                                    "baseP_log2": int(bp2),
                                    "class_id": int(ci),
                                    "acc": float(mu[ci]),
                                }
                            )

                    if not rows:
                        ax.set_axis_off()
                        continue

                    any_drawn = True
                    hdf = pd.DataFrame(rows)
                    piv = hdf.pivot(index="class_id", columns="baseP_log2", values="acc").sort_index(ascending=True)

                    sns.heatmap(
                        piv,
                        ax=ax,
                        cmap="viridis",
                        vmin=0.0,
                        vmax=1.0,
                        cbar=(i == 0 and j == len(model_order) - 1),
                        cbar_ax=cbar_ax if (i == 0 and j == len(model_order) - 1) else None,
                    )

                    ax.set_title(f"snr = {pretty_snr_label(snr_pick)} | model = {pretty_model_label(size_pick)}")
                    if i == len(snr_order) - 1:
                        ax.set_xlabel("log2(window size)")
                    else:
                        ax.set_xlabel("")
                    if j == 0:
                        ax.set_ylabel("class_id")
                    else:
                        ax.set_ylabel("")

            if any_drawn:
                cbar_ax.set_ylabel("Per-class acc")
                fig.subplots_adjust(left=0.08, right=0.9, top=0.95, bottom=0.08, wspace=0.08, hspace=0.22)
                figures.append((f"insight_7b_variant1_per_class_heatmap_exp_{exp_pick.lower()}", fig))
            else:
                plt.close(fig)

    return figures

# ---------------------------------------------------------
# INSIGHT 8: Noise type effect (Variant 1 vs Variant 4)
# ---------------------------------------------------------
def plot_noise_type_effect_freqbands(df):
    """
    Compares variant=1 (FreqBands + AWGN) vs variant=4 (FreqBands + bursty noise),
    matched on the same experimental settings, and plots:
      delta_acc = acc(bursty) - acc(awgn)
    vs log2(baseP), per n_classes.

    This is designed for your curious.py where:
      v1 = stationary Gaussian noise
      v4 = non-stationary burst noise
    """
    if "variant" not in df.columns:
        return []

    d = df[df["variant"].astype(int).isin([1, 4])].copy()
    if d.empty:
        return []

    # columns that define a "matched" setting across noise types
    key_cols = ["model_size", "exp", "snr_db", "n_classes", "baseP", "baseP_log2"]
    if "dim" in d.columns:
        # dim sweep exists in curious.py; include it so comparisons are apples-to-apples
        key_cols = ["dim"] + key_cols

    a = d[d["variant"].astype(int) == 1].copy()
    b = d[d["variant"].astype(int) == 4].copy()
    if a.empty or b.empty:
        return []

    a = a[key_cols + ["test_acc"]].rename(columns={"test_acc": "acc_awgn"})
    b = b[key_cols + ["test_acc"]].rename(columns={"test_acc": "acc_bursty"})

    m = a.merge(b, on=key_cols, how="inner")
    if m.empty:
        return []

    m["delta_acc"] = m["acc_bursty"] - m["acc_awgn"]

    # If multiple runs collapse to same key (e.g., multiple seeds), average them
    group_cols = [c for c in key_cols if c not in ("baseP",)]  # baseP is redundant with baseP_log2, keep log2
    m = (
        m.groupby(group_cols, dropna=False)[["delta_acc"]]
        .mean()
        .reset_index()
        .sort_values(["n_classes", "snr_db", "model_size", "exp", "baseP_log2"])
    )

    # Create one page per K for readability
    figures = []
    for K in sorted(pd.Series(m["n_classes"]).dropna().unique().tolist()):
        sub = m[m["n_classes"] == K].copy()
        if sub.empty:
            continue

        g = sns.FacetGrid(
            sub,
            row="model_size",
            col="exp",
            hue="snr_db",
            row_order=[c for c in ["small", "medium", "large"] if c in sub["model_size"].unique()],
            col_order=[c for c in ["A", "B"] if c in sub["exp"].unique()],
            height=3.0,
            aspect=1.35,
            sharex=True,
            sharey="row",
        )
        g.map(plt.axhline, y=0, color="black", linestyle="--", alpha=0.4)
        g.map(sns.lineplot, "baseP_log2", "delta_acc", marker="o")
        g.add_legend(title="SNR (dB)")
        move_facet_legend_bottom(g, ncol=3, y=0.03)
        g.set_axis_labels("log2(window size)", "Δ acc = bursty - awgn")
        _apply_log2_xticks(g, sub, xcol="baseP_log2")
        apply_facet_titles(g, row_var="model_size", col_var="exp")

        g.fig.subplots_adjust(top=0.96, bottom=0.1)
        figures.append((f"insight_8_noise_type_effect_k_{int(K)}", g.fig))

    return figures

# ---------------------------------------------------------
# PRINTING SUMMARY INSIGHTS
# ---------------------------------------------------------
def print_verbal_insights(df):
    print("\n" + "="*50)
    print("STRATEGIC INSIGHT REPORT")
    print("="*50)

    p1_accs = df[df["baseP"] == 1].groupby("model_size")["test_acc"].mean()
    p32_accs = df[df["baseP"] == 32].groupby("model_size")["test_acc"].mean()
    
    print("\n[INSIGHT 1: THE SMALL PATCH TAX]")
    for size in ["small", "medium", "large"]:
        if size in p1_accs:
            gap = p32_accs[size] - p1_accs[size]
            print(f"  * {size.upper()}: P=1 acc: {p1_accs[size]:.2f} vs P=32 acc: {p32_accs[size]:.2f} (Gap: {gap*100:.1f}%)")
    
    if "small" in p1_accs and "large" in p1_accs:
        benefit = p1_accs["large"] - p1_accs["small"]
        print(f"\n[INSIGHT 2: CAPACITY VS GRANULARITY]")
        print(f"  * Scaling Small->Large improves P=1 accuracy by {benefit*100:.1f}% absolute.")
        if benefit < 0.05:
            print("  * CONCLUSION: Patch size is a fundamental signal limit; bigger models don't easily fix P=1.")

    print("\n[INSIGHT 3: NOISE ROBUSTNESS]")
    snr_low = df["snr_db"].min()
    snr_best_p = df[df["snr_db"] == snr_low].groupby("baseP")["test_acc"].mean().idxmax()
    print(f"  * At lowest SNR ({snr_low}dB), the most robust patch size is P={snr_best_p}")

    # NEW: dimension verbal note (only if present)
    if "dim" in df.columns and df["dim"].notna().any():
        snr_low = float(df["snr_db"].min())
        sub = df[(df["snr_db"] == snr_low) & (df["baseP"] == 1)].copy()
        if len(sub) > 0:
            by_dim = sub.groupby("dim")["test_acc"].mean().sort_index()
            if len(by_dim) >= 2:
                dmin, dmax = by_dim.index.min(), by_dim.index.max()
                print("\n[INSIGHT 5: WIDTH BOTTLENECK (DIM SWEEP)]")
                print(f"  * At SNR={snr_low}dB and baseP=1: dim {int(dmin)} -> {int(dmax)} changes acc by {(by_dim.loc[dmax]-by_dim.loc[dmin])*100:.1f}% abs.")

    print("\n" + "="*50)

# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", "--run_dir", dest="run_dir", required=True, help="Path to the DDP run directory")
    args = parser.parse_args()

    csv_path = os.path.join(args.run_dir, "final.csv")
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found.")
        return

    df = pd.read_csv(csv_path)
    df = add_derived_cols(df)
    configure_plot_style()

    report_path = os.path.join(args.run_dir, "scientific_insights.pdf")
    page_count = 0

    with PdfPages(report_path) as pdf:
        print("Generating Insight 1: Scaling Laws...")
        page_count += export_figures(plot_scaling_laws(df), pdf)

        print("Generating Insight 2: Optimal Patch Maps...")
        page_count += export_figures(plot_optimal_patch_map(df), pdf)

        print("Generating Insight 3: Uncertainty Analysis...")
        page_count += export_figures(plot_uncertainty(df), pdf)

        print("Generating Insight 4: Resolution Analysis...")
        page_count += export_figures(plot_resolution_delta(df), pdf)

        print("Generating Insight 5: Dimension Sweep (Bottleneck)...")
        page_count += export_figures(plot_dim_bottleneck(df), pdf)

        print("Generating Insight 6: n_classes sweep sensitivity...")
        page_count += export_figures(plot_nclasses_sensitivity(df), pdf)

        print("Generating Insight 7: Variant-1 class-based freq vs patch...")
        page_count += export_figures(plot_variant1_class_vs_patch(df), pdf)

        print("Generating Insight 8: AWGN vs Bursty noise effect (v1 vs v4)...")
        page_count += export_figures(plot_noise_type_effect_freqbands(df), pdf)

    print_verbal_insights(df)
    print(f"\nSUCCESS: Saved {page_count} insight pages to {report_path}")

if __name__ == "__main__":
    main()
