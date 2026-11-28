import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib import font_manager, rcParams

from .train import make_variant_data


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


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
    rcParams["font.size"] = 10
    rcParams["axes.titlesize"] = 10
    rcParams["axes.labelsize"] = 10
    rcParams["xtick.labelsize"] = 9
    rcParams["ytick.labelsize"] = 9
    rcParams["legend.fontsize"] = 9
    rcParams["legend.title_fontsize"] = 9
    rcParams["figure.titlesize"] = 11


def exp_settings(exp, base_fs, t_seconds, patch_size):
    if exp == "A":
        fs = base_fs
        t = int(round(t_seconds * fs))
        p = patch_size
    elif exp == "B":
        fs = 2 * base_fs
        t = int(round(t_seconds * fs))
        p = 2 * patch_size
    else:
        raise ValueError("exp must be 'A' or 'B'")
    return fs, t, p


def variant_display_name(variant):
    return {
        1: "Freq. (AWGN)",
        2: "Phase",
        3: "Waveforms",
        4: "Freq. (Bursty)",
    }[variant]


def waveform_class_name(class_id):
    names = {
        0: "sine",
        1: "square",
        2: "saw",
        3: "triangle",
        4: "pulse",
    }
    return names.get(int(class_id), f"class {int(class_id)}")


def choose_classes(variant, n_classes):
    if variant == 3:
        return list(range(min(n_classes, 5)))

    if n_classes <= 4:
        return list(range(n_classes))

    candidates = np.linspace(0, n_classes - 1, 4)
    return sorted({int(round(v)) for v in candidates})


def collect_examples(variant, exp, n_classes, base_fs, t_seconds, patch_size, snr_db, seed):
    fs, t, p = exp_settings(exp, base_fs, t_seconds, patch_size)
    x, y = make_variant_data(
        variant=variant,
        N=max(256, n_classes * 12),
        T=t,
        fs=fs,
        n_classes=n_classes,
        seed=seed,
        snr_db=snr_db,
        fixed_f=10.0,
        waveform_f=8.0,
        f_min=2.0,
        f_max=34.0,
    )

    x = x.squeeze(1).cpu().numpy()
    y = y.cpu().numpy()

    chosen = choose_classes(variant, n_classes)
    examples = []
    time_axis = np.arange(t) / float(fs)
    for cls in chosen:
        matches = np.where(y == cls)[0]
        if len(matches) == 0:
            continue
        idx = int(matches[0])
        label = waveform_class_name(cls) if variant == 3 else f"class {cls}"
        examples.append(
            {
                "class_id": cls,
                "label": label,
                "signal": x[idx],
                "time_axis": time_axis,
            }
        )

    return {
        "variant": variant,
        "exp": exp,
        "fs": fs,
        "patch_size": p,
        "examples": examples,
    }


def draw_examples(ax, payload, show_ylabel=True, show_yticklabels=True, show_xlabel=True):
    examples = payload["examples"]
    if not examples:
        ax.set_axis_off()
        return

    max_amp = max(float(np.max(np.abs(item["signal"]))) for item in examples)
    max_amp = max(max_amp, 1e-6)
    offset_step = 2.5 * max_amp

    colors = sns.color_palette("rocket", n_colors=len(examples))
    yticks = []
    ylabels = []
    for idx, (item, color) in enumerate(zip(examples, colors)):
        offset = (len(examples) - 1 - idx) * offset_step
        ax.plot(item["time_axis"], item["signal"] + offset, color=color, lw=1.8)
        yticks.append(offset)
        ylabels.append(item["label"])

    window_duration = payload["patch_size"] / float(payload["fs"])
    time_max = float(examples[0]["time_axis"][-1]) if len(examples[0]["time_axis"]) > 0 else 0.0
    window_duration = min(window_duration, time_max)
    ax.axvspan(0.0, window_duration, color="#7aa6c2", alpha=0.18, zorder=0)
    ax.axvline(window_duration, color="#4e7a96", linestyle="--", lw=1.0, alpha=0.9)

    ax.set_yticks(yticks)
    if show_yticklabels:
        ax.set_yticklabels(ylabels)
    else:
        ax.set_yticklabels([])
    ax.set_xlabel("time (s)" if show_xlabel else "")
    ax.set_ylabel("class" if show_ylabel else "")
    ax.set_xlim(examples[0]["time_axis"][0], examples[0]["time_axis"][-1])
    ax.margins(x=0)
    ax.tick_params(axis="x", pad=1)
    ax.tick_params(axis="y", pad=1)


def build_task_examples_figure(base_fs, t_seconds, patch_size, seed):
    variants = [
        (1, 32),
        (2, 32),
        (3, 5),
        (4, 32),
    ]
    cases = [
        {"snr_db": 10.0, "exp": "A", "title": "Higher SNR | Exp A"},
        {"snr_db": 10.0, "exp": "B", "title": "Higher SNR | Exp B"},
        {"snr_db": -10.0, "exp": "A", "title": "Lower SNR | Exp A"},
        {"snr_db": -10.0, "exp": "B", "title": "Lower SNR | Exp B"},
    ]

    fig, axes = plt.subplots(
        len(variants),
        len(cases),
        figsize=(12.8, 8.6),
        sharex=False,
        sharey=False,
        squeeze=False,
    )

    for row_idx, (variant, n_classes) in enumerate(variants):
        for col_idx, case in enumerate(cases):
            ax = axes[row_idx, col_idx]
            payload = collect_examples(
                variant=variant,
                exp=case["exp"],
                n_classes=n_classes,
                base_fs=base_fs,
                t_seconds=t_seconds,
                patch_size=patch_size,
                snr_db=(case["snr_db"] - 10.0) if variant == 4 else case["snr_db"],
                seed=seed + row_idx * 100 + col_idx * 10,
            )
            draw_examples(
                ax,
                payload,
                show_ylabel=(col_idx == 0),
                show_yticklabels=(col_idx == 0),
                show_xlabel=(row_idx == len(variants) - 1),
            )
            if col_idx == 0:
                ax.text(
                    -0.14,
                    1.01,
                    f"task = {variant_display_name(variant)}",
                    transform=ax.transAxes,
                    ha="left",
                    va="bottom",
                )
            if row_idx == 0:
                ax.set_title(case["title"])

    fig.subplots_adjust(left=0.08, right=0.992, top=0.945, bottom=0.08, wspace=0.12, hspace=0.26)
    return fig


def export_figure(fig, output_dir, stem):
    ensure_dir(output_dir)
    pdf_path = os.path.join(output_dir, f"{stem}.pdf")
    svg_path = os.path.join(output_dir, f"{stem}.svg")
    fig.savefig(pdf_path)
    fig.savefig(svg_path)
    plt.close(fig)
    return pdf_path, svg_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="task_example_exports")
    parser.add_argument("--base_fs", type=int, default=128)
    parser.add_argument("--t_seconds", type=float, default=1.0)
    parser.add_argument("--patch_size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    configure_plot_style()
    fig = build_task_examples_figure(
        base_fs=args.base_fs,
        t_seconds=args.t_seconds,
        patch_size=args.patch_size,
        seed=args.seed,
    )
    pdf_path, svg_path = export_figure(fig, args.output_dir, "task_examples_snr_exp_grid")
    print(f"Saved: {pdf_path}")
    print(f"Saved: {svg_path}")


if __name__ == "__main__":
    main()
