#!/usr/bin/env python3
"""Appendix I: controlled token bias--variance decomposition.

This script is a direct, non-neural instantiation of the Appendix I theorem.
It uses the repository's vectorized CPU-generator and ``t = arange(T) / fs``
conventions, but observes an *unwrapped phase* rather than the sinusoid used
by the classification experiments:

    phase(t) = phi0 + 2*pi*(f0*t + 0.5*kappa*t**2) + epsilon(t),
    epsilon(t) ~ N(0, sigma**2),  f(t) = f0 + kappa*t.

For every non-overlapping P-sample window, a centered closed-form linear least
squares fit gives a constant-frequency token estimate. The bias correction in
``theta_hat = f_hat**2 - v`` removes its known slope-noise contribution. The
only population bias remaining is the token approximation
``mean_i f(t_center_i)**2 - mean_t f(t)**2``. For linear f, it is O(Delta**2)
and its square is O(Delta**4); averaging independent token estimates over a
fixed-duration segment gives O(Delta**-2) variance (the p=3 case).

All randomness comes from explicitly seeded CPU torch.Generator instances.
``--batch-size`` bounds the clean-chirp batch; all R replicas in that batch
are generated and fitted vectorially, without Python loops over windows,
replicas, or samples. Reproducibility requires the same PyTorch version.
"""

import argparse
import csv
import math
import warnings
from pathlib import Path

import numpy as np
import torch


def parse_csv(value, cast):
    values = [item.strip() for item in value.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("expected at least one comma-separated value")
    return [cast(item) for item in values]


def clean_chirps(n, length, fs, seed, f0_min, f0_max, kappa_min, kappa_max):
    """Vectorized polynomial-phase parameters using repository CPU RNG practice."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    f0 = f0_min + (f0_max - f0_min) * torch.rand(n, generator=generator, dtype=torch.float64)
    kappa = kappa_min + (kappa_max - kappa_min) * torch.rand(n, generator=generator, dtype=torch.float64)
    phi0 = 2.0 * math.pi * torch.rand(n, generator=generator, dtype=torch.float64)
    t = torch.arange(length, dtype=torch.float64) / float(fs)
    clean_phase = phi0[:, None] + 2.0 * math.pi * (
        f0[:, None] * t[None, :] + 0.5 * kappa[:, None] * t.square()[None, :]
    )
    return clean_phase, f0, kappa, phi0, t


def token_geometry(length, fs, patch_size, noise_std):
    if patch_size < 2:
        raise ValueError("each least-squares token requires P >= 2")
    if length % patch_size:
        raise ValueError(f"P={patch_size} does not divide the segment length {length}; use non-overlapping full windows")
    local_t = torch.arange(patch_size, dtype=torch.float64) / float(fs)
    centered_t = local_t - local_t.mean()
    denominator = centered_t.square().sum()
    slope_noise_variance = noise_std**2 / denominator
    frequency_noise_variance = slope_noise_variance / (2.0 * math.pi) ** 2
    return centered_t, denominator, frequency_noise_variance


def evaluate_setting(args, patch_size, seed):
    """Fit every chirp/window/replica by vectorized closed-form least squares."""
    length = int(round(args.duration * args.fs))
    clean_phase, f0, kappa, phi0, t = clean_chirps(
        args.n_clean, length, args.fs, seed + 11,
        args.f0_min, args.f0_max, args.kappa_min, args.kappa_max,
    )
    centered_t, denominator, v_i = token_geometry(length, args.fs, patch_size, args.noise_std)
    n_windows = length // patch_size
    window_t = t.reshape(n_windows, patch_size)
    centers = window_t.mean(dim=1)
    clean_frequency = f0[:, None] + kappa[:, None] * t[None, :]
    theta_star = clean_frequency.square().reshape(args.n_clean, n_windows, patch_size).mean(dim=2).mean(dim=1)
    theta_tilde = (f0[:, None] + kappa[:, None] * centers[None, :]).square().mean(dim=1)
    approximation_bias2 = (theta_tilde - theta_star).square()
    noise_generator = torch.Generator(device="cpu").manual_seed(seed + 12)
    rows = []

    for start in range(0, args.n_clean, args.batch_size):
        stop = min(start + args.batch_size, args.n_clean)
        batch_clean = clean_phase[start:stop]
        batch_size = stop - start
        # (B, R, T) is generated once; every downstream LS operation is batched.
        noise = args.noise_std * torch.randn(
            (batch_size, args.replicas, length), generator=noise_generator, dtype=torch.float64
        )
        observed = (batch_clean[:, None, :] + noise).reshape(batch_size, args.replicas, n_windows, patch_size)
        slopes = (observed * centered_t[None, None, None, :]).sum(dim=-1) / denominator
        f_hat = slopes / (2.0 * math.pi)
        theta_hat = (f_hat.square() - v_i).mean(dim=-1)
        mean_theta_hat = theta_hat.mean(dim=1)
        target = theta_star[start:stop]
        bias2 = (mean_theta_hat - target).square()
        variance = (theta_hat - mean_theta_hat[:, None]).square().mean(dim=1)
        mse = (theta_hat - target[:, None]).square().mean(dim=1)
        total = bias2 + variance

        for index in range(batch_size):
            global_index = start + index
            rows.append({
                "seed": seed,
                "chirp_id": global_index,
                "token_size": patch_size,
                "delta_seconds": patch_size / float(args.fs),
                "n_windows": n_windows,
                "replicas": args.replicas,
                "f0_hz": float(f0[global_index]),
                "kappa_hz_per_s": float(kappa[global_index]),
                "phi0_rad": float(phi0[global_index]),
                "theta_star": float(target[index]),
                "theta_tilde": float(theta_tilde[global_index]),
                "approximation_bias2": float(approximation_bias2[global_index]),
                "mean_theta_hat": float(mean_theta_hat[index]),
                "bias2": float(bias2[index]),
                "variance": float(variance[index]),
                "mse": float(mse[index]),
                "bias2_plus_variance": float(total[index]),
                "decomposition_gap": float(total[index] - mse[index]),
                "bias2_minus_variance_over_r": float(bias2[index] - variance[index] / args.replicas),
                "frequency_noise_variance_per_token": float(v_i),
            })
    return rows


def average(rows, column):
    return float(np.mean([row[column] for row in rows]))


def summarize(detailed_rows, args):
    summary = []
    for patch_size in sorted(args.token_sizes):
        rows = [row for row in detailed_rows if row["token_size"] == patch_size]
        summary.append({
            "token_size": patch_size,
            "delta_seconds": patch_size / float(args.fs),
            "n_windows": int(round(args.duration * args.fs)) // patch_size,
            "n_seeds": len(args.seeds),
            "n_clean_per_seed": args.n_clean,
            "replicas": args.replicas,
            "noise_std_rad": args.noise_std,
            "approximation_bias2": average(rows, "approximation_bias2"),
            "bias2": average(rows, "bias2"),
            "bias2_minus_variance_over_r": average(rows, "bias2_minus_variance_over_r"),
            "variance": average(rows, "variance"),
            "mse": average(rows, "mse"),
            "bias2_plus_variance": average(rows, "bias2_plus_variance"),
            "decomposition_gap": average(rows, "decomposition_gap"),
            "frequency_noise_variance_per_token": average(rows, "frequency_noise_variance_per_token"),
        })
    return summary


def fit_log_log_slopes(summary_rows):
    slopes = []
    x = np.log([row["delta_seconds"] for row in summary_rows])
    for metric, expected in (("approximation_bias2", 4.0), ("variance", -2.0), ("mse", None)):
        y_values = [row[metric] for row in summary_rows]
        usable = [(x_i, y_i) for x_i, y_i in zip(x, y_values) if y_i > 0.0]
        slope = float("nan")
        if len(usable) >= 2:
            slope = float(np.polyfit([item[0] for item in usable], np.log([item[1] for item in usable]), 1)[0])
        slopes.append({"metric": metric, "expected_slope": expected, "n_token_sizes": len(usable), "log_log_slope": slope})
    return slopes


def write_csv(path, fields, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path, summary_rows, slopes):
    token_sizes = [row["token_size"] for row in summary_rows]
    selected = list(dict.fromkeys((token_sizes[0], token_sizes[len(token_sizes) // 2], token_sizes[-1])))
    by_p = {row["token_size"]: row for row in summary_rows}
    mse_min_p = min(summary_rows, key=lambda row: row["mse"])["token_size"]
    decomposition_min_p = min(summary_rows, key=lambda row: row["bias2_plus_variance"])["token_size"]
    lines = [
        "# Appendix I controlled bias--variance validation",
        "",
        "`theta_star` is the segment mean of the exact window frequency-squared statistic. `theta_tilde` is its center-frequency token surrogate. All errors are in Hz⁴.",
        "",
        f"- Empirical MSE minimizing P: **{mse_min_p}**",
        f"- Bias² + variance minimizing P: **{decomposition_min_p}**",
        "",
        "| P | approximation bias² | Monte Carlo bias² | variance | MSE | bias² + variance |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for patch_size in selected:
        row = by_p[patch_size]
        lines.append(
            f"| {patch_size} | {row['approximation_bias2']:.6g} | {row['bias2']:.6g} | "
            f"{row['variance']:.6g} | {row['mse']:.6g} | {row['bias2_plus_variance']:.6g} |"
        )
    lines.extend(["", "| fitted quantity | expected slope | fitted log-log slope |", "|---|---:|---:|"])
    for row in slopes:
        expected = "—" if row["expected_slope"] is None else f"{row['expected_slope']:.0f}"
        lines.append(f"| {row['metric']} | {expected} | {row['log_log_slope']:.4f} |")
    path.write_text("\n".join(lines) + "\n")


def verify(summary_rows, args):
    """Fail on algebraic decomposition errors; warn on finite-MC trend failures."""
    mse = np.array([row["mse"] for row in summary_rows])
    total = np.array([row["bias2_plus_variance"] for row in summary_rows])
    if not np.allclose(mse, total, rtol=1e-10, atol=1e-10):
        raise AssertionError("MSE != bias² + variance; check the replica aggregation")

    approximation = np.array([row["approximation_bias2"] for row in summary_rows])
    variance = np.array([row["variance"] for row in summary_rows])
    corrected_mc_bias = np.array([row["bias2_minus_variance_over_r"] for row in summary_rows])
    assert np.all(np.diff(approximation) > 0.0), "exact approximation bias² must increase with P"
    if not np.all(np.diff(variance) < 0.0):
        warnings.warn("segment variance was not strictly decreasing with P; increase replicas or clean chirps", RuntimeWarning)

    # E[bias2] includes variance/R because the replica mean is estimated. The
    # correction below is the unbiased finite-replica comparison to exact bias².
    scale = np.maximum(approximation, variance / args.replicas / math.sqrt(args.n_clean * len(args.seeds)))
    if np.any(np.abs(corrected_mc_bias - approximation) > 0.25 * scale):
        warnings.warn("finite-replica Monte Carlo bias² does not closely match approximation bias²", RuntimeWarning)

    minimizing_index = int(np.argmin(total))
    if minimizing_index in (0, len(total) - 1):
        warnings.warn("bias² + variance has no interior minimum; widen the token-size range", RuntimeWarning)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--token-sizes", default="8,16,32,64,128,256", help="comma-separated non-overlapping token sizes")
    parser.add_argument("--fs", type=int, default=128, help="sampling rate in Hz")
    parser.add_argument("--duration", type=float, default=8.0, help="segment duration in seconds")
    parser.add_argument("--noise-std", type=float, default=1.0, help="unwrapped-phase noise standard deviation in radians")
    parser.add_argument("--n-clean", type=int, default=256, help="fixed clean chirps per seed")
    parser.add_argument("--replicas", type=int, default=1024, help="independent phase-noise replicas per clean chirp")
    parser.add_argument("--seeds", default="0,1,2", help="comma-separated clean-chirp/noise seeds")
    parser.add_argument("--batch-size", type=int, default=8, help="clean chirps processed with all replicas at once")
    parser.add_argument("--output-dir", default="runs/appendix_i_controlled_bias_variance")
    parser.add_argument("--f0-min", type=float, default=3.0, help="uniform f0 lower bound (Hz)")
    parser.add_argument("--f0-max", type=float, default=7.0, help="uniform f0 upper bound (Hz)")
    parser.add_argument("--kappa-min", type=float, default=0.75, help="uniform chirp-rate lower bound (Hz/s)")
    parser.add_argument("--kappa-max", type=float, default=1.25, help="uniform chirp-rate upper bound (Hz/s)")
    parser.add_argument("--quick", action="store_true", help="small deterministic smoke configuration")
    args = parser.parse_args()
    args.token_sizes = sorted(parse_csv(args.token_sizes, int))
    args.seeds = parse_csv(args.seeds, int)
    length = int(round(args.duration * args.fs))
    if args.fs <= 0 or length < 2 or args.noise_std <= 0 or args.n_clean < 1 or args.replicas < 2 or args.batch_size < 1:
        parser.error("fs, noise std, clean chirps, replicas, and batch size must be positive; replicas must be at least two")
    if len(set(args.token_sizes)) != len(args.token_sizes) or min(args.token_sizes) < 2:
        parser.error("token sizes must be unique integers >= 2")
    if any(length % patch_size for patch_size in args.token_sizes):
        parser.error(f"all token sizes must divide duration*fs = {length}")
    if args.f0_max <= args.f0_min or args.kappa_max <= args.kappa_min:
        parser.error("randomization ranges must have max > min")
    if args.quick:
        args.token_sizes, args.seeds = [8, 32, 128], args.seeds[:1]
        args.n_clean, args.replicas, args.batch_size = 16, 64, 4
    return args


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    detailed_rows = []
    for patch_size in args.token_sizes:
        for seed in args.seeds:
            detailed_rows.extend(evaluate_setting(args, patch_size, seed))

    summary_rows = summarize(detailed_rows, args)
    slopes = fit_log_log_slopes(summary_rows)
    verify(summary_rows, args)
    detailed_fields = [
        "seed", "chirp_id", "token_size", "delta_seconds", "n_windows", "replicas", "f0_hz", "kappa_hz_per_s",
        "phi0_rad", "theta_star", "theta_tilde", "approximation_bias2", "mean_theta_hat", "bias2", "variance",
        "mse", "bias2_plus_variance", "decomposition_gap", "bias2_minus_variance_over_r", "frequency_noise_variance_per_token",
    ]
    summary_fields = [
        "token_size", "delta_seconds", "n_windows", "n_seeds", "n_clean_per_seed", "replicas", "noise_std_rad",
        "approximation_bias2", "bias2", "bias2_minus_variance_over_r", "variance", "mse", "bias2_plus_variance",
        "decomposition_gap", "frequency_noise_variance_per_token",
    ]
    write_csv(output_dir / "bias_variance_detailed.csv", detailed_fields, detailed_rows)
    write_csv(output_dir / "bias_variance_summary.csv", summary_fields, summary_rows)
    write_csv(output_dir / "bias_variance_slopes.csv", ["metric", "expected_slope", "n_token_sizes", "log_log_slope"], slopes)
    write_markdown(output_dir / "bias_variance_compact.md", summary_rows, slopes)


if __name__ == "__main__":
    main()
