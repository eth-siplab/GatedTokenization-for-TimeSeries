#!/usr/bin/env python3
"""Appendix A.4: covariance from overlapping chirp-frequency windows.

This companion to ``appendix_i_bias_variance.py`` reuses its unwrapped
polynomial-phase chirps, CPU generators, sampling convention, and centered
closed-form least-squares frequency estimator.  For a fixed P, it compares
full-signal (shared-sample) phase noise with independently regenerated noise
in each extracted window.

Residual correlations are signed.  In particular, the centered linear-slope
kernel has positive and negative lobes, so a particular overlap fraction can
produce negative lag-one covariance.  The experiment therefore validates the
covariance formula by its corrected variance prediction rather than assuming a
sign for every lag.  The independent-window control should have correlations
near zero.
"""

import argparse
import csv
import math
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .appendix_i_bias_variance import clean_chirps, parse_csv, token_geometry


CONDITIONS = ("shared_sample", "independent_window")


def window_starts(length, patch_size, stride):
    return torch.arange(0, length - patch_size + 1, stride, dtype=torch.long)


def frequency_statistics(clean_phase, centered_t, denominator, noise_std, frequency_noise_variance,
                         patch_size, stride, replicas, generator, condition):
    """Return theta_hat with shape (clean chirps, replicas, windows)."""
    batch_size, length = clean_phase.shape
    starts = window_starts(length, patch_size, stride)
    clean_windows = clean_phase[:, starts[:, None] + torch.arange(patch_size)[None, :]]
    n_windows = clean_windows.shape[1]
    if condition == "shared_sample":
        full_noise = noise_std * torch.randn(
            (batch_size, replicas, length), generator=generator, dtype=torch.float64
        )
        noisy_windows = (clean_phase[:, None, :] + full_noise).unfold(-1, patch_size, stride)
    elif condition == "independent_window":
        window_noise = noise_std * torch.randn(
            (batch_size, replicas, n_windows, patch_size), generator=generator, dtype=torch.float64
        )
        noisy_windows = clean_windows[:, None, :, :] + window_noise
    else:
        raise ValueError(f"unknown condition: {condition}")
    slopes = (noisy_windows * centered_t[None, None, None, :]).sum(dim=-1) / denominator
    f_hat = slopes / (2.0 * math.pi)
    return f_hat.square() - frequency_noise_variance


def lag_correlations(covariance):
    """Mean pairwise residual correlation for every lag, per clean chirp."""
    diagonal = covariance.diagonal(dim1=1, dim2=2)
    n_windows = diagonal.shape[1]
    result = {}
    for lag in range(1, n_windows):
        numerator = covariance[:, torch.arange(n_windows - lag), torch.arange(lag, n_windows)]
        scale = (diagonal[:, :-lag] * diagonal[:, lag:]).clamp_min(1e-30).sqrt()
        result[lag] = (numerator / scale).mean(dim=1)
    return result


def evaluate_condition(args, stride, seed, condition):
    length = int(round(args.duration * args.fs))
    clean_phase, f0, kappa, phi0, _ = clean_chirps(
        args.n_clean, length, args.fs, seed + 11,
        args.f0_min, args.f0_max, args.kappa_min, args.kappa_max,
    )
    centered_t, denominator, frequency_noise_variance = token_geometry(
        length, args.fs, args.patch_size, args.noise_std
    )
    starts = window_starts(length, args.patch_size, stride)
    n_windows = len(starts)
    noise_generator = torch.Generator(device="cpu").manual_seed(
        seed + (101 if condition == "shared_sample" else 201)
    )
    detail_rows = []
    lag_values = defaultdict(list)

    for start in range(0, args.n_clean, args.batch_size):
        stop = min(start + args.batch_size, args.n_clean)
        theta_hat = frequency_statistics(
            clean_phase[start:stop], centered_t, denominator, args.noise_std,
            frequency_noise_variance, args.patch_size, stride, args.replicas,
            noise_generator, condition,
        )
        residual = theta_hat - theta_hat.mean(dim=1, keepdim=True)
        covariance = torch.einsum("brw,brv->bwv", residual, residual) / float(args.replicas)
        measured_variance = residual.mean(dim=2).square().mean(dim=1)
        diagonal_prediction = covariance.diagonal(dim1=1, dim2=2).sum(dim=1) / float(n_windows**2)
        corrected_prediction = covariance.sum(dim=(1, 2)) / float(n_windows**2)
        lags = lag_correlations(covariance)
        lag1 = lags[1] if 1 in lags else torch.full((stop - start,), float("nan"), dtype=torch.float64)

        for local_index in range(stop - start):
            chirp_id = start + local_index
            measured = float(measured_variance[local_index])
            diagonal = float(diagonal_prediction[local_index])
            corrected = float(corrected_prediction[local_index])
            detail_rows.append({
                "seed": seed,
                "chirp_id": chirp_id,
                "condition": condition,
                "token_size": args.patch_size,
                "stride": stride,
                "stride_over_p": stride / float(args.patch_size),
                "n_windows": n_windows,
                "replicas": args.replicas,
                "f0_hz": float(f0[chirp_id]),
                "kappa_hz_per_s": float(kappa[chirp_id]),
                "phi0_rad": float(phi0[chirp_id]),
                "lag1_correlation": float(lag1[local_index]),
                "covariance_inflation_factor": measured / diagonal if diagonal > 0.0 else float("nan"),
                "measured_variance": measured,
                "diagonal_prediction": diagonal,
                "corrected_prediction": corrected,
                "uncorrelated_error_pct": 100.0 * abs(diagonal - measured) / measured if measured > 0.0 else float("nan"),
                "corrected_error_pct": 100.0 * abs(corrected - measured) / measured if measured > 0.0 else float("nan"),
                "frequency_noise_variance_per_window": float(frequency_noise_variance),
            })
            for lag, values in lags.items():
                lag_values[lag].append(float(values[local_index]))
    return detail_rows, lag_values


def mean(rows, name):
    return float(np.mean([row[name] for row in rows]))


def summarize(detailed_rows, args):
    summary_rows = []
    for condition in CONDITIONS:
        for stride in args.strides:
            rows = [row for row in detailed_rows if row["condition"] == condition and row["stride"] == stride]
            summary_rows.append({
                "condition": condition,
                "token_size": args.patch_size,
                "stride": stride,
                "stride_over_p": stride / float(args.patch_size),
                "n_windows": rows[0]["n_windows"],
                "n_seeds": len(args.seeds),
                "n_clean_per_seed": args.n_clean,
                "replicas": args.replicas,
                "noise_std_rad": args.noise_std,
                "lag1_correlation": mean(rows, "lag1_correlation"),
                "covariance_inflation_factor": mean(rows, "covariance_inflation_factor"),
                "measured_variance": mean(rows, "measured_variance"),
                "diagonal_prediction": mean(rows, "diagonal_prediction"),
                "corrected_prediction": mean(rows, "corrected_prediction"),
                "uncorrelated_error_pct": mean(rows, "uncorrelated_error_pct"),
                "corrected_error_pct": mean(rows, "corrected_error_pct"),
            })
    return summary_rows


def summarize_lags(lag_values, args):
    rows = []
    for (condition, stride), by_lag in sorted(lag_values.items()):
        for lag, values in sorted(by_lag.items()):
            rows.append({
                "condition": condition,
                "token_size": args.patch_size,
                "stride": stride,
                "stride_over_p": stride / float(args.patch_size),
                "lag": lag,
                "lag_seconds": lag * stride / float(args.fs),
                "mean_correlation": float(np.mean(values)),
                "std_correlation": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "n_chirp_seed_pairs": len(values),
            })
    return rows


def write_csv(path, fields, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path, summary_rows):
    lines = [
        "# Appendix A.4 overlapping-window covariance validation",
        "",
        "Correlations are signed residual correlations. `C_rho` is measured segment variance divided by the diagonal-only prediction.",
        "",
        "| noise condition | stride/P | lag-1 correlation | C_rho | measured variance | uncorrelated prediction | corrected prediction | uncorrelated error (%) | corrected error (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['condition']} | {row['stride_over_p']:.3g} | {row['lag1_correlation']:.5g} | "
            f"{row['covariance_inflation_factor']:.5g} | {row['measured_variance']:.6g} | "
            f"{row['diagonal_prediction']:.6g} | {row['corrected_prediction']:.6g} | "
            f"{row['uncorrelated_error_pct']:.4g} | {row['corrected_error_pct']:.4g} |"
        )
    path.write_text("\n".join(lines) + "\n")


def verify(summary_rows):
    for row in summary_rows:
        if row["corrected_error_pct"] > 2.0:
            warnings.warn(
                f"{row['condition']} stride={row['stride']}: corrected prediction differs from measured variance by more than 2%",
                RuntimeWarning,
            )
        if row["condition"] == "independent_window" and abs(row["lag1_correlation"]) > 0.05:
            warnings.warn(
                f"independent-window control has substantial lag-1 correlation ({row['lag1_correlation']:.3f})",
                RuntimeWarning,
            )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--P", dest="patch_size", type=int, default=128, help="token length in samples")
    parser.add_argument("--strides", default="128,64,32,16", help="comma-separated window strides in samples")
    parser.add_argument("--fs", type=int, default=128)
    parser.add_argument("--duration", type=float, default=8.0)
    parser.add_argument("--noise-std", type=float, default=1.0)
    parser.add_argument("--n-clean", type=int, default=256)
    parser.add_argument("--replicas", type=int, default=1024)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output-dir", default="runs/appendix_i_window_correlation")
    parser.add_argument("--f0-min", type=float, default=3.0)
    parser.add_argument("--f0-max", type=float, default=7.0)
    parser.add_argument("--kappa-min", type=float, default=0.75)
    parser.add_argument("--kappa-max", type=float, default=1.25)
    parser.add_argument("--quick", action="store_true", help="small deterministic smoke configuration")
    args = parser.parse_args()
    args.strides = sorted(parse_csv(args.strides, int), reverse=True)
    args.seeds = parse_csv(args.seeds, int)
    length = int(round(args.duration * args.fs))
    if args.patch_size < 2 or args.patch_size > length or args.fs <= 0 or args.noise_std <= 0:
        parser.error("P, fs, duration, and noise standard deviation must define a positive valid signal")
    if args.n_clean < 1 or args.replicas < 2 or args.batch_size < 1:
        parser.error("clean signals and batch size must be positive; replicas must be at least two")
    if len(set(args.strides)) != len(args.strides) or min(args.strides) < 1 or max(args.strides) > args.patch_size:
        parser.error("strides must be unique positive integers no larger than P")
    if args.f0_max <= args.f0_min or args.kappa_max <= args.kappa_min:
        parser.error("chirp randomization ranges must have max > min")
    if args.quick:
        args.strides, args.seeds = [args.patch_size, args.patch_size // 2], args.seeds[:1]
        args.n_clean, args.replicas, args.batch_size = 16, 64, 4
    return args


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    detailed_rows = []
    lag_values = defaultdict(lambda: defaultdict(list))
    for condition in CONDITIONS:
        for stride in args.strides:
            for seed in args.seeds:
                rows, lags = evaluate_condition(args, stride, seed, condition)
                detailed_rows.extend(rows)
                for lag, values in lags.items():
                    lag_values[(condition, stride)][lag].extend(values)

    summary_rows = summarize(detailed_rows, args)
    lag_rows = summarize_lags(lag_values, args)
    verify(summary_rows)
    detailed_fields = [
        "seed", "chirp_id", "condition", "token_size", "stride", "stride_over_p", "n_windows", "replicas",
        "f0_hz", "kappa_hz_per_s", "phi0_rad", "lag1_correlation", "covariance_inflation_factor",
        "measured_variance", "diagonal_prediction", "corrected_prediction", "uncorrelated_error_pct",
        "corrected_error_pct", "frequency_noise_variance_per_window",
    ]
    summary_fields = [
        "condition", "token_size", "stride", "stride_over_p", "n_windows", "n_seeds", "n_clean_per_seed",
        "replicas", "noise_std_rad", "lag1_correlation", "covariance_inflation_factor", "measured_variance",
        "diagonal_prediction", "corrected_prediction", "uncorrelated_error_pct", "corrected_error_pct",
    ]
    lag_fields = ["condition", "token_size", "stride", "stride_over_p", "lag", "lag_seconds", "mean_correlation", "std_correlation", "n_chirp_seed_pairs"]
    write_csv(output_dir / "window_correlation_detailed.csv", detailed_fields, detailed_rows)
    write_csv(output_dir / "window_correlation_summary.csv", summary_fields, summary_rows)
    write_csv(output_dir / "window_lag_correlations.csv", lag_fields, lag_rows)
    write_markdown(output_dir / "window_correlation_compact.md", summary_rows)


if __name__ == "__main__":
    main()
