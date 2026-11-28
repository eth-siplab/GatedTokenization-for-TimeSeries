"""
Evaluation functions (classification, multi-label, ordinal)
and CSV summarization.
"""

import os
import csv
import math
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from sklearn.metrics import f1_score, roc_auc_score, cohen_kappa_score

from .ddp_utils import allreduce_sum_, gather_1d_variable, pearsonr_cpu, move_batch_to_device
from .data_utils import metric_mode, _norm_dataset_name


# ─────────────────────────────────────────────────────
# Classification eval (also produces ordinal-style metrics)
# ─────────────────────────────────────────────────────
@torch.no_grad()
def eval_cls_ddp(model: nn.Module, loader: DataLoader,
                 device: torch.device, amp: bool, criterion):
    model.eval()
    preds_local, targs_local = [], []
    loss_sum = torch.zeros((), device=device)
    count_sum = torch.zeros((), device=device)

    for batch in loader:
        sample = batch[0]
        target = batch[1].to(device, non_blocking=True).long().view(-1)
        sample = move_batch_to_device(sample, device)

        with torch.amp.autocast("cuda", enabled=amp):
            out = model(sample)
            logits = out[0] if isinstance(out, (tuple, list)) else out
            loss = criterion(logits, target)

        preds_local.append(logits.detach().argmax(1))
        targs_local.append(target)
        loss_sum += loss.detach() * target.numel()
        count_sum += target.numel()

    allreduce_sum_(loss_sum)
    allreduce_sum_(count_sum)
    mean_loss = (loss_sum / count_sum.clamp_min(1)).item()

    preds_local = torch.cat(preds_local, 0) if preds_local else torch.zeros(
        0, device=device, dtype=torch.long)
    targs_local = torch.cat(targs_local, 0) if targs_local else torch.zeros(
        0, device=device, dtype=torch.long)

    preds_all = gather_1d_variable(preds_local).long()
    targs_all = gather_1d_variable(targs_local).long()

    acc = float((preds_all == targs_all).float().mean()) if targs_all.numel() else float("nan")

    if targs_all.numel():
        y_true, y_pred = targs_all.numpy(), preds_all.numpy()
        f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
        kappa = float(cohen_kappa_score(y_true, y_pred))
    else:
        f1_macro = f1_weighted = kappa = float("nan")

    err = (targs_all - preds_all).float()
    mae = float(err.abs().mean()) if err.numel() else float("nan")
    rmse = float(torch.sqrt((err * err).mean())) if err.numel() else float("nan")
    r = pearsonr_cpu(targs_all, preds_all)
    if math.isnan(r):
        r = 0.0

    return {
        "loss": mean_loss, "acc": acc, "kappa": kappa,
        "f1_macro": f1_macro, "f1_weighted": f1_weighted,
        "mae": mae, "rmse": rmse, "r": r,
        "n": int(targs_all.numel()),
    }


# ─────────────────────────────────────────────────────
# Multi-label eval (PTB-XL)
# ─────────────────────────────────────────────────────
@torch.no_grad()
def eval_multilabel_ddp(model: nn.Module, loader: DataLoader,
                        device: torch.device, amp: bool, criterion):
    model.eval()
    logits_local, targs_local = [], []
    loss_sum = torch.zeros((), device=device)
    count_sum = torch.zeros((), device=device)

    for batch in loader:
        sample = batch[0]
        target = batch[1].to(device, non_blocking=True).float()
        sample = move_batch_to_device(sample, device)

        with torch.amp.autocast("cuda", enabled=amp):
            out = model(sample)
            logits = out[0] if isinstance(out, (tuple, list)) else out
            loss = criterion(logits, target)

        logits_local.append(logits.detach())
        targs_local.append(target.detach())
        loss_sum += loss.detach() * target.shape[0]
        count_sum += target.shape[0]

    allreduce_sum_(loss_sum)
    allreduce_sum_(count_sum)
    mean_loss = (loss_sum / count_sum.clamp_min(1)).item()

    if logits_local:
        logits_local = torch.cat(logits_local, 0)
        targs_local = torch.cat(targs_local, 0)
    else:
        K = int(getattr(model.module if hasattr(model, "module") else model,
                        "n_classes", 5))
        logits_local = torch.zeros((0, K), device=device)
        targs_local = torch.zeros((0, K), device=device)

    K = int(targs_local.shape[1]) if targs_local.ndim == 2 else 5
    logits_all = gather_1d_variable(
        logits_local.reshape(-1)).float().numpy().reshape(-1, K)
    targs_all = gather_1d_variable(
        targs_local.reshape(-1)).float().numpy().reshape(-1, K)

    prob = 1.0 / (1.0 + np.exp(-logits_all))
    pred = (prob >= 0.5).astype(np.int32)
    true = (targs_all >= 0.5).astype(np.int32)

    aucs = []
    for k in range(K):
        yk = true[:, k]
        if yk.min() == yk.max():
            continue
        try:
            aucs.append(roc_auc_score(yk, prob[:, k]))
        except Exception:
            pass
    auroc_macro = float(np.mean(aucs)) if aucs else float("nan")
    f1_macro = float(f1_score(true, pred, average="macro", zero_division=0))
    acc_exact = float(np.mean(np.all(pred == true, axis=1))) if true.shape[0] else float("nan")
    acc_sample = float(np.mean(np.mean(pred == true, axis=1))) if true.shape[0] else float("nan")

    return {
        "loss": mean_loss, "auroc_macro": auroc_macro, "f1_macro": f1_macro,
        "acc": acc_exact, "acc_sample": acc_sample,
        "n": int(true.shape[0]), "n_labels": int(K),
    }


# ─────────────────────────────────────────────────────
# CSV summarization
# ─────────────────────────────────────────────────────
def summarize_csv(run_dir: str, dataset: str):
    path = os.path.join(run_dir, "results.csv")
    if not os.path.exists(path):
        return None

    rows = []
    with open(path, "r") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    if not rows:
        return None

    mode = metric_mode(dataset)

    for row in rows:
        row["seed"] = int(float(row["seed"]))
        row["target_domain"] = str(row["target_domain"])
        row["patch_size"] = int(float(row["patch_size"]))
        row["best_epoch"] = int(float(row["best_epoch"])) if row.get("best_epoch") else -1

        if mode == "cls":
            for k in ("test_acc", "test_f1", "test_wf1"):
                row[k] = float(row[k])
        elif mode == "sleep_cls":
            for k in ("test_kappa", "test_f1", "test_wf1"):
                row[k] = float(row[k])
        elif mode == "ml":
            for k in ("test_auroc", "test_f1", "test_acc"):
                row[k] = float(row[k])
        else:
            for k in ("test_mae", "test_rmse", "test_r"):
                row[k] = float(row[k])

    # per (patch, seed): mean over domains
    by_ps = {}
    for row in rows:
        key = (row["patch_size"], row["seed"])
        by_ps.setdefault(key, []).append(row)

    per_seed = {}
    for (P, seed), lst in by_ps.items():
        n_domains = len(set(x["target_domain"] for x in lst))
        entry = {"seed": seed, "n_domains": n_domains}

        if mode == "cls":
            for k in ("test_acc", "test_f1", "test_wf1"):
                entry[k] = float(np.mean([x[k] for x in lst]))
        elif mode == "sleep_cls":
            for k in ("test_kappa", "test_f1", "test_wf1"):
                entry[k] = float(np.mean([x[k] for x in lst]))
        elif mode == "ml":
            for k in ("test_auroc", "test_f1", "test_acc"):
                entry[k] = float(np.mean([x[k] for x in lst]))
        else:
            for k in ("test_mae", "test_rmse", "test_r"):
                entry[k] = float(np.mean([x[k] for x in lst]))

        per_seed.setdefault(P, []).append(entry)

    summary = []
    for P, seed_list in sorted(per_seed.items()):
        domains_per_seed = seed_list[0]["n_domains"] if seed_list else 0
        s = {
            "dataset": _norm_dataset_name(dataset),
            "metric_mode": mode,
            "patch_size": P,
            "seeds": [x["seed"] for x in seed_list],
            "domains_per_seed": domains_per_seed,
        }

        if mode == "cls":
            _keys = ["test_acc", "test_f1", "test_wf1"]
        elif mode == "sleep_cls":
            _keys = ["test_kappa", "test_f1", "test_wf1"]
        elif mode == "ml":
            _keys = ["test_auroc", "test_f1", "test_acc"]
        else:
            _keys = ["test_mae", "test_rmse", "test_r"]

        for k in _keys:
            vals = np.array([x[k] for x in seed_list], dtype=float)
            s[f"{k}_mean"] = float(vals.mean())
            s[f"{k}_std"] = float(vals.std(ddof=0))

        summary.append(s)

    return summary
