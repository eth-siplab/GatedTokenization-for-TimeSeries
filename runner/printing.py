"""
Pretty-print final summary tables.
"""

from .data_utils import metric_mode


def print_summary(summary: list, dataset: str):
    if not summary:
        return

    mode = summary[0].get("metric_mode", metric_mode(dataset))

    print("\n" + "=" * 80)
    print("FINAL SUMMARY (avg over domains per seed, then mean±std over seeds)")
    print("=" * 80)

    for s in summary:
        if mode == "cls":
            print(
                f"P={s['patch_size']:>3} | "
                f"ACC {s['test_acc_mean']:.4f}±{s['test_acc_std']:.4f} | "
                f"F1 {s['test_f1_mean']:.4f}±{s['test_f1_std']:.4f} | "
                f"W-F1 {s['test_wf1_mean']:.4f}±{s['test_wf1_std']:.4f} | "
                f"seeds={s['seeds']} domains/seed={s['domains_per_seed']}"
            )
        elif mode == "sleep_cls":
            print(
                f"P={s['patch_size']:>3} | "
                f"Kappa {s['test_kappa_mean']:.4f}±{s['test_kappa_std']:.4f} | "
                f"F1 {s['test_f1_mean']:.4f}±{s['test_f1_std']:.4f} | "
                f"W-F1 {s['test_wf1_mean']:.4f}±{s['test_wf1_std']:.4f} | "
                f"seeds={s['seeds']} domains/seed={s['domains_per_seed']}"
            )
        elif mode == "ml":
            print(
                f"P={s['patch_size']:>3} | "
                f"AUROC {s['test_auroc_mean']:.4f}±{s['test_auroc_std']:.4f} | "
                f"F1 {s['test_f1_mean']:.4f}±{s['test_f1_std']:.4f} | "
                f"ACC {s['test_acc_mean']:.4f}±{s['test_acc_std']:.4f} | "
                f"seeds={s['seeds']} domains/seed={s['domains_per_seed']}"
            )
        else:
            print(
                f"P={s['patch_size']:>3} | "
                f"MAE {s['test_mae_mean']:.4f}±{s['test_mae_std']:.4f} | "
                f"RMSE {s['test_rmse_mean']:.4f}±{s['test_rmse_std']:.4f} | "
                f"r {s['test_r_mean']:.4f}±{s['test_r_std']:.4f} | "
                f"seeds={s['seeds']} domains/seed={s['domains_per_seed']}"
            )