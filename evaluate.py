"""Evaluate a trained checkpoint or summarize an existing run."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader
from torch.utils.data.distributed import DistributedSampler

from runner.data_utils import _infer_C_T_from_sample, metric_mode, prep_dataset
from runner.ddp_utils import ddp_cleanup, ddp_setup, set_seed
from runner.evaluation import eval_cls_ddp, eval_multilabel_ddp, summarize_csv
from runner.model_factory import build_model, totem_checkpoint_path
from runner.tokenizer_config import migrate_run_names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    summary = subparsers.add_parser("summary")
    summary.add_argument("run_dir", type=Path)

    checkpoint = subparsers.add_parser("checkpoint")
    checkpoint.add_argument("path", type=Path)
    checkpoint.add_argument("--split", choices=["val", "test"], default="test")
    checkpoint.add_argument("--totem-ckpt-dir")
    checkpoint.add_argument("--kairos-local-dir")
    options = parser.parse_args()

    if options.command == "summary":
        with (options.run_dir / "config.json").open() as file:
            config = json.load(file)
        rows = summarize_csv(options.run_dir, config["dataset"])
        if rows is None:
            parser.error(f"No result rows in {options.run_dir / 'results.csv'}")
        print(json.dumps(rows, indent=2))
        return

    saved = torch.load(options.path, map_location="cpu", weights_only=True)
    args = argparse.Namespace(**migrate_run_names(saved["args"]))
    args.target_domain = saved["target_domain"]
    if options.totem_ckpt_dir:
        args.totem_ckpt_dir = options.totem_ckpt_dir
    if options.kairos_local_dir:
        args.kairos_local_dir = options.kairos_local_dir
    if args.backbone.lower() == "totem":
        args.totem_seed = saved["seed"]
        codebook = totem_checkpoint_path(args)
        if not codebook.is_file():
            parser.error(f"TOTEM evaluation requires the training codebook at {codebook}")

    rank, local_rank, world_size, device = ddp_setup()
    try:
        args.cuda = device
        set_seed(saved["seed"])
        _, val_obj, test_obj = prep_dataset(args)
        obj = test_obj if options.split == "test" else val_obj
        if obj is None:
            raise ValueError(f"The checkpoint's configuration has no {options.split} split.")
        if isinstance(obj, DataLoader):
            dataset = obj.dataset
        elif isinstance(obj, (list, tuple)) and obj and isinstance(obj[0], DataLoader):
            dataset = ConcatDataset([loader.dataset for loader in obj])
        else:
            dataset = obj
        channels, length = _infer_C_T_from_sample(dataset[0][0])
        if length != saved["T"] or channels != saved.get("C", channels):
            raise ValueError("Dataset sample shape disagrees with the checkpoint.")
        model = build_model(args, channels, length, saved["patch_size"], device, local_rank)
        model.load_state_dict(saved["state_dict"], strict=True)
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=False)
        batch_size = args.test_batch_size if options.split == "test" else args.batch_size
        loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=args.num_workers)
        if metric_mode(args.dataset) == "ml":
            metrics = eval_multilabel_ddp(model, loader, device, args.amp, nn.BCEWithLogitsLoss())
        else:
            metrics = eval_cls_ddp(model, loader, device, args.amp, nn.CrossEntropyLoss())
        if rank == 0:
            print(json.dumps(metrics, indent=2))
    finally:
        ddp_cleanup()


if __name__ == "__main__":
    main()
