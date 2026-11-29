"""
Dataset loading, domain configs, and sample shape inference.
"""

import torch
from torch.utils.data import DataLoader

DEFAULT_N_CLASS_BY_DATASET = {
    "ieee_small": 180,
    "ieee_big": 180,
    "dalia": 180,
    "ucihar": 6,
    "hhar": 6,
    "usc": 12,
    "bidmc": 180,
    "clemson": 49,
    "ptbxl": 5,
    "cinc2017": 4,
    "sleep": 5,
    "chapman": 4,
}


def set_domains(dataset: str):
    _map = {
        "ieee_small": list(range(0, 12)),
        "ieee_big": list(range(12, 22)),
        "dalia": list(range(0, 15)),
        "ucihar": list(range(0, 5)),
        "hhar": ["a", "b", "c", "d"],
        "usc": list(range(10, 14)),
        "bidmc": list(range(0, 10)),
        "clemson": list(range(0, 10)),
        "wildppg": list(range(0, 5)),
        "ptbxl": [0],
        "cinc2017": [0],
        "sleep": [0],
        "chapman": [0],
    }
    if dataset not in _map:
        raise ValueError(f"Unsupported dataset: {dataset}")
    return _map[dataset]


def prep_dataset(args):
    """
    Returns (train_obj, val_obj, test_obj) where each can be:
      - Dataset / DataLoader / [DataLoader] / None
    """
    if args.dataset == "ieee_small":
        from data_preprocess.data_preprocess_IEEE_small import prep_ieee_small
        return prep_ieee_small(args)
    if args.dataset == "ieee_big":
        from data_preprocess.data_preprocess_IEEE_big import prep_ieeebig
        return prep_ieeebig(args)
    if args.dataset == "dalia":
        from data_preprocess.data_preprocess_dalia import prep_dalia
        return prep_dalia(args)
    if args.dataset == "clemson":
        from data_preprocess.data_preprocess_clemson import prep_clemson
        return prep_clemson(args)
    if args.dataset == "bidmc":
        from data_preprocess.data_prep_bidmc import prep_bidmc
        return prep_bidmc(args)
    if args.dataset == "wildppg":
        from data_preprocess.data_preprocess_wildppg import prep_wild
        return prep_wild(args)
    if args.dataset == "sleep":
        from data_preprocess.data_preprocess_sleep import prep_sleepedf
        return prep_sleepedf(args)
    if args.dataset == "ucihar":
        from data_preprocess.data_preprocess_ucihar import prep_ucihar
        args.target_domain = str(args.target_domain)
        return prep_ucihar(args)
    if args.dataset == "hhar":
        args.target_domain = str(args.target_domain)
        source_domain = ["a", "b", "c", "d", "e", "f", "g", "h", "i"]
        len_sw = 100
        source_domain.remove(args.target_domain)
        from data_preprocess.data_preprocess_hhar import prep_hhar
        return prep_hhar(
            args, SLIDING_WINDOW_LEN=len_sw,
            SLIDING_WINDOW_STEP=int(len_sw * 0.5),
            device=args.device,
            train_user=source_domain,
            test_user=args.target_domain,
        )
    if args.dataset == "usc":
        from data_preprocess.data_preprocess_usc import prep_usc
        args.target_domain = str(args.target_domain)
        return prep_usc(args)
    if args.dataset == "ptbxl":
        from data_preprocess.data_preprocess_ptbxl import prep_ptbxl
        return prep_ptbxl(args)
    if args.dataset == "cinc2017":
        from data_preprocess.data_preprocess_cinc2017 import prep_cinc2017
        return prep_cinc2017(args)
    if args.dataset == "chapman":
        from data_preprocess.data_preprocess_chapman import prep_chapman
        return prep_chapman(args)
    raise ValueError(f"Unsupported dataset: {args.dataset}")


def _norm_dataset_name(s: str) -> str:
    return str(s).strip().lower()

def resolve_n_class(args) -> int:
    """
    Resolve output class count from dataset defaults unless explicitly overridden.
    """
    if getattr(args, "n_class", None) is not None:
        return int(args.n_class)

    ds = _norm_dataset_name(args.dataset)
    if ds == "wildppg":
        hr_min = int(getattr(args, "hr_min", getattr(args, "wild_hr_min", 30)))
        hr_max = int(getattr(args, "hr_max", getattr(args, "wild_hr_max", 209)))
        if hr_max < hr_min:
            raise ValueError(f"hr_max ({hr_max}) must be >= hr_min ({hr_min}).")
        return int(hr_max - hr_min + 1)

    if ds in DEFAULT_N_CLASS_BY_DATASET:
        return int(DEFAULT_N_CLASS_BY_DATASET[ds])

    raise ValueError(
        f"Please provide --n_class for unsupported dataset={args.dataset!r}."
    )


def metric_mode(dataset: str) -> str:
    ds = _norm_dataset_name(dataset)
    if ds in ("ucihar", "hhar", "usc"):
        return "cls"
    if ds in ("ieee_small", "ieee_big", "dalia", "bidmc", "wildppg", "clemson"):
        return "ord"
    if ds == "ptbxl":
        return "ml"
    if ds == "cinc2017":
        return "cls"
    if ds == "sleep":
        return "sleep_cls"
    if ds == "chapman":
        return "cls"
    return "ord"


def _infer_C_T_from_sample(sample0):
    if torch.is_tensor(sample0):
        s = sample0
    else:
        s = torch.as_tensor(sample0)

    if s.ndim == 1:
        return 1, int(s.shape[0])
    if s.ndim == 2:
        return int(s.shape[0]), int(s.shape[1])
    if s.ndim == 3:
        if int(s.shape[0]) == 1:
            return int(s.shape[1]), int(s.shape[2])
    raise ValueError(f"Unsupported sample shape for inferring C,T: {tuple(s.shape)}")
