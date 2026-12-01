"""Resolve method and tokenizer names in saved supervised runs."""

TOKENIZER_NAMING_VERSION = 2


def canonical_method_name(name):
    return "multitaper" if name == "gated" else name


def canonical_tokenizer_name(name):
    return "multitaper" if name == "multikernel" else name


def migrate_run_names(saved_args):
    args = saved_args.copy()
    version = args.pop("tokenizer_naming_version", 1)

    if "tokenizer" in args:
        if version == 1 and args["tokenizer"] == "multitaper":
            # Unversioned releases used this key for the time-mixing prototype.
            args["tokenizer"] = "legacy_time_mixing"
        else:
            args["tokenizer"] = canonical_tokenizer_name(args["tokenizer"])
    if "method" in args:
        args["method"] = canonical_method_name(args["method"])
    return args
