"""Plan, train, export or check the inputs to regenerate_results_paper.py."""

import argparse
import csv
import hashlib
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np

from data import (EmbeddingBundle, SavedLinearHead, SplitArrays, SPLITS, sha256_file,
                  write_embedding_bundle, write_saved_linear_head)
from regenerate_results_paper import MAIN_EXPERIMENTS, CONTROL_EXPERIMENTS, COMPARISON_EXPERIMENTS

FAMILIES = {f"{dataset}/{rep.lower()}": seeds
            for dataset, rep, seeds, _ in MAIN_EXPERIMENTS + CONTROL_EXPERIMENTS}
HEADS = {f"{d}/{r.lower()}" for d, r, *_ in COMPARISON_EXPERIMENTS}

# SHA-256 of ordered (y, g) int64 vectors, train then validation then test.
# Computed from the original evaluation bundles, independent of feature values.
LABELS = {
    "WB": "a8850ad9c5b5df3cd1f21231f405308ea0d992b1a298613fd33421ae82ebce07",
    "WB_no_spurious": "2dd875a3b24ab27d7640a64d0d2575b9c263660e004ddaad4094afaeb692fbc3",
    "CelebA": "7d60afb0eef459a3d27b9f1072bf486a903e436146fe9d23b3b19b41a5fd90d2",
    "multiNLI": "6ee46ce3d29125dea6217a24e0f087598c2320342e6ed3f6a029370b7cccab91",
    "CIFAR10": "beaaceddace92db498a75e5c4649eac79b4e15fa8de85ac76675d1d92d9793e8",
}


def verify_labels(dataset, labels):
    digest = hashlib.sha256()
    for name in SPLITS:
        for values in labels[name]:
            digest.update(np.asarray(values, dtype="<i8").tobytes())
    if digest.hexdigest() != LABELS[dataset]:
        raise ValueError(f"{dataset}: split labels or groups differ from the paper")


def train_args(family, seed, checkpoint):
    dataset, model = family.split("/")
    dataset = dataset.lower()
    args = ["--dataset", dataset.split("_")[0], "--model", model, "--seed", str(seed),
            "--save_dir", str(checkpoint.parent), "--model_filename", checkpoint.name]
    if dataset == "wb_no_spurious":
        args += ["--no_spurious"]
    if dataset == "cifar10":
        return args + ["--cifar-full-train"]
    if dataset == "celeba":
        args += ["--augmentation"]
    if model == "resnet50":
        return args + ["--epochs", "50", "--batch_size", "128" if dataset == "celeba" else "32",
                       "--weight_decay", "0.0001" if dataset == "celeba" else "0.01"]
    args += ["--optimizer", "adamw"]
    if model == "bert":
        return args + ["--epochs", "5", "--batch_size", "16", "--lr", "1e-5"]
    args += ["--lr_schedule", "cosine", "--weight_decay", "0.01", "--adam_beta2", "0.95"]
    if model == "debertav3":
        return args + ["--epochs", "3", "--batch_size", "64", "--lr", "1.5e-5",
                       "--warmup_steps", "1000", "--dropout", "0.1"]
    return args + ["--lr", "1e-5", "--epochs", "60" if dataset == "celeba" else "120",
                   "--batch_size", "128" if dataset == "celeba" else "32", "--amp"]


def sources(dataset, model, batch_size, workers):
    from finetuning.data import get_data_obj
    from torch.utils.data import Subset

    obj = get_data_obj(dataset.lower().split("_")[0], no_spurious=dataset == "WB_no_spurious")
    if dataset == "CIFAR10":
        from gather_embeddings import load_cifar10_source
        source = load_cifar10_source(obj.data_dir, split_seed=0)
        obj.datasets = {s: Subset(v.dataset, v.indices.tolist()) for s, v in source.splits.items()}
        obj.loaded = True
        labels = {s: (v.y, v.g) for s, v in source.splits.items()}
    else:
        if dataset == "multiNLI":
            obj.load_bert_features(feature_model=model)
        else:
            obj.load()
        offset = 0 if dataset == "multiNLI" else 1
        labels = {s: (getattr(obj, f"y_{s}").numpy().reshape(-1),
                      getattr(obj, f"g_{s}").numpy().reshape(-1) - offset) for s in SPLITS}
    verify_labels(dataset, labels)
    if dataset == "multiNLI":
        loaders = obj.create_loaders(batch_size, shuffle_train=False)
    else:
        loaders = obj.create_image_loaders(batch_size, shuffle_train=False, augmentation=False,
                                           num_workers=workers)
    return loaders, labels


def extract(model, loaders, labels, device):
    import torch

    model.to(device).eval()
    splits = {}
    with torch.inference_mode():
        for name in SPLITS:
            y, g = labels[name]
            features = None
            start = 0
            for x, target in loaders[name]:
                end = start + len(x)
                np.testing.assert_array_equal(target.numpy().reshape(-1), y[start:end])
                batch = model.embeddings(x.to(device)).float().cpu().numpy()
                if features is None:
                    features = np.empty((len(y), batch.shape[1]), dtype=np.float32)
                features[start:end] = batch
                start = end
            if start != len(y) or features is None:
                raise ValueError(f"Incomplete {name} extraction")
            splits[name] = SplitArrays(features, y.astype(np.int64), g.astype(np.int64))
    return splits


def export(family, seed, checkpoint, root, args):
    import torch
    from finetuning.finetune import get_model
    from finetuning.settings import DEVICE

    dataset, rep = family.split("/")
    relative = Path(family) / f"seed_{seed:03d}"
    destination, head = root / "embeddings" / relative, root / "last_layers" / relative
    if destination.exists() or (family in HEADS and head.exists()):
        raise FileExistsError(f"Use a fresh --root for {relative}")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    info = saved["training_info"]
    if (info["dataset"].lower(), info["model"], info["seed"], bool(info.get("no_spurious"))) != (
            dataset.lower().split("_")[0], rep, seed, dataset == "WB_no_spurious"):
        raise ValueError(f"Checkpoint identity mismatch: {checkpoint}")
    if info.get("reset_split") or (dataset == "CIFAR10" and
                                   info["config"]["train_examples"] != 50000):
        raise ValueError("Checkpoint used a different training split")
    model = get_model(rep, info["num_classes"], pretrained=False,
                      model_name_or_path=info.get("model_name_or_path"), dropout=info.get("dropout"))
    model.model.load_state_dict(saved["model_state_dict"], strict=True)
    del saved
    loaders, labels = sources(dataset, rep, args.batch_size, args.workers)
    splits = extract(model, loaders, labels, args.device or DEVICE)
    identity = dict(dataset=dataset, representation=rep, representation_seed=seed,
                    source={"format": "checkpoint", "sha256": sha256_file(checkpoint)})
    write_embedding_bundle(destination, splits=splits, **identity,
                           metadata={"training_info": info, "randomized_train_val_split": False})
    if family in HEADS:
        layer = model.model.classifier if rep == "bert" else model.model.fc
        write_saved_linear_head(head, **identity, weight=layer.weight.detach().cpu().numpy(),
                                bias=layer.bias.detach().cpu().numpy())


def check(root, family, seed):
    dataset, rep = family.split("/")
    relative = Path(family) / f"seed_{seed:03d}"
    bundle = EmbeddingBundle.load(root / "embeddings" / relative, verify_hashes=True)
    verify_labels(dataset, {s: (bundle.split(s).y, bundle.split(s).g) for s in SPLITS})
    train = bundle.split("train")
    if train.X.shape[1] != (2048 if rep == "resnet50" else 768):
        raise ValueError("Unexpected feature dimension")
    objects = [bundle]
    if family in HEADS:
        objects.append(SavedLinearHead.load(root / "last_layers" / relative,
                       classes=np.unique(train.y), input_features=train.X.shape[1], verify_hashes=True))
    for obj in objects:
        m = obj.manifest
        if (m["dataset"], m["representation"].lower(), m["representation_seed"]) != (dataset, rep, seed):
            raise ValueError(f"Wrong manifest identity in {obj.root}")
    if len(objects) == 2:
        sources = [obj.manifest["source"] for obj in objects]
        if all(s["format"] == "checkpoint" for s in sources) and sources[0] != sources[1]:
            raise ValueError("Embedding and head were exported from different checkpoints")

    # Compare only the actual .npy files. Paths and timestamps vary across machines.
    def digest(hashes):
        return hashlib.sha256("".join(hashes).encode("ascii")).hexdigest()

    with Path(__file__).with_name("finetuning").joinpath("reference_digests.csv").open() as stream:
        reference = next((r for r in csv.DictReader(stream)
                          if r["family"] == family and int(r["seed"]) == seed), None)
    if reference is None:
        return "no archived digest"
    features = digest(bundle.manifest["splits"][s]["X"]["sha256"] for s in SPLITS)
    head = ""
    if family in HEADS:
        head = digest(objects[1].manifest["parameters"][k]["sha256"] for k in ("weight", "bias"))
    if features == reference["embedding_digest"] and head == reference["head_digest"]:
        return "matches archive"
    return "valid layout, differs from archive"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "train", "export", "check"])
    parser.add_argument("--family", choices=FAMILIES)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--checkpoint", type=Path, help="Override the input checkpoint for export")
    parser.add_argument("--device", choices=["cuda", "cpu", "mps"])
    parser.add_argument("--batch-size", type=int, default=32, help="Extraction batch size")
    parser.add_argument("--workers", type=int, default=0, help="Image extraction workers")
    args = parser.parse_args()
    if args.action in ("train", "export") and (not args.family or args.seed is None):
        parser.error("Select one --family and --seed per job")
    if args.checkpoint and args.action != "export":
        parser.error("--checkpoint is only for export")
    if args.seed is not None and (not args.family or args.seed not in FAMILIES[args.family]):
        parser.error("Select a valid paper seed for one family")
    errors = []
    for family, seeds in FAMILIES.items():
        if args.family and family != args.family:
            continue
        for seed in seeds:
            if args.seed is not None and seed != args.seed:
                continue
            checkpoint = args.checkpoint or Path("models") / family / f"seed_{seed:03d}" / "model.pt"
            if args.action == "plan":
                for action in ("train", "export"):
                    print(shlex.join([sys.executable, "paper_inputs.py", action, "--family", family,
                                      "--seed", str(seed), "--root", str(args.root)] +
                                     (["--device", args.device] if args.device else [])))
            elif args.action == "train":
                if checkpoint.exists():
                    raise FileExistsError(checkpoint)
                command = [sys.executable, "finetuning/finetune.py", *train_args(family, seed, checkpoint)]
                if args.device:
                    command += ["--device", args.device]
                subprocess.run(command, check=True)
            elif args.action == "export":
                export(family, seed, checkpoint, args.root, args)
            else:
                try:
                    status = check(args.root, family, seed)
                    print(f"{family} {seed}: {status}", flush=True)
                except Exception as exc:
                    errors.append(f"{family} {seed}: {exc}")
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    main()
