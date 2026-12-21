"""Prepare CelebA metadata or MultiNLI caches from local benchmark releases."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import torch

from paper_inputs import verify_labels


def celeba(root):
    attrs = pd.read_csv(root / "list_attr_celeba.txt", sep=r"\s+", skiprows=1, index_col=0)
    partition = pd.read_csv(root / "list_eval_partition.txt", sep=r"\s+", header=None,
                            names=["img_filename", "split"], index_col=0)
    frame = attrs[["Blond_Hair", "Male"]].join(partition, validate="one_to_one")
    frame["Female"] = -frame.pop("Male")
    frame["img_filename"] = frame.index
    y, a = (frame.Blond_Hair + 1) // 2, (frame.Female + 1) // 2
    frame["y"] = y
    verify_labels("CelebA", {s: (y[frame.split == i], (2*y+a)[frame.split == i])
                             for i, s in enumerate(("train", "val", "test"))})
    with (root / "metadata_celeba_Blond_Hair_Female.csv").open("x") as stream:
        frame.to_csv(stream, index=False)


def read_pairs(path):
    # GLUE MNLI TSV format, matching utils_glue.MnliProcessor.
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
        next(reader)
        for row in reader:
            yield row[8], row[9], ["contradiction", "entailment", "neutral"].index(row[-1])


def multinli(root, model):
    from transformers import AutoTokenizer
    from finetuning.model import TRANSFORMER_MODEL_NAMES

    metadata = pd.read_csv(root / "metadata_random.csv")
    y, a = metadata.gold_label, metadata.sentence2_has_negation
    verify_labels("multiNLI", {s: (y[metadata.split == i], (2*y+a)[metadata.split == i])
                               for i, s in enumerate(("train", "val", "test"))})
    destination = root / f"multiNLI_{model}_features"
    if destination.exists():
        raise FileExistsError(destination)
    identifier = TRANSFORMER_MODEL_NAMES[model]
    tokenizer = AutoTokenizer.from_pretrained(identifier, use_fast=False)
    cache_id = identifier.split("/")[-1]
    offset = 0
    with TemporaryDirectory(dir=root) as tmp:
        staging = Path(tmp) / "features"
        staging.mkdir()
        for stem, split, suffix in (("train", "train", "mnli"),
                                    ("dev_matched", "dev", "mnli"),
                                    ("dev_mismatched", "dev", "mnli-mm")):
            records = []
            for first, second, label in read_pairs(root / "MNLI" / f"{stem}.tsv"):
                if label != y.iloc[offset]:
                    raise ValueError(f"GLUE and metadata disagree at row {offset}")
                tokens = tokenizer(first, second, truncation=True, max_length=128, padding="max_length")
                records.append(dict(tokens, label=label))
                offset += 1
            torch.save(records, staging / f"cached_{split}_{cache_id}_128_{suffix}")
            del records
        if offset != len(metadata):
            raise ValueError(f"Read {offset} rows, expected {len(metadata)}")
        staging.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=["celeba", "bert", "debertav3"])
    args = parser.parse_args()
    if args.source == "celeba":
        celeba(Path("data/CelebA"))
    else:
        multinli(Path("data/multiNLI"), args.source)


if __name__ == "__main__":
    main()
