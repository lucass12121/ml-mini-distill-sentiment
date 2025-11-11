import random
import torch
from datasets import load_dataset
from sklearn.model_selection import train_test_split

def get_dataset(name="sst2", seed=42):

    if name.lower() == "sst2":
        ds = load_dataset("glue", "sst2")
        def pick(split):
            return [x["sentence"] for x in ds[split]], [int(x["label"]) for x in ds[split]]
        train_texts, train_labels = pick("train")
        val_texts, val_labels = pick("validation")
        # GLUE SST-2 doesn't provide test labels publicly; we reuse val as test for demo
        test_texts, test_labels = val_texts, val_labels
    elif name.lower() == "imdb":
        ds = load_dataset("imdb")
        train_texts, train_labels = [x["text"] for x in ds["train"]], [int(x["label"]) for x in ds["train"]]
        test_texts, test_labels   = [x["text"] for x in ds["test"]],  [int(x["label"]) for x in ds["test"]]
        train_texts, val_texts, train_labels, val_labels = train_test_split(
            train_texts, train_labels, test_size=0.1, random_state=seed, stratify=train_labels
        )
    else:
        raise ValueError("Unsupported dataset: %s" % name)
    return train_texts, train_labels, val_texts, val_labels, test_texts, test_labels
