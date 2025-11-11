import argparse, os, numpy as np
from dataclasses import dataclass
from typing import Dict
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
import evaluate
from src.config import RUNS_DIR, DEFAULT_DATASET, DEFAULT_TEACHER, SEED
from src.data import get_dataset

@dataclass
class Data:
    train_texts: list
    train_labels: list
    val_texts: list
    val_labels: list

def tokenize_function(examples, tokenizer):
    return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=128)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET)
    parser.add_argument("--model", type=str, default=DEFAULT_TEACHER)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    accuracy = evaluate.load("accuracy")
    f1 = evaluate.load("f1")

    train_texts, train_labels, val_texts, val_labels, _, _ = get_dataset(args.dataset, seed=SEED)

    from datasets import Dataset
    train_ds = Dataset.from_dict({"text": train_texts, "label": train_labels})
    val_ds   = Dataset.from_dict({"text": val_texts,   "label": val_labels})

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2)

    def preprocess(batch):
        tok = tokenizer(batch["text"], truncation=True, padding="max_length", max_length=128)
        tok["labels"] = batch["label"]
        return tok

    train_ds = train_ds.map(preprocess, batched=True)
    val_ds   = val_ds.map(preprocess, batched=True)

    training_args = TrainingArguments(
        output_dir=str(RUNS_DIR / "teacher"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=64,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        logging_steps=50,
        seed=SEED,
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy.compute(predictions=preds, references=labels)["accuracy"],
            "f1": f1.compute(predictions=preds, references=labels)["f1"],
        }

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    # save
    out_dir = RUNS_DIR / "teacher_best"
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"Saved teacher to {out_dir}")

if __name__ == "__main__":
    main()
