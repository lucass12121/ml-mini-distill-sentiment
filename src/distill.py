import argparse
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm

from src.config import RUNS_DIR, DEFAULT_DATASET, DEFAULT_TEACHER, SEED
from src.data import get_dataset
from src.student import BiLSTMClassifier

# 固定随机性
torch.manual_seed(SEED)
np.random.seed(SEED)


class TextTensorDataset(Dataset):
    def __init__(self, encodings, labels=None, teacher_logits=None):
        self.enc = encodings
        self.labels = labels
        self.tlogits = teacher_logits

    def __len__(self):
        return self.enc["input_ids"].shape[0]

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.enc.items()}  # input_ids / attention_mask
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        if self.tlogits is not None:
            item["teacher_logits"] = torch.tensor(self.tlogits[idx], dtype=torch.float32)
        return item


def distillation_loss(student_logits, hard_labels, teacher_logits, alpha=0.7, tau=2.0):
    """
    L = alpha * KL(softmax(S/tau), softmax(T/tau)) * tau^2  + (1 - alpha) * CE(S, y)
    """
    ce = nn.CrossEntropyLoss()(student_logits, hard_labels)

    s = nn.LogSoftmax(dim=-1)(student_logits / tau)
    t = nn.Softmax(dim=-1)(teacher_logits / tau)
    kl = nn.KLDivLoss(reduction="batchmean")(s, t) * (tau * tau)

    return alpha * kl + (1 - alpha) * ce, {"ce": ce.item(), "kl": kl.item()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET)              # sst2 / imdb
    parser.add_argument("--teacher", type=str, default=DEFAULT_TEACHER)              # bert-base-uncased / distilbert-base-uncased
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=64)                        # Student 训练 batch size
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--tau", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max_len", type=int, default=128)                          # 96/64 更快更省内存
    parser.add_argument("--teacher_batch", type=int, default=64)                     # Teacher 前向分批大小
    args = parser.parse_args()

    tr_texts, tr_labels, val_texts, val_labels, te_texts, te_labels = get_dataset(args.dataset, seed=SEED)

    tokenizer = AutoTokenizer.from_pretrained(args.teacher, use_fast=True)
    teacher = AutoModelForSequenceClassification.from_pretrained(str(RUNS_DIR / "teacher_best"))
    teacher.eval()

    def encode(texts):
        return tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=args.max_len,
            return_tensors="pt",
        )

    @torch.inference_mode()
    def batched_teacher_logits(texts, batch_size=64):
        all_logits = []
        for i in tqdm(range(0, len(texts), batch_size), desc="Teacher logits", ncols=100):
            batch_texts = texts[i:i + batch_size]
            enc = tokenizer(
                batch_texts,
                truncation=True,
                padding="max_length",
                max_length=args.max_len,
                return_tensors="pt",
            )
            logits = teacher(**enc).logits.cpu().numpy()
            all_logits.append(logits.astype("float16"))  # 半精度更省内存
        return np.concatenate(all_logits, axis=0)

    tr_enc = encode(tr_texts)
    val_enc = encode(val_texts)

    tr_tlogits = batched_teacher_logits(tr_texts, batch_size=args.teacher_batch)
    val_tlogits = batched_teacher_logits(val_texts, batch_size=args.teacher_batch)


    vocab_size = tokenizer.vocab_size
    pad_idx = tokenizer.pad_token_id or 0
    student = BiLSTMClassifier(vocab_size=vocab_size, pad_idx=pad_idx)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    student.to(device)

    train_ds = TextTensorDataset(tr_enc, tr_labels, tr_tlogits)
    val_ds   = TextTensorDataset(val_enc, val_labels, val_tlogits)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, pin_memory=False)
    val_loader   = DataLoader(val_ds, batch_size=256, shuffle=False, pin_memory=False)

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr)


    best_acc, best_path = 0.0, RUNS_DIR / "student.pt"
    for epoch in range(1, args.epochs + 1):
        student.train()
        pbar = tqdm(train_loader, desc=f"Train epoch {epoch}", ncols=100)
        for batch in pbar:
            input_ids = batch["input_ids"].to(device)
            attn_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            tlogits = batch["teacher_logits"].to(device)

            logits = student(input_ids=input_ids, attention_mask=attn_mask)
            loss, _ = distillation_loss(logits, labels, tlogits, alpha=args.alpha, tau=args.tau)

            opt.zero_grad()
            loss.backward()
            opt.step()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})


        student.eval()
        correct, total = 0, 0
        with torch.inference_mode():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attn_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                logits = student(input_ids=input_ids, attention_mask=attn_mask)
                preds = logits.argmax(dim=-1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        acc = correct / max(1, total)
        print(f"Epoch {epoch}: val_acc={acc:.4f}")

        if acc > best_acc:
            best_acc = acc
            torch.save(student.state_dict(), best_path)
            print(f"Saved best student to {best_path} (acc={best_acc:.4f})")


if __name__ == "__main__":
    main()
