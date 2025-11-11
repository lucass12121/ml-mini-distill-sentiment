
import argparse, torch
from transformers import AutoTokenizer
from src.student import BiLSTMClassifier
from src.config import RUNS_DIR, DEFAULT_TEACHER

def safe_load(path):
    try:
        return torch.load(path, map_location="cpu")  # PyTorch 2.6+ 默认 weights_only=True
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)  # runs/student.pt 或 runs/student_quant.pt
    parser.add_argument("--teacher", default=DEFAULT_TEACHER)   # distilbert-base-uncased
    parser.add_argument("--max_len", type=int, default=96)
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(args.teacher, use_fast=True)
    model = BiLSTMClassifier(vocab_size=tok.vocab_size, pad_idx=tok.pad_token_id or 0)
    state = safe_load(args.checkpoint)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=False)
    model.eval()


    ex = tok(["hello world"], truncation=True, padding="max_length",
             max_length=args.max_len, return_tensors="pt")
    input_ids = ex["input_ids"]
    attention_mask = ex["attention_mask"]

    out_path = RUNS_DIR / "student.onnx"
    torch.onnx.export(
        model,
        (input_ids, attention_mask),
        str(out_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        opset_version=18,
        do_constant_folding=True,
        export_params=True,

    )
    print(f"Exported ONNX to {out_path} (fixed shape: batch=1, seq_len={args.max_len})")

if __name__ == "__main__":
    main()
