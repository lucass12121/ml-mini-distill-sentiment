# src/export_onnx.py
import argparse
import torch
from transformers import AutoTokenizer
from src.student import BiLSTMClassifier
from src.config import RUNS_DIR, DEFAULT_TEACHER

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)  # runs/student.pt 或 runs/student_quant*.pt
    parser.add_argument("--teacher", type=str, default=DEFAULT_TEACHER)  # distilbert-base-uncased
    parser.add_argument("--max_len", type=int, default=96)  # 和训练时一致/相近即可
    args = parser.parse_args()

    # ----- 构建学生模型并加载权重 -----
    tok = AutoTokenizer.from_pretrained(args.teacher, use_fast=True)
    model = BiLSTMClassifier(vocab_size=tok.vocab_size, pad_idx=tok.pad_token_id or 0)

    def _safe_load(path):
        try:
            return torch.load(path, map_location="cpu")  # 2.6+ 默认 weights_only=True
        except Exception:
            return torch.load(path, map_location="cpu", weights_only=False)  # 仅在你信任本地文件时允许
    state = _safe_load(args.checkpoint)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=False)
    model.eval()


    example = tok(
        ["hello world"],
        truncation=True,
        padding="max_length",
        max_length=args.max_len,
        return_tensors="pt",
    )
    input_ids = example["input_ids"]
    attention_mask = example["attention_mask"]


    out_path = RUNS_DIR / "student.onnx"


    dynamic_shapes = {
        "input_ids": {0: "batch", 1: "seq"},
        "attention_mask": {0: "batch", 1: "seq"},
    }

    torch.onnx.export(
        model,
        (input_ids, attention_mask),
        str(out_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        opset_version=18,
        do_constant_folding=True,
        dynamic_shapes=dynamic_shapes,
        export_params=True,
    )
    # ...

    print(f"Exported ONNX to {out_path}")

if __name__ == "__main__":
    main()
