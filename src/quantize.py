import argparse, torch
from src.student import BiLSTMClassifier
from src.config import RUNS_DIR, DEFAULT_TEACHER
from transformers import AutoTokenizer

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=str(RUNS_DIR / "student.pt"))
    parser.add_argument("--teacher", type=str, default=DEFAULT_TEACHER)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.teacher, use_fast=True)
    model = BiLSTMClassifier(vocab_size=tokenizer.vocab_size, pad_idx=tokenizer.pad_token_id or 0)
    state = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(state)
    model.eval()

    qmodel = torch.quantization.quantize_dynamic(model, {torch.nn.Linear, torch.nn.LSTM}, dtype=torch.qint8)
    out = RUNS_DIR / "student_quant.pt"
    torch.save(qmodel.state_dict(), out)
    print(f"Saved quantized student to {out}")

if __name__ == "__main__":
    main()
