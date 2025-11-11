import os, time, torch, numpy as np, onnxruntime as ort
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from src.config import RUNS_DIR, DEFAULT_TEACHER
from src.student import BiLSTMClassifier

MAX_LEN = 96

def timeit(fn):

    for _ in range(3): fn()
    t0 = time.time()
    for _ in range(5): fn()
    return (time.time() - t0) * 1000 / 5  # 毫秒

def main():
    tok = AutoTokenizer.from_pretrained(DEFAULT_TEACHER, use_fast=True)
    text = ["this movie is surprisingly good!"]
    inputs = tok(text, truncation=True, padding="max_length", max_length=MAX_LEN, return_tensors="pt")

    # ===== Teacher (DistilBERT) =====
    teacher = AutoModelForSequenceClassification.from_pretrained(DEFAULT_TEACHER)
    teacher.eval()
    def run_teacher():
        with torch.no_grad():
            _ = teacher(**inputs).logits
    ms_teacher = timeit(run_teacher)
    print(f"Teacher (DistilBERT): {ms_teacher:.2f} ms")

    # ===== Student (PyTorch BiLSTM) =====
    student = BiLSTMClassifier(vocab_size=tok.vocab_size, pad_idx=tok.pad_token_id or 0)
    student.load_state_dict(torch.load(RUNS_DIR / "student.pt", map_location="cpu"))
    student.eval()
    def run_student():
        with torch.no_grad():
            _ = student(inputs['input_ids'])
    ms_student = timeit(run_student)
    print(f"Student (PyTorch): {ms_student:.2f} ms")

    # ===== Student (ONNX) =====
    onnx_path = RUNS_DIR / "student.onnx"
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_inputs = {
        "input_ids": inputs["input_ids"].numpy().astype(np.int64),
        "attention_mask": inputs["attention_mask"].numpy().astype(np.int64),
    }
    def run_onnx():
        _ = sess.run(["logits"], ort_inputs)
    ms_onnx = timeit(run_onnx)
    print(f"Student (ONNX): {ms_onnx:.2f} ms")

    # ===== Summary =====
    print("\n===== Summary =====")
    print(f"Teacher: {ms_teacher:.2f} ms")
    print(f"Student (PyTorch): {ms_student:.2f} ms")
    print(f"Student (ONNX): {ms_onnx:.2f} ms")
    print(f"Speedup vs Teacher: {ms_teacher / ms_onnx:.1f}x")

if __name__ == "__main__":
    main()
