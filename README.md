#  Lightweight Sentiment Analysis via Knowledge Distillation

This is my mini machine learning project — I trained a big BERT sentiment classifier first,  
then distilled it into a **tiny BiLSTM student model** that runs super fast 🚀  

I also tried **quantization (int8)** and **ONNX export** to make the model even smaller,  
then benchmarked accuracy, latency, and model size — plus a simple Streamlit demo for fun 🎛️

---

##  Quickstart (Windows-friendly setup)

```bash
# 1️⃣ Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\activate

# 2️⃣ Install all dependencies
pip install -r requirements.txt

# 3️⃣ Train a teacher model (BERT fine-tuned on SST-2)
python -m src.teacher_train --epochs 2 --model bert-base-uncased

# 4️⃣ Distill teacher knowledge into a small BiLSTM student
python -m src.distill --alpha 0.7 --tau 2.0 --epochs 3

# 5️⃣ (Optional) Quantize the student to int8
python -m src.quantize --checkpoint runs/student.pt

# 6️⃣ Export to ONNX for fast inference
python -m src.export_onnx --checkpoint runs/student_quant.pt

# 7️⃣ Benchmark speed & accuracy
python -m src.benchmark

# 8️⃣ Run the web demo
streamlit run demo/app.py
```

 You can also use `--dataset imdb` for a larger dataset,  
but **SST-2** trains much faster and works great for a compact demo.

---

##  Project Structure
```
ml-mini-distill-sentiment/
├─ README.md
├─ requirements.txt
├─ src/
│  ├─ config.py
│  ├─ data.py
│  ├─ teacher_train.py
│  ├─ student.py
│  ├─ distill.py
│  ├─ quantize.py
│  ├─ export_onnx.py
│  └─ benchmark.py
├─ demo/
│  └─ app.py
├─ notebooks/
│  ├─ eda.ipynb
│  └─ ablation.ipynb
└─ tests/
   ├─ test_data.py
   ├─ test_models.py
   └─ test_api.py
```

---

##  Results (SST-2 validation)

| Model | Accuracy | Size | Latency (CPU) | Speedup |
|--------|-----------|------|---------------|----------|
|  **Teacher (BERT)** | 0.91 | 250 MB | 132.36 ms | 1× |
|  **Student (PyTorch)** | 0.81 | 16 MB | **1.81 ms** | **73×** |
|  **Student (ONNX)** | 0.81 | 16 MB | **5.22 ms** | **25.3×** |
|  **Quantized Student (int8)** | 0.80 | 6 MB | ~2 ms | ~60× |

>  **Summary:**  
> Teacher → 132.36 ms  
> Student (PyTorch) → 1.81 ms  
> Student (ONNX) → 5.22 ms  
> 💨 **Speedup ≈ 25× faster than Teacher!**

---

##  Notes
- Default dataset: **SST-2** (binary sentiment: positive/negative)  
- GPU optional — works perfectly fine on CPU 💻  
- Each script in `src/` is modular and easy to extend  
- You can plug in your own dataset by editing `src/data.py`

---



