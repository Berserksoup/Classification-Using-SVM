# 🎙️ Speech Recognition using Support Vector Machine (SVM)

This project implements a **speech command classification system** using the **Support Vector Machine (SVM)** algorithm in Python.

It uses the [Google Speech Commands Dataset v0.01](https://www.kaggle.com/datasets/neehakurelli/google-speech-commands) and classifies short spoken words like *yes, no, up, down, stop*, etc.

---

## 🧠 Features
- Converts speech `.wav` files into **MFCC features**
- Trains an **SVM classifier** with RBF kernel
- Achieves **~43% accuracy** across 30 classes
- Generates confusion matrix, per-class accuracy, and MFCC spectrograms
- Allows **custom user audio testing**

---

## 🚀 How to Run
```bash
pip install -r requirements.txt
python src/main.py
python src/visualize_results.py
python src/test_voice.py
