import os
import numpy as np
import librosa
import joblib

# ----------------------------------------------------------
# SETTINGS — must match your training setup
# ----------------------------------------------------------
N_MFCC = 40  # 👈 use the same number you used during training
MODEL_PATH = "svm_full_cpu_modelv2.joblib"
ENCODER_PATH = "label_encoderv2.joblib"
SCALER_PATH = "scalerv2.joblib"

# ----------------------------------------------------------
# LOAD MODEL + TOOLS
# ----------------------------------------------------------
print("📦 Loading trained SVM model and pre-processing tools...")
model = joblib.load(MODEL_PATH)
le = joblib.load(ENCODER_PATH)
scaler = joblib.load(SCALER_PATH)
print("✅ Model loaded successfully.\n")

# ----------------------------------------------------------
# MULTIPLE TESTING LOOP
# ----------------------------------------------------------
print("🎤 Custom Audio Testing (Trained Model Only)")
print("Type 'exit' anytime to quit.\n")

while True:
    test_file = input("Enter the path or name of your .wav file (or 'exit' to quit): ").strip()

    if test_file.lower() == "exit":
        print("👋 Exiting custom audio testing.")
        break

    if not os.path.exists(test_file):
        print("⚠️ File not found! Please check the path.\n")
        continue

    try:
        # Load and process your test audio
        y, sr = librosa.load(test_file, sr=16000, mono=True)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
        mfcc_mean = np.mean(mfcc.T, axis=0)
        mfcc_scaled = scaler.transform([mfcc_mean])

        # Predict
        pred = model.predict(mfcc_scaled)
        label = le.inverse_transform(pred)[0]
        print(f"🎯 Predicted Word: {label}\n")

    except Exception as e:
        print(f"❌ Error processing {test_file}: {e}\n")
