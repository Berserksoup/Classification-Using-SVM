import os
import numpy as np
import librosa
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.svm import SVC      # ✅ CPU version
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# ----------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------
DATA_DIR = "."                 # Current folder (where main.py + dataset folders are)
MAX_SAMPLES_PER_CLASS = 2000    # limit samples per word for speed
N_MFCC = 40
SAVED_MODEL_NAME = "svm_full_cpu_modelv2.joblib"
# ----------------------------------------------------------

def extract_features(file_path):
    """Extract MFCC mean vector from one WAV file."""
    y, sr = librosa.load(file_path, sr=16000)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    return np.mean(mfcc.T, axis=0)

# ----------------------------------------------------------
# LOAD DATASET AND EXTRACT FEATURES
# ----------------------------------------------------------
all_folders = [f for f in os.listdir(DATA_DIR)
               if os.path.isdir(f) and not f.startswith("_")]
print("📂 Found word folders:", all_folders)

X, y = [], []
for word in all_folders:
    folder = os.path.join(DATA_DIR, word)
    files = [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".wav")]
    files = files[:MAX_SAMPLES_PER_CLASS]
    print(f"Processing '{word}' ({len(files)} files)...")
    for f in files:
        try:
            feat = extract_features(f)
            X.append(feat)
            y.append(word)
        except Exception as e:
            print("Error reading", f, ":", e)

X = np.array(X)
y = np.array(y)
print(f"\n✅ Feature extraction complete. Total samples: {len(X)}")

# ----------------------------------------------------------
# SPLIT DATA + ENCODE + SCALE
# ----------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_test_enc = le.transform(y_test)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ----------------------------------------------------------
# TRAIN SVM MODEL (CPU)
# ----------------------------------------------------------
print("\n🚀 Training full SVM model on CPU...")
model = SVC(kernel='rbf', C=10, gamma='scale', cache_size=1000)
model.fit(X_train_scaled, y_train_enc)
print("✅ Training complete.\n")

# ----------------------------------------------------------
# EVALUATE MODEL
# ----------------------------------------------------------
y_pred = model.predict(X_test_scaled)
acc = accuracy_score(y_test_enc, y_pred)
print(f"✅ Overall Accuracy: {acc*100:.2f}%\n")

print("Classification Report:")
print(classification_report(y_test_enc, y_pred, target_names=le.classes_))

cm = confusion_matrix(y_test_enc, y_pred)
plt.figure(figsize=(12,10))
sns.heatmap(cm, annot=False, xticklabels=le.classes_, yticklabels=le.classes_, cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Speech Command Classification (SVM - CPU)")
plt.tight_layout()
plt.show()

# ----------------------------------------------------------
# SAVE MODEL
# ----------------------------------------------------------
joblib.dump(model, SAVED_MODEL_NAME)
joblib.dump(le, "label_encoderv2.joblib")
joblib.dump(scaler, "scalerv2.joblib")
print(f"💾 Model saved as '{SAVED_MODEL_NAME}'\n")

# ----------------------------------------------------------
# CUSTOM VOICE TEST (Multiple Times)
# ----------------------------------------------------------
print("\n🎤 Custom Audio Testing Section")
print("You can test multiple .wav files.")
print("Type 'exit' anytime to quit.\n")

# Load saved model and preprocessing tools once
model = joblib.load(SAVED_MODEL_NAME)
le = joblib.load("label_encoder.joblib")
scaler = joblib.load("scaler.joblib")

while True:
    test_file = input("Enter the path or name of your .wav file (or 'exit' to quit): ").strip()

    if test_file.lower() == "exit":
        print("👋 Exiting custom audio testing.")
        break

    if not os.path.exists(test_file):
        print("⚠️ File not found! Please try again.\n")
        continue

    try:
        # Load and process your test audio
        y, sr = librosa.load(test_file, sr=16000)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
        mfcc_mean = np.mean(mfcc.T, axis=0)
        mfcc_scaled = scaler.transform([mfcc_mean])

        # Predict and display result
        pred = model.predict(mfcc_scaled)
        label = le.inverse_transform(pred)[0]
        print(f"🎯 Predicted Word: {label}\n")

    except Exception as e:
        print(f"❌ Error processing {test_file}: {e}\n")
