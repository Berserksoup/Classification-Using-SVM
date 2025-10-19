import os
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split

# ----------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------
DATASET_PATH = "."   # path where your folders like 'yes', 'no', etc. exist
N_MFCC = 40                # same number used during training
SAVED_MODEL = "svm_full_cpu_modelv2.joblib"
LABEL_ENCODER = "label_encoderv2.joblib"
SCALER = "scalerv2.joblib"

# ----------------------------------------------------------
# LOAD SAVED MODEL + ENCODERS
# ----------------------------------------------------------
print("📦 Loading trained model and encoders...")
model = joblib.load(SAVED_MODEL)
le = joblib.load(LABEL_ENCODER)
scaler = joblib.load(SCALER)
print("✅ Model loaded successfully.\n")

# ----------------------------------------------------------
# LOAD DATA (to evaluate again)
# ----------------------------------------------------------
X, y = [], []
word_dirs = [d for d in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, d)) and not d.startswith("_")]

for word in word_dirs:
    folder_path = os.path.join(DATASET_PATH, word)
    files = os.listdir(folder_path)
    for f in files[:100]:  # limit to avoid loading all 57k files again
        file_path = os.path.join(folder_path, f)
        try:
            y_audio, sr = librosa.load(file_path, sr=16000)
            mfcc = librosa.feature.mfcc(y=y_audio, sr=sr, n_mfcc=N_MFCC)
            mfcc_mean = np.mean(mfcc.T, axis=0)
            X.append(mfcc_mean)
            y.append(word)
        except:
            pass

X = np.array(X)
y = np.array(y)

# Encode and scale
y_enc = le.transform(y)
X_scaled = scaler.transform(X)

# Split (just for consistent visualization)
_, X_test, _, y_test = train_test_split(X_scaled, y_enc, test_size=0.2, stratify=y_enc, random_state=42)

# ----------------------------------------------------------
# PREDICT
# ----------------------------------------------------------
y_pred = model.predict(X_test)

# ----------------------------------------------------------
# CONFUSION MATRIX
# ----------------------------------------------------------
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(14, 10))
sns.heatmap(cm, xticklabels=le.classes_, yticklabels=le.classes_, cmap="Blues", cbar=True)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Speech Command Classification (SVM - CPU)")
plt.tight_layout()
plt.savefig("svmfinal.png", dpi=300)
plt.show()

# ----------------------------------------------------------
# ACCURACY PER CLASS BAR CHART
# ----------------------------------------------------------
report = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)
class_acc = [report[label]["recall"] for label in le.classes_]

plt.figure(figsize=(14, 6))
sns.barplot(x=le.classes_, y=class_acc, palette="coolwarm")
plt.xticks(rotation=90)
plt.xlabel("Word")
plt.ylabel("Recall (Accuracy per Class)")
plt.title("Accuracy per Class for Speech Commands (SVM)")
plt.tight_layout()
plt.savefig("accuracy_plot.png", dpi=300)
plt.show()

# ----------------------------------------------------------
# MFCC / SPECTROGRAM VISUALIZATION (for one sample)
# ----------------------------------------------------------
sample_path = os.path.join(DATASET_PATH, "yes", os.listdir(os.path.join(DATASET_PATH, "yes"))[0])
y_audio, sr = librosa.load(sample_path, sr=16000)
mfcc = librosa.feature.mfcc(y=y_audio, sr=sr, n_mfcc=N_MFCC)

plt.figure(figsize=(10, 6))
librosa.display.specshow(mfcc, sr=sr, x_axis="time", cmap="coolwarm")
plt.colorbar(format="%+2.0f dB")
plt.title("MFCC Spectrogram of Sample Speech ('yes')")
plt.tight_layout()
plt.savefig("spectrogram_example.png", dpi=300)
plt.show()
