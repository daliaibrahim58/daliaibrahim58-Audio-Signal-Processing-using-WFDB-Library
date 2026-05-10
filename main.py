import os
import wfdb
import numpy as np
import librosa
from scipy import signal
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler

# =====================================================
# Dataset Path
# =====================================================

dataset_path = "data"

# =====================================================
# Classes
# =====================================================

classes = {
    "0": 0,
    "1": 1,
    "2": 2
}

# =====================================================
# Create Lists
# =====================================================

X = []
y = []

# =====================================================
# Load Dataset
# =====================================================

for class_name, label in classes.items():

    folder_path = os.path.join(dataset_path, class_name)

    print(f"\nChecking Folder: {folder_path}")

    if not os.path.exists(folder_path):

        print("Folder does not exist!")

        continue

    files = os.listdir(folder_path)

    print(f"Number of files: {len(files)}")

    for file_name in files:

        file_path = os.path.join(folder_path, file_name)

        print(f"\nProcessing: {file_name}")

        try:

            # ==========================================
            # Load Audio
            # ==========================================

            audio_data, fs = librosa.load(
                file_path,
                sr=None
            )

            # ==========================================
            # Normalize Audio
            # ==========================================

            audio_data = audio_data / np.max(np.abs(audio_data))

            # ==========================================
            # Convert To WFDB
            # ==========================================

            audio_wfdb = audio_data.reshape(-1, 1)

            wfdb.wrsamp(
                record_name='temp_audio',
                fs=fs,
                units=['mV'],
                sig_name=['audio'],
                p_signal=audio_wfdb,
                fmt=['16']
            )

            # ==========================================
            # Read WFDB Record
            # ==========================================

            record = wfdb.rdrecord('temp_audio')

            signals = record.p_signal[:, 0]
            sampling_rate = record.fs

            # ==========================================
            # Noise Reduction
            # ==========================================

            cutoff_freq = min(
                3000,
                sampling_rate // 2 - 100
            )

            b, a = signal.butter(
                N=4,
                Wn=cutoff_freq / (sampling_rate / 2),
                btype='low'
            )

            filtered_audio = signal.filtfilt(
                b,
                a,
                signals
            )

            # ==========================================
            # MFCC Feature Extraction
            # ==========================================

            mfccs = librosa.feature.mfcc(
                y=filtered_audio,
                sr=sampling_rate,
                n_mfcc=40
            )

            features = np.mean(
                mfccs.T,
                axis=0
            )

            # ==========================================
            # Store Features
            # ==========================================

            X.append(features)
            y.append(label)

        except Exception as e:

            print("=================================")
            print("ERROR")
            print("File:", file_path)
            print(e)
            print("=================================")

# =====================================================
# Convert To Arrays
# =====================================================

X = np.array(X)
y = np.array(y)

print("\n=================================")
print("Dataset Loaded Successfully!")
print("Total Samples:", len(X))
print("=================================")

# =====================================================
# Stop If No Data
# =====================================================

if len(X) == 0:

    print("\nNo audio files were loaded!")

    exit()

# =====================================================
# Split Dataset
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =====================================================
# Feature Scaling
# =====================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# =====================================================
# Build Model
# =====================================================

model = SVC(kernel='rbf')

# =====================================================
# Train Model
# =====================================================

print("\nTraining Model...")

model.fit(X_train, y_train)

print("Training Completed!")

# =====================================================
# Test Model
# =====================================================

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print(f"\nAccuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        y_pred
    )
)

# =====================================================
# Predict New Audio
# =====================================================

test_audio_path = input(
    "\nEnter audio file path: "
)

# =====================================================
# Load Audio
# =====================================================

new_audio, new_sr = librosa.load(
    test_audio_path,
    sr=None
)

# =====================================================
# Normalize Audio
# =====================================================

new_audio = new_audio / np.max(np.abs(new_audio))

# =====================================================
# Noise Reduction
# =====================================================

new_cutoff = min(
    3000,
    new_sr // 2 - 100
)

b, a = signal.butter(
    N=4,
    Wn=new_cutoff / (new_sr / 2),
    btype='low'
)

filtered_new_audio = signal.filtfilt(
    b,
    a,
    new_audio
)

# =====================================================
# MFCC Extraction
# =====================================================

new_mfcc = librosa.feature.mfcc(
    y=filtered_new_audio,
    sr=new_sr,
    n_mfcc=40
)

new_features = np.mean(
    new_mfcc.T,
    axis=0
).reshape(1, -1)

# =====================================================
# Feature Scaling
# =====================================================

new_features = scaler.transform(new_features)

# =====================================================
# Prediction
# =====================================================

prediction = model.predict(new_features)

print(f"\nPrediction: {prediction[0]}")

# =====================================================
# Plot Signal
# =====================================================

time = np.linspace(
    0,
    len(signals) / sampling_rate,
    len(signals)
)

plt.figure(figsize=(12, 6))

plt.plot(time, signals)

plt.title("Audio Signal")

plt.xlabel("Time")

plt.ylabel("Amplitude")

plt.show()