import os
import numpy as np
import librosa
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.neural_network import MLPClassifier

# Path to dataset
AUDIO_DIR = "dataset/genres"
GENRES = sorted([
    g for g in os.listdir(AUDIO_DIR)
    if os.path.isdir(os.path.join(AUDIO_DIR, g))
])
print("Detected genres:", GENRES)

# Feature extraction
def extract_features(file_path):
    y, sr = librosa.load(file_path, duration=30)
    y = librosa.util.fix_length(y, size=sr * 30)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    delta_mfcc = librosa.feature.delta(mfcc)
    delta2_mfcc = librosa.feature.delta(mfcc, order=2)
    # pentru cele 12 note muzicale
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    # tonalitate armonica
    tonnetz = librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=sr)
    # de câte ori semnalul trece prin zero
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    rms = librosa.feature.rms(y=y)[0]
    # descrie echilibrul energetic al frecvențelor
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    # BPM estimat
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)

    features = np.hstack([
        np.mean(mfcc, axis=1), np.std(mfcc, axis=1),
        np.mean(delta_mfcc, axis=1), np.std(delta_mfcc, axis=1),
        np.mean(delta2_mfcc, axis=1), np.std(delta2_mfcc, axis=1),
        np.mean(chroma, axis=1), np.std(chroma, axis=1),
        np.mean(contrast, axis=1), np.std(contrast, axis=1),
        np.mean(tonnetz, axis=1), np.std(tonnetz, axis=1),
        np.mean(zcr), np.std(zcr),
        np.mean(rms), np.std(rms),
        np.mean(rolloff), np.std(rolloff),
        np.mean(centroid), np.std(centroid),
        tempo
    ])
    return features

# Dataset collection
features, labels = [], []

for label, genre in enumerate(GENRES):
    genre_dir = os.path.join(AUDIO_DIR, genre)
    print(f"\nProcessing genre: {genre}")
    for file in os.listdir(genre_dir):
        if file.endswith(".wav"):
            path = os.path.join(genre_dir, file)
            try:
                f = extract_features(path)
                features.append(f)
                labels.append(label)
                print(f"  Processed: {file}")
            except Exception as e:
                print(f"  Failed: {file}: {e}")

# Data preparation
if not features:
    raise ValueError("No features were extracted!")

X = np.array(features)
y = np.array(labels)

# Normalize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# PCA reduction (retain 99% variance)
pca = PCA(n_components=0.99, svd_solver='full')
X_pca = pca.fit_transform(X_scaled)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X_pca, y, test_size=0.2, random_state=42)

# Improved MLP model with regularization and early stopping
clf = MLPClassifier(
    hidden_layer_sizes=(1024, 512, 128),
    activation='relu',
    solver='adam', # optimizator
    alpha=1e-6,
    max_iter=1000,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=20,
    random_state=42
)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

# Evaluation
acc = accuracy_score(y_test, y_pred)
print(f"\nFinal accuracy: {acc:.4f}")
print("\nClassification report:")
print(classification_report(y_test, y_pred, target_names=GENRES))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='RdPu', xticklabels=GENRES, yticklabels=GENRES)
plt.title("Confusion Matrix")
plt.xlabel("Predicted Genre")
plt.ylabel("True Genre")
plt.tight_layout()
plt.show()

# Plot training loss curve
plt.figure(figsize=(8, 5))
plt.plot(clf.loss_curve_, label='Training Loss', color='purple')
plt.title('Loss Curve During Training')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# Predict class probabilities
y_proba = clf.predict_proba(X_test)

# Plot prediction confidence per sample
plt.figure(figsize=(12, 6))
for i in range(len(GENRES)):
    plt.plot(y_proba[:, i], label=f"{GENRES[i]}")

plt.title("Prediction Confidence per Class")
plt.xlabel("Sample index")
plt.ylabel("Predicted probability")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

