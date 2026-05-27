import os
import librosa
import numpy as np
import matplotlib.pyplot as plt

from sklearn.manifold import TSNE
from sklearn.preprocessing import LabelEncoder


DATASET_PATH = "dataset"

features = []
labels = []


# =========================
# FEATURE EXTRACTION
# =========================

def extract_features(file_path):

    audio, sample_rate = librosa.load(
        file_path,
        sr=22050,
        res_type='kaiser_fast'
    )

    mfccs = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=40
    )

    mfccs_scaled = np.mean(mfccs.T, axis=0)

    return mfccs_scaled


# =========================
# LOAD DATA
# =========================

for folder in os.listdir(DATASET_PATH):

    folder_path = os.path.join(DATASET_PATH, folder)

    if os.path.isdir(folder_path):

        files = os.listdir(folder_path)[:50]

        for file in files:

            if file.endswith(".wav"):

                file_path = os.path.join(folder_path, file)

                try:

                    mfcc = extract_features(file_path)

                    emotion = file.split("_")[-1].replace(".wav", "")

                    features.append(mfcc)

                    labels.append(emotion)

                except Exception as e:

                    print(e)


features = np.array(features)

encoder = LabelEncoder()

labels_encoded = encoder.fit_transform(labels)


# =========================
# t-SNE
# =========================

tsne = TSNE(
    n_components=2,
    random_state=42,
    perplexity=30
)

tsne_features = tsne.fit_transform(features)


# =========================
# PLOT
# =========================

plt.figure(figsize=(10, 8))

for emotion in np.unique(labels_encoded):

    indices = labels_encoded == emotion

    plt.scatter(
        tsne_features[indices, 0],
        tsne_features[indices, 1],
        label=encoder.classes_[emotion]
    )

plt.legend()

plt.title("t-SNE Emotion Clusters (Speech Features)")

plt.xlabel("Dimension 1")

plt.ylabel("Dimension 2")

plt.grid(True)

plt.savefig(
    "Results/tsne_plots/speech_tsne.png"
)

plt.show()