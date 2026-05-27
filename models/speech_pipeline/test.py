import os
import librosa
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from torch.utils.data import Dataset, DataLoader


# =========================
# CONFIG
# =========================

DATASET_PATH = "dataset"

BATCH_SIZE = 32


# =========================
# FEATURE EXTRACTION
# =========================

features = []
labels = []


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


# Read dataset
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
                    print(f"Error: {e}")


X = np.array(features)
y = np.array(labels)


# =========================
# LABEL ENCODING
# =========================

encoder = LabelEncoder()

y = encoder.fit_transform(y)


# =========================
# TRAIN TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# =========================
# DATASET
# =========================

class EmotionDataset(Dataset):

    def __init__(self, features, labels):

        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):

        return len(self.features)

    def __getitem__(self, idx):

        return self.features[idx], self.labels[idx]


test_dataset = EmotionDataset(X_test, y_test)

test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)


# =========================
# MODEL
# =========================

class EmotionModel(nn.Module):

    def __init__(self):

        super(EmotionModel, self).__init__()

        self.lstm = nn.LSTM(
            input_size=40,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True
        )

        self.fc1 = nn.Linear(256, 128)

        self.relu = nn.ReLU()

        self.dropout = nn.Dropout(0.3)

        self.fc2 = nn.Linear(128, len(encoder.classes_))

    def forward(self, x):

        x = x.unsqueeze(1)

        output, (hn, cn) = self.lstm(x)

        output = output[:, -1, :]

        output = self.fc1(output)

        output = self.relu(output)

        output = self.dropout(output)

        output = self.fc2(output)

        return output


# =========================
# LOAD MODEL
# =========================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = EmotionModel().to(device)

model.load_state_dict(
    torch.load(
        "models/speech_pipeline/emotion_model.pth",
        map_location=device
    )
)

model.eval()

print("Model Loaded Successfully!")


# =========================
# TESTING
# =========================

all_predictions = []
all_labels = []

with torch.no_grad():

    for features_batch, labels_batch in test_loader:

        features_batch = features_batch.to(device)

        outputs = model(features_batch)

        _, predicted = torch.max(outputs, 1)

        all_predictions.extend(predicted.cpu().numpy())

        all_labels.extend(labels_batch.numpy())


# =========================
# RESULTS
# =========================

accuracy = accuracy_score(all_labels, all_predictions)

print(f"\nTest Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:\n")

print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=encoder.classes_
    )
)

# =========================
# CONFUSION MATRIX
# =========================

cm = confusion_matrix(all_labels, all_predictions)

print("\nConfusion Matrix:\n")
print(cm)

# Plot heatmap
plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=encoder.classes_,
    yticklabels=encoder.classes_
)

plt.title("Speech Emotion Confusion Matrix")

plt.xlabel("Predicted Label")

plt.ylabel("True Label")

# Save figure
plt.savefig(
    "Results/confusion_matrices/speech_confusion_matrix.png"
)

plt.show()