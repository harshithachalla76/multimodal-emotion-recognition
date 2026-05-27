import os
import librosa
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from torch.utils.data import Dataset, DataLoader


# =========================
# CONFIG
# =========================

DATASET_PATH = "dataset"

BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 0.001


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


# Convert to numpy arrays
X = np.array(features)
y = np.array(labels)


# =========================
# LABEL ENCODING
# =========================

encoder = LabelEncoder()

y = encoder.fit_transform(y)

print("Emotion Classes:")
print(encoder.classes_)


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
# PYTORCH DATASET
# =========================

class EmotionDataset(Dataset):

    def __init__(self, features, labels):

        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):

        return len(self.features)

    def __getitem__(self, idx):

        return self.features[idx], self.labels[idx]


train_dataset = EmotionDataset(X_train, y_train)
test_dataset = EmotionDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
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

        # Add sequence dimension
        x = x.unsqueeze(1)

        output, (hn, cn) = self.lstm(x)

        output = output[:, -1, :]

        output = self.fc1(output)
        output = self.relu(output)

        output = self.dropout(output)

        output = self.fc2(output)

        return output


# =========================
# INITIALIZE MODEL
# =========================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = EmotionModel().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

train_losses = []
train_accuracies = []

# =========================
# TRAINING LOOP
# =========================

print("\nStarting Training...\n")

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0

    correct = 0
    total = 0

    for features_batch, labels_batch in train_loader:

        features_batch = features_batch.to(device)
        labels_batch = labels_batch.to(device)

        optimizer.zero_grad()

        outputs = model(features_batch)

        loss = criterion(outputs, labels_batch)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        total += labels_batch.size(0)

        correct += (predicted == labels_batch).sum().item()

    accuracy = 100 * correct / total

    train_losses.append(running_loss)
    train_accuracies.append(accuracy)

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Loss: {running_loss:.4f} "
        f"Accuracy: {accuracy:.2f}%"
    )


print("\nTraining Completed!")

# Save model
torch.save(model.state_dict(), "models/speech_pipeline/emotion_model.pth")

print("Model saved successfully!")

# =========================
# ACCURACY GRAPH
# =========================

plt.figure(figsize=(8, 5))

plt.plot(train_accuracies, marker='o')

plt.title("Speech Model Accuracy")

plt.xlabel("Epoch")

plt.ylabel("Accuracy (%)")

plt.grid(True)

plt.savefig(
    "Results/graphs/speech_accuracy.png"
)

plt.show()


# =========================
# LOSS GRAPH
# =========================

plt.figure(figsize=(8, 5))

plt.plot(train_losses, marker='o')

plt.title("Speech Model Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.grid(True)

plt.savefig(
    "Results/graphs/speech_loss.png"
)

plt.show()