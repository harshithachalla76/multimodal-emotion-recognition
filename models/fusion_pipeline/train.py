import os
import librosa
import numpy as np
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

from transformers import BertTokenizer, BertModel

from torch.utils.data import Dataset, DataLoader


# =========================
# CONFIG
# =========================

DATASET_PATH = "dataset"

MAX_LEN = 10
BATCH_SIZE = 16
EPOCHS = 5
LEARNING_RATE = 0.0001


# =========================
# LOAD DATA
# =========================

speech_features = []
text_inputs = []
labels = []


# =========================
# SPEECH FEATURE EXTRACTION
# =========================

def extract_mfcc(file_path):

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
# READ DATASET
# =========================

for folder in os.listdir(DATASET_PATH):

    folder_path = os.path.join(DATASET_PATH, folder)

    if os.path.isdir(folder_path):

        files = os.listdir(folder_path)[:50]

        for file in files:

            if file.endswith(".wav"):

                file_path = os.path.join(folder_path, file)

                try:

                    # Speech features
                    mfcc = extract_mfcc(file_path)

                    # Text extraction
                    parts = file.replace(".wav", "").split("_")

                    word = parts[1]

                    emotion = parts[2]

                    sentence = f"I feel {emotion} when saying {word}"

                    speech_features.append(mfcc)
                    text_inputs.append(sentence)
                    labels.append(emotion)

                except Exception as e:
                    print(f"Error: {e}")


# =========================
# CONVERT DATA
# =========================

speech_features = np.array(speech_features)

encoder = LabelEncoder()

labels = encoder.fit_transform(labels)

num_classes = len(encoder.classes_)


# =========================
# TRAIN TEST SPLIT
# =========================

X_speech_train, X_speech_test, X_text_train, X_text_test, y_train, y_test = train_test_split(
    speech_features,
    text_inputs,
    labels,
    test_size=0.2,
    random_state=42
)


# =========================
# TOKENIZER
# =========================

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')


# =========================
# DATASET CLASS
# =========================

class FusionDataset(Dataset):

    def __init__(self, speech, text, labels):

        self.speech = speech
        self.text = text
        self.labels = labels

    def __len__(self):

        return len(self.labels)

    def __getitem__(self, idx):

        text_encoding = tokenizer(
            self.text[idx],
            add_special_tokens=True,
            max_length=MAX_LEN,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )

        return {
            'speech': torch.tensor(self.speech[idx], dtype=torch.float32),

            'input_ids': text_encoding['input_ids'].flatten(),

            'attention_mask': text_encoding['attention_mask'].flatten(),

            'label': torch.tensor(self.labels[idx], dtype=torch.long)
        }


train_dataset = FusionDataset(
    X_speech_train,
    X_text_train,
    y_train
)

test_dataset = FusionDataset(
    X_speech_test,
    X_text_test,
    y_test
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE
)


# =========================
# FUSION MODEL
# =========================

class FusionModel(nn.Module):

    def __init__(self, num_classes):

        super(FusionModel, self).__init__()

        # Text Model
        self.bert = BertModel.from_pretrained('bert-base-uncased')

        # Speech Model
        self.speech_fc = nn.Linear(40, 128)

        # Fusion Layer
        self.fusion_fc1 = nn.Linear(768 + 128, 256)

        self.relu = nn.ReLU()

        self.dropout = nn.Dropout(0.3)

        self.fusion_fc2 = nn.Linear(256, num_classes)

    def forward(self, speech, input_ids, attention_mask):

        # Text embeddings
        bert_output = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        text_features = bert_output.pooler_output

        # Speech embeddings
        speech_features = self.speech_fc(speech)

        # Fusion
        combined = torch.cat(
            (speech_features, text_features),
            dim=1
        )

        output = self.fusion_fc1(combined)

        output = self.relu(output)

        output = self.dropout(output)

        output = self.fusion_fc2(output)

        return output


# =========================
# INITIALIZE MODEL
# =========================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = FusionModel(num_classes).to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# =========================
# TRAINING
# =========================

print("\nStarting Fusion Training...\n")

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0

    correct = 0
    total = 0

    for batch in train_loader:

        speech = batch['speech'].to(device)

        input_ids = batch['input_ids'].to(device)

        attention_mask = batch['attention_mask'].to(device)

        labels = batch['label'].to(device)

        optimizer.zero_grad()

        outputs = model(
            speech,
            input_ids,
            attention_mask
        )

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Loss: {total_loss:.4f} "
        f"Accuracy: {accuracy:.2f}%"
    )


# =========================
# SAVE MODEL
# =========================

torch.save(
    model.state_dict(),
    "models/fusion_pipeline/fusion_model.pth"
)

print("\nFusion Model Saved Successfully!")