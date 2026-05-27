import os
import torch
import torch.nn as nn
import numpy as np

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
# LOAD TEXT + LABELS
# =========================

texts = []
labels = []

for folder in os.listdir(DATASET_PATH):

    folder_path = os.path.join(DATASET_PATH, folder)

    if os.path.isdir(folder_path):

        files = os.listdir(folder_path)[:50]

        for file in files:

            if file.endswith(".wav"):

                parts = file.replace(".wav", "").split("_")

                word = parts[1]

                emotion = parts[2]

                sentence = f"I feel {emotion} when saying {word}"

                texts.append(sentence)
                labels.append(emotion)


print("Sample Texts:")
print(texts[:5])


# =========================
# LABEL ENCODING
# =========================

encoder = LabelEncoder()

labels = encoder.fit_transform(labels)

num_classes = len(encoder.classes_)

print("\nEmotion Classes:")
print(encoder.classes_)


# =========================
# TRAIN TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    texts,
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

class TextDataset(Dataset):

    def __init__(self, texts, labels):

        self.texts = texts
        self.labels = labels

    def __len__(self):

        return len(self.texts)

    def __getitem__(self, idx):

        text = str(self.texts[idx])

        encoding = tokenizer(
    text,
    add_special_tokens=True,
    max_length=MAX_LEN,
    padding='max_length',
    truncation=True,
    return_attention_mask=True,
    return_tensors='pt'
)

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(self.labels[idx], dtype=torch.long)
        }


train_dataset = TextDataset(X_train, y_train)
test_dataset = TextDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)


# =========================
# MODEL
# =========================

class EmotionClassifier(nn.Module):

    def __init__(self, num_classes):

        super(EmotionClassifier, self).__init__()

        self.bert = BertModel.from_pretrained('bert-base-uncased')

        self.dropout = nn.Dropout(0.3)

        self.fc = nn.Linear(768, num_classes)

    def forward(self, input_ids, attention_mask):

        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        pooled_output = outputs.pooler_output

        output = self.dropout(pooled_output)

        output = self.fc(output)

        return output


# =========================
# INITIALIZE MODEL
# =========================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = EmotionClassifier(num_classes).to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# =========================
# TRAINING LOOP
# =========================

print("\nStarting Text Model Training...\n")

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for batch in train_loader:

        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)

        optimizer.zero_grad()

        outputs = model(input_ids, attention_mask)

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
    "models/text_pipeline/text_emotion_model.pth"
)

print("\nText Model Saved Successfully!")