# 🎭 Multimodal Emotion Recognition System

A Deep Learning based Multimodal Emotion Recognition System that predicts human emotions using speech, text, and multimodal fusion techniques.  
The project combines acoustic speech analysis and contextual language understanding to improve emotion classification performance.

---

# 📌 Project Overview

This project implements emotion recognition using three different modalities:

1. 🎤 Speech Emotion Recognition
2. 📝 Text Emotion Recognition
3. 🔗 Multimodal Fusion (Speech + Text)

The system uses Deep Learning, Speech Processing, and NLP techniques to classify emotions accurately.

---

# 🎯 Objective

The objective of this project is to recognize emotions from:

- Speech only
- Text only
- Combined Speech + Text (Multimodal Fusion)

The project demonstrates how combining multiple modalities improves emotional understanding and classification performance.

---

# 📂 Dataset

## Dataset Used
Toronto Emotional Speech Set (TESS)

The dataset contains:
- Speech audio recordings
- Emotion labels
- Spoken words
- Female voice recordings with multiple emotional expressions

## Emotions Included

- Angry
- Disgust
- Fear
- Happy
- Neutral
- Pleasant Surprise
- Sad

Dataset Link:  
https://tspace.library.utoronto.ca/handle/1807/24487

---

# 🛠 Technologies Used

- Python
- PyTorch
- Librosa
- HuggingFace Transformers (BERT)
- Scikit-learn
- NumPy
- Pandas
- Matplotlib
- Seaborn

---

# 📁 Project Structure

```text
project/
│
├── dataset/
│
├── models/
│   ├── speech_pipeline/
│   ├── text_pipeline/
│   └── fusion_pipeline/
│
├── Results/
│   ├── confusion_matrices/
│   ├── graphs/
│   └── tsne_plots/
│
├── README.md
├── requirements.txt
└── main.py
```

---

# 🎤 Speech Pipeline

## Architecture

```text
Audio
→ MFCC Feature Extraction
→ BiLSTM
→ Dense Layer
→ Emotion Classification
```

## Features

- MFCC features extracted using Librosa
- Temporal speech modeling using BiLSTM
- Captures emotional vocal cues such as:
  - Pitch
  - Tone
  - Energy
  - Intensity
- Speech emotion classification

---

# 📝 Text Pipeline

## Architecture

```text
Text
→ BERT Tokenization
→ BERT Embeddings
→ Dense Layer
→ Emotion Classification
```

## Features

- Contextual text understanding using BERT
- Transformer-based embeddings
- NLP-based emotion recognition
- Semantic emotional analysis

---

# 🔗 Fusion Pipeline

## Architecture

```text
Speech Features + Text Features
→ Concatenation Fusion
→ Neural Network
→ Emotion Classification
```

## Features

- Multimodal learning
- Combined speech and text understanding
- Improved emotion recognition performance
- Better contextual emotional interpretation

---

# ⚙️ Installation

## Step 1: Create Virtual Environment

### Windows

```bash
python -m venv venv
```

Activate the environment:

```bash
.\venv\Scripts\Activate.ps1
```

---

## Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 📦 Required Packages

- torch
- torchvision
- torchaudio
- librosa
- transformers
- scikit-learn
- matplotlib
- seaborn
- numpy
- pandas

---

# ▶️ Running the Project

## 🎤 Speech Pipeline

### Training

```bash
python models/speech_pipeline/train.py
```

### Testing

```bash
python models/speech_pipeline/test.py
```

---

## 📝 Text Pipeline

### Training

```bash
python models/text_pipeline/train.py
```

---

## 🔗 Fusion Pipeline

### Training

```bash
python models/fusion_pipeline/train.py
```

---

# 📊 Results

| Model | Accuracy |
|------|------|
| Speech Pipeline | 97.86% |
| Text Pipeline | Near-perfect validation accuracy |
| Fusion Pipeline | Near-perfect validation accuracy |

---

# 📈 Analysis

## 🎤 Speech Model

Speech-based emotion recognition performed strongly because vocal characteristics such as pitch, tone, energy, and speaking intensity contain rich emotional information.

---

## 📝 Text Model

Initial text-only performance was limited because isolated words lacked contextual meaning. After contextual sentence augmentation and BERT embeddings, the model performance improved significantly.

---

## 🔗 Fusion Model

The fusion model achieved the best performance by combining:
- Acoustic speech features
- Contextual semantic information

This multimodal approach improved emotional understanding and classification robustness.

---

# 📉 Visualizations

The project includes:

- Confusion Matrices
- Accuracy/Loss Graphs
- Emotion Cluster Visualization (t-SNE)
- Performance Comparison Charts

Example visual outputs can be found in:

```text
Results/
```

---

# 🧠 Deep Learning Concepts Used

- MFCC Feature Extraction
- BiLSTM Networks
- Transformer Models (BERT)
- Multimodal Fusion
- Neural Network Classification
- Speech Signal Processing
- NLP Embeddings

---

# ⚠️ Limitations

- Limited dataset size
- Reduced robustness in noisy environments
- Text model performance depends on contextual input quality
- Real-world spontaneous emotions may vary from trained samples

---

# 🚀 Future Improvements

- Real-time emotion recognition
- Video-based emotion recognition
- Transformer-based multimodal fusion
- Noise-robust speech models
- Larger and more diverse datasets
- Web deployment using FastAPI or Flask
- Real-time microphone input support

---

# ✅ Verify Installation

Run:

```bash
python main.py
```

If all dependencies are installed correctly, the project should execute without errors.

---

# 👨‍💻 Authors

Student Project — Multimodal Emotion Recognition System | Challa Harshitha

Developed using:
- Deep Learning
- Speech Processing
- Natural Language Processing
- Multimodal AI Techniques

---

# 📜 License

This project is developed for academic and research purposes.

---
