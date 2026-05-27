import os
import librosa
import numpy as np

DATASET_PATH = "dataset"

# Lists to store data
features = []
labels = []

# Function to extract MFCC features
def extract_features(file_path):

    # Load audio
    audio, sample_rate = librosa.load(file_path, sr=22050)

    # Extract MFCCs
    mfccs = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=40
    )

    # Convert to fixed size
    mfccs_scaled = np.mean(mfccs.T, axis=0)

    return mfccs_scaled


# Loop through emotion folders
for folder in os.listdir(DATASET_PATH):

    folder_path = os.path.join(DATASET_PATH, folder)

    if os.path.isdir(folder_path):

        # Loop through audio files
        for file in os.listdir(folder_path):

            if file.endswith(".wav"):

                file_path = os.path.join(folder_path, file)

                try:
                    # Extract MFCC features
                    mfcc = extract_features(file_path)

                    # Extract emotion label
                    emotion = file.split("_")[-1].replace(".wav", "")

                    # Store data
                    features.append(mfcc)
                    labels.append(emotion)

                    print(f"Processed: {file}")

                except Exception as e:
                    print(f"Error processing {file}: {e}")


# Convert to numpy arrays
features = np.array(features)
labels = np.array(labels)

print("\nPreprocessing Completed!")
print("Total Samples:", len(features))
print("Feature Shape:", features[0].shape)
print("Example Emotion:", labels[0])