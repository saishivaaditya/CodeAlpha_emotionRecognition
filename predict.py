import librosa
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.preprocessing import LabelEncoder

# Emotion labels
emotions = [
    'angry',
    'calm',
    'disgust',
    'fearful',
    'happy',
    'neutral',
    'sad',
    'surprised'
]

# Load trained model
model = load_model("emotion_model.h5")

# Load audio file
file_path = "test.wav"

audio, sr = librosa.load(
    file_path,
    duration=3,
    offset=0.5
)

# Extract MFCC
mfcc = librosa.feature.mfcc(
    y=audio,
    sr=sr,
    n_mfcc=40
)

# Scale MFCC
mfcc_scaled = np.mean(mfcc.T, axis=0)

# Reshape for CNN
x = np.expand_dims(mfcc_scaled, axis=0)
x = np.expand_dims(x, axis=2)

# Predict emotion
prediction = model.predict(x)

# Get predicted class
predicted_index = np.argmax(prediction)

# Get emotion label
predicted_emotion = emotions[predicted_index]

print("Predicted Emotion:", predicted_emotion)