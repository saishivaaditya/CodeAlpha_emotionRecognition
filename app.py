from flask import Flask, render_template, request
import librosa
import numpy as np
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Load trained model
model = load_model("emotion_model.h5")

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

# Home page
@app.route('/')
def home():
    return render_template('index.html')

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():

    if 'audio_file' not in request.files:
        return "No file uploaded"

    file = request.files['audio_file']

    if file.filename == '':
        return "No selected file"

    # Save uploaded file
    file_path = "temp.wav"
    file.save(file_path)

    # Load audio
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

    predicted_index = np.argmax(prediction)

    predicted_emotion = emotions[predicted_index]

    return render_template(
        'index.html',
        prediction=predicted_emotion
    )

# Run app
if __name__ == '__main__':
    app.run(debug=True)