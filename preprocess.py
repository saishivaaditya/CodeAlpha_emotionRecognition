import os
import librosa
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split


emotion_dict = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised'
}


dataset_path = r"C:\Users\essad\OneDrive\Desktop\projectss\speechrecog\dataset"


features = []
labels = []


for actor in os.listdir(dataset_path):

    actor_path = os.path.join(dataset_path, actor)

    
    if not os.path.isdir(actor_path):
        continue

    for file in os.listdir(actor_path):

       
        if not file.endswith(".wav"):
            continue

       
        parts = file.split("-")

      
        if len(parts) < 3:
            continue

        
        emotion_code = parts[2]

       
        if emotion_code not in emotion_dict:
            continue

   
        emotion = emotion_dict[emotion_code]

        file_path = os.path.join(actor_path, file)

        try:
           
            audio, sr = librosa.load(
                file_path,
                duration=3,
                offset=0.5
            )

            
            mfcc = librosa.feature.mfcc(
                y=audio,
                sr=sr,
                n_mfcc=40
            )

            
            mfcc_scaled = np.mean(mfcc.T, axis=0)

            
            features.append(mfcc_scaled)
            labels.append(emotion)

        except Exception as e:
            print(f"Error processing file {file}: {e}")

X = np.array(features)
y = np.array(labels)

print("Feature Shape:", X.shape)
print("Label Shape:", y.shape)

encoder = LabelEncoder()
y = encoder.fit_transform(y)

X = np.expand_dims(X, axis=2)

print("Reshaped Feature Shape:", X.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

np.save("X_train.npy", X_train)
np.save("X_test.npy", X_test)
np.save("y_train.npy", y_train)
np.save("y_test.npy", y_test)

print("Preprocessing Completed Successfully!")