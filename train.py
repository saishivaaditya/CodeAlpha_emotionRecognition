import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input
from tensorflow.keras.layers import Conv1D
from tensorflow.keras.layers import MaxPooling1D
from tensorflow.keras.layers import Flatten
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Dropout
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras.utils import to_categorical

# Load datasets
X_train = np.load("X_train.npy")
X_test = np.load("X_test.npy")
y_train = np.load("y_train.npy")
y_test = np.load("y_test.npy")

# Convert labels to categorical
y_train = to_categorical(y_train)
y_test = to_categorical(y_test)

# Number of classes
num_classes = y_train.shape[1]

# Build CNN model
model = Sequential()

# Input layer
model.add(Input(shape=(40, 1)))

# First Conv Layer
model.add(
    Conv1D(
        filters=256,
        kernel_size=5,
        padding='same',
        activation='relu'
    )
)

model.add(BatchNormalization())

# Reduced pooling size
model.add(MaxPooling1D(pool_size=2))

model.add(Dropout(0.3))

# Second Conv Layer
model.add(
    Conv1D(
        filters=128,
        kernel_size=5,
        padding='same',
        activation='relu'
    )
)

model.add(BatchNormalization())

# Reduced pooling size
model.add(MaxPooling1D(pool_size=2))

model.add(Dropout(0.3))

# Flatten layer
model.add(Flatten())

# Dense layer
model.add(Dense(64, activation='relu'))

model.add(Dropout(0.3))

# Output layer
model.add(Dense(num_classes, activation='softmax'))

# Compile model
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Show summary
model.summary()

# Train model
history = model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_test, y_test)
)

# Evaluate model
loss, accuracy = model.evaluate(X_test, y_test)

print("Test Accuracy:", accuracy)

# Save model
model.save("emotion_model.h5")

print("Model Trained and Saved Successfully!")