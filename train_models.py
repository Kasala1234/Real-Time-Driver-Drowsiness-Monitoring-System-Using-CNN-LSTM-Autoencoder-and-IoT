import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense,
    LSTM, Input
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from utils.preprocess import create_sequences, prepare_autoencoder_data

# =========================
# PATHS
# =========================
DATASET1_PATH = "data/dataset1_eye_state/dataset"
DATASET2_PATH = "data/dataset2_sequences/train"
DATASET3_PATH = "data/dataset3_drow/train"
MODEL_PATH = "models/"

# =========================
# CNN MODEL (Eye State)
# =========================
def train_cnn():
    datagen = ImageDataGenerator(rescale=1./255)

    train_gen = datagen.flow_from_directory(
        os.path.join(DATASET1_PATH, "train"),
        target_size=(24, 24),
        color_mode="grayscale",
        class_mode="binary",
        batch_size=32
    )

    model = Sequential([
        Conv2D(32, (3, 3), activation="relu", input_shape=(24, 24, 1)),
        MaxPooling2D(),
        Conv2D(64, (3, 3), activation="relu"),
        MaxPooling2D(),
        Flatten(),
        Dense(64, activation="relu"),
        Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(train_gen, epochs=10)
    model.save(os.path.join(MODEL_PATH, "cnn_eye_model.h5"))


# =========================
# LSTM MODEL (Fatigue)
# =========================
def train_lstm():
    data = np.random.rand(500)  # placeholder sequence data
    sequences = create_sequences(data, seq_length=30)

    X = sequences.reshape(sequences.shape[0], sequences.shape[1], 1)
    y = np.ones((X.shape[0], 1))

    model = Sequential([
        LSTM(50, return_sequences=False, input_shape=(30, 1)),
        Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(X, y, epochs=10)
    model.save(os.path.join(MODEL_PATH, "lstm_sequence_model.h5"))


# =========================
# AUTOENCODER (Sleep Fighting)
# =========================
def train_autoencoder():
    data = np.random.rand(500)  # placeholder normal behavior
    X = prepare_autoencoder_data(data)

    input_layer = Input(shape=(1,))
    encoded = Dense(8, activation="relu")(input_layer)
    decoded = Dense(1, activation="sigmoid")(encoded)

    autoencoder = Model(input_layer, decoded)
    autoencoder.compile(optimizer="adam", loss="mse")

    autoencoder.fit(X, X, epochs=10)
    autoencoder.save(os.path.join(MODEL_PATH, "autoencoder_drowsy.h5"))


# =========================
# MAIN TRAINING CALL
# =========================
if __name__ == "__main__":
    train_cnn()
    train_lstm()
    train_autoencoder()
    print("[INFO] All models trained and saved successfully.")