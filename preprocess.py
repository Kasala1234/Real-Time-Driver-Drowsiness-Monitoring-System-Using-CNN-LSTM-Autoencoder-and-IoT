import numpy as np

# =========================
# Normalize values
# =========================
def normalize_data(data):
    """
    Normalizes input data between 0 and 1
    """
    data = np.array(data, dtype="float32")
    min_val = np.min(data)
    max_val = np.max(data)

    if max_val - min_val == 0:
        return data

    normalized = (data - min_val) / (max_val - min_val)
    return normalized


# =========================
# Create sequences for LSTM
# =========================
def create_sequences(data, seq_length=30):
    """
    Converts data into sequences for LSTM
    """
    sequences = []

    for i in range(len(data) - seq_length):
        seq = data[i:i + seq_length]
        sequences.append(seq)

    return np.array(sequences)


# =========================
# Prepare data for autoencoder
# =========================
def prepare_autoencoder_data(data):
    """
    Prepares data for autoencoder training
    """
    data = np.array(data, dtype="float32")
    data = normalize_data(data)
    return data.reshape(-1, 1)