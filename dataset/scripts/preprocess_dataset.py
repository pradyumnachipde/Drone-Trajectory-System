
import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler


# ==========================================
# CONFIGURATION
# ==========================================

DATA_PATH = "dataset/raw/uav_trajectories.csv"

PROCESSED_PATH = "dataset/processed"

SCALER_PATH = "models/telemetry_scaler.joblib"

METADATA_PATH = "dataset/processed/metadata.json"

HISTORICAL_WINDOW = 30

PREDICTION_HORIZON = 10

STRIDE = 2

FEATURES = ["x", "y", "z", "vx", "vy", "vz"]

TARGETS = ["x", "y", "z"]


# ==========================================
# CREATE SEQUENCES
# ==========================================

def create_sequences(data):

    input_sequences = []

    output_sequences = []

    for trajectory_id, group in data.groupby("trajectory_id"):

        group = group.sort_values("time")

        feature_values = group[FEATURES].values

        # Transform using the fitted scaler
        scaled_values = scaler.transform(feature_values)

        # First three columns represent XYZ positions
        position_values = scaled_values[:, :3]

        total_length = len(group)

        for start in range(
            0,
            total_length - HISTORICAL_WINDOW - PREDICTION_HORIZON + 1,
            STRIDE
        ):

            input_end = start + HISTORICAL_WINDOW

            output_end = input_end + PREDICTION_HORIZON

            input_sequence = scaled_values[
                start:input_end
            ]

            output_sequence = position_values[
                input_end:output_end
            ]

            input_sequences.append(input_sequence)

            output_sequences.append(output_sequence)

    return (
        np.array(input_sequences, dtype=np.float32),
        np.array(output_sequences, dtype=np.float32)
    )


# ==========================================
# MAIN PREPROCESSING FUNCTION
# ==========================================

def preprocess_dataset():

    global scaler

    os.makedirs(PROCESSED_PATH, exist_ok=True)

    os.makedirs("models", exist_ok=True)

    print("Loading dataset...")

    data = pd.read_csv(DATA_PATH)

    # Check for missing values
    if data[FEATURES].isnull().any().any():

        raise ValueError("Dataset contains missing telemetry values.")

    # Get unique trajectory IDs
    trajectory_ids = data["trajectory_id"].unique()

    # Split by complete trajectories, not individual rows
    train_ids, temporary_ids = train_test_split(
        trajectory_ids,
        test_size=0.30,
        random_state=42
    )

    validation_ids, test_ids = train_test_split(
        temporary_ids,
        test_size=0.50,
        random_state=42
    )

    train_data = data[
        data["trajectory_id"].isin(train_ids)
    ]

    validation_data = data[
        data["trajectory_id"].isin(validation_ids)
    ]

    test_data = data[
        data["trajectory_id"].isin(test_ids)
    ]

    # ======================================
    # NORMALIZATION
    # ======================================

    print("Normalizing telemetry features...")

    scaler = MinMaxScaler(feature_range=(-1, 1))

    # Fit ONLY on training trajectories
    scaler.fit(train_data[FEATURES])

    # Save scaler for future prediction
    joblib.dump(scaler, SCALER_PATH)

    # ======================================
    # SEQUENCE GENERATION
    # ======================================

    print("Generating training sequences...")

    X_train, y_train = create_sequences(train_data)

    print("Generating validation sequences...")

    X_val, y_val = create_sequences(validation_data)

    print("Generating testing sequences...")

    X_test, y_test = create_sequences(test_data)

    # ======================================
    # SAVE PROCESSED DATA
    # ======================================

    np.savez_compressed(
        os.path.join(PROCESSED_PATH, "train.npz"),
        X=X_train,
        y=y_train
    )

    np.savez_compressed(
        os.path.join(PROCESSED_PATH, "validation.npz"),
        X=X_val,
        y=y_val
    )

    np.savez_compressed(
        os.path.join(PROCESSED_PATH, "test.npz"),
        X=X_test,
        y=y_test
    )

    # ======================================
    # SAVE METADATA
    # ======================================

    metadata = {
        "historical_window": HISTORICAL_WINDOW,
        "prediction_horizon": PREDICTION_HORIZON,
        "stride": STRIDE,
        "input_features": FEATURES,
        "target_features": TARGETS,
        "input_shape": list(X_train.shape[1:]),
        "output_shape": list(y_train.shape[1:]),
        "train_trajectories": len(train_ids),
        "validation_trajectories": len(validation_ids),
        "test_trajectories": len(test_ids),
        "train_samples": len(X_train),
        "validation_samples": len(X_val),
        "test_samples": len(X_test)
    }

    with open(METADATA_PATH, "w") as file:

        json.dump(metadata, file, indent=4)

    # ======================================
    # DISPLAY RESULTS
    # ======================================

    print("\nPreprocessing completed successfully!")

    print("\nTraining data:")
    print("X:", X_train.shape)
    print("y:", y_train.shape)

    print("\nValidation data:")
    print("X:", X_val.shape)
    print("y:", y_val.shape)

    print("\nTesting data:")
    print("X:", X_test.shape)
    print("y:", y_test.shape)

    print("\nScaler saved at:", SCALER_PATH)

    print("Processed data saved at:", PROCESSED_PATH)


if __name__ == "__main__":

    preprocess_dataset()
