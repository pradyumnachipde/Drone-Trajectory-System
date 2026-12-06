
import numpy as np
import json
import os


PROCESSED_PATH = "dataset/processed"

FILES = [
    "train.npz",
    "validation.npz",
    "test.npz"
]

print("\n========== DATASET VERIFICATION ==========\n")

for filename in FILES:

    filepath = os.path.join(PROCESSED_PATH, filename)

    dataset = np.load(filepath)

    X = dataset["X"]
    y = dataset["y"]

    print(filename)

    print("Input shape:", X.shape)

    print("Output shape:", y.shape)

    print("Contains NaN:", np.isnan(X).any() or np.isnan(y).any())

    print("Contains Infinity:", np.isinf(X).any() or np.isinf(y).any())

    assert X.ndim == 3
    assert y.ndim == 3

    assert X.shape[1:] == (30, 6)
    assert y.shape[1:] == (10, 3)

    assert len(X) == len(y)

    assert np.isfinite(X).all()
    assert np.isfinite(y).all()

    print("Status: PASSED\n")

with open(
    "dataset/processed/metadata.json",
    "r"
) as file:

    metadata = json.load(file)

print("Dataset metadata:")
print(json.dumps(metadata, indent=4))

print("\nAll dataset verification checks passed!")
