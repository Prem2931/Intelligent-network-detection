from src.data_preprocessing import load_data
from src.model import build_autoencoder
import numpy as np
from sklearn.decomposition import TruncatedSVD

# Load data
X, labels, preprocessor = load_data("data/train.csv")

labels = np.array(labels)

# Select only normal samples FIRST while sparse
normal_sparse = X[labels == "normal"]

print("Normal sparse shape:", normal_sparse.shape)

# Reduce dimensionality (sparse-safe PCA)
svd = TruncatedSVD(n_components=100, random_state=42)
normal_reduced = svd.fit_transform(normal_sparse)

# Convert to float32 for TensorFlow
normal_reduced = normal_reduced.astype("float32")

print("Reduced normal shape:", normal_reduced.shape)

# Build model
model = build_autoencoder(normal_reduced.shape[1])

# Train autoencoder
model.fit(
    normal_reduced,
    normal_reduced,
    epochs=20,
    batch_size=64,
    shuffle=True,
    validation_split=0.1
)

# Save model
model.save("models/autoencoder_model.h5")

print("Model trained and saved successfully")
