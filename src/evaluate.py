import numpy as np
from tensorflow.keras.models import load_model
from src.data_preprocessing import load_data

X, labels, scaler = load_data("data/test.csv")

model = load_model("models/autoencoder_model.h5")

recon = model.predict(X)
mse = np.mean((X - recon)**2, axis=1)

threshold = mse.mean() + mse.std()

pred = ["Attack" if i > threshold else "Normal" for i in mse]

print("Sample predictions:")
print(pred[:20])
