import streamlit as st
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

st.title("🔐 Network Intrusion Detection System")

model = load_model("models/autoencoder_model.h5")

file = st.file_uploader("Upload NSL-KDD CSV File")

if file:
    df = pd.read_csv(file)

    if "difficulty" in df.columns:
        df = df.drop("difficulty", axis=1)

    labels = None
    if "label" in df.columns:
        labels = df["label"]
        df = df.drop("label", axis=1)

    df = pd.get_dummies(df)

    scaler = MinMaxScaler()
    X = scaler.fit_transform(df)

    recon = model.predict(X)
    mse = np.mean((X - recon)**2, axis=1)

    threshold = mse.mean() + mse.std()

    results = ["Attack" if i > threshold else "Normal" for i in mse]

    df["Prediction"] = results

    st.success("Detection Completed")
    st.write(df.head(50))
