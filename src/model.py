from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense

def build_autoencoder(input_dim):
    inp = Input(shape=(input_dim,))
    x = Dense(64, activation="relu")(inp)
    x = Dense(32, activation="relu")(x)
    x = Dense(16, activation="relu")(x)

    x = Dense(32, activation="relu")(x)
    x = Dense(64, activation="relu")(x)
    out = Dense(input_dim, activation="sigmoid")(x)

    model = Model(inp, out)
    model.compile(optimizer="adam", loss="mse")

    return model

