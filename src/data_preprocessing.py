import pandas as pd
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

def load_data(path):
    df = pd.read_csv(path, low_memory=False)

    if "difficulty" in df.columns:
        df = df.drop("difficulty", axis=1)

    labels = df["label"]
    df = df.drop("label", axis=1)

    cat_cols = df.select_dtypes(include=["object"]).columns
    num_cols = df.select_dtypes(exclude=["object"]).columns

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", MinMaxScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), cat_cols)
        ]
    )

    X = preprocessor.fit_transform(df)

    return X, labels.values, preprocessor

