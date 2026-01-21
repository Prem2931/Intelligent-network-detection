from scipy.io import arff
import pandas as pd

def convert_arff(input_file, output_file):
    data, meta = arff.loadarff(input_file)
    df = pd.DataFrame(data)

    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].str.decode("utf-8")

    df.to_csv(output_file, index=False)
    print(output_file, "created")

convert_arff("data/KDDTrain+.arff", "data/train.csv")
convert_arff("data/KDDTest+.arff", "data/test.csv")
print("Script executed successfully")

