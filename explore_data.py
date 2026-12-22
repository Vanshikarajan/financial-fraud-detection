import pandas as pd

df = pd.read_csv("../data/paysim.csv")

print("Shape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nFirst 5 rows:")
print(df.head())
print("\nFraud count:")
print(df["isFraud"].value_counts())
print("\nTransaction types:")
print(df["type"].value_counts())