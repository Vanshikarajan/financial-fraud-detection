import pandas as pd

df = pd.read_csv("../data/paysim.csv")

# Confirm: does fraud ever happen outside TRANSFER/CASH_OUT?
fraud_by_type = df[df["isFraud"] == 1]["type"].value_counts()
print("Fraud count by transaction type:")
print(fraud_by_type)