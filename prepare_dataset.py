import pandas as pd

df = pd.read_csv("../data/paysim.csv")

df_filtered = df[df["type"].isin(["CASH_OUT", "TRANSFER"])].copy()
print("After filtering to CASH_OUT/TRANSFER:", df_filtered.shape)

fraud_df = df_filtered[df_filtered["isFraud"] == 1]
legit_df = df_filtered[df_filtered["isFraud"] == 0]

print("Fraud cases (keeping all):", len(fraud_df))
print("Legit cases available:", len(legit_df))

# --- STRATIFIED sampling by step, using groupby().sample() directly ---
# (avoids a pandas bug where groupby().apply() with a custom lambda can
# corrupt the grouping column in the returned result)
LEGIT_SAMPLE_SIZE = 300_000
sample_fraction = LEGIT_SAMPLE_SIZE / len(legit_df)

legit_sampled = legit_df.groupby("step", group_keys=False).sample(
    frac=sample_fraction, random_state=42
)

print("Legit sampled (stratified):", len(legit_sampled))
print("Any missing step values?", legit_sampled["step"].isnull().sum())

final_df = pd.concat([fraud_df, legit_sampled], ignore_index=True)
final_df = final_df.sample(frac=1, random_state=42).reset_index(drop=True)

print("\nFinal dataset shape:", final_df.shape)
print("Final fraud rate:", (final_df["isFraud"].sum() / len(final_df)) * 100, "%")
print("Any missing step values in final?", final_df["step"].isnull().sum())

final_df.to_csv("paysim_filtered.csv", index=False)
print("\nSaved as data/paysim_filtered.csv")