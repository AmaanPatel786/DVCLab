import pandas as pd

# Load dataset
df = pd.read_csv("data.csv")

# Simple preprocessing: add a new column
df["value_squared"] = df["value"] ** 2

# Save preprocessed data
df.to_csv("processed.csv", index=False)
print("Preprocessing complete. Saved to processed.csv")
