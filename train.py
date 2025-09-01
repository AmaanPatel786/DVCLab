import pandas as pd
from sklearn.linear_model import LinearRegression

# Load preprocessed dataset
df = pd.read_csv("processed.csv")

X = df[["value"]]
y = df["value_squared"]

# Train model
model = LinearRegression()
model.fit(X, y)

print("Model trained. Coefficient:", model.coef_[0])
