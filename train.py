import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib  # for saving the model

# Load preprocessed dataset
df = pd.read_csv("processed.csv")

X = df[["value"]]
y = df["value_squared"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Save the trained model
joblib.dump(model, "model.pkl")

print("Model trained. Coefficient:", model.coef_[0])
print("Model saved to model.pkl")
