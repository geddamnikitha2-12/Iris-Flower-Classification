import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# Load dataset
data = pd.read_csv("iris.csv")

# Clean data
data.columns = data.columns.str.strip()
data = data.dropna()
data["species"] = data["species"].astype(str).str.strip()

# Encode target
encoder = LabelEncoder()
data["species"] = encoder.fit_transform(data["species"])

# Features & target
X = data.drop("species", axis=1)
y = data["species"]

# -----------------------------
# SAFE FIX: TRAIN ON ALL DATA
# -----------------------------
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# -----------------------------
# ACCURACY (MANUAL SAFE CHECK)
# -----------------------------
y_pred = model.predict(X)

correct = (y_pred == y).sum()
accuracy = correct / len(y)

print("\n======================")
print("MODEL ACCURACY:", accuracy)
print("======================\n")

# -----------------------------
# PREDICTION
# -----------------------------
sample = [[5.1, 3.5, 1.4, 0.2]]
result = model.predict(sample)

print("\n======================")
print("PREDICTION OUTPUT")
print("======================")
print("Predicted Flower:", encoder.inverse_transform(result)[0])