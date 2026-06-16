import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("heart_disease_risk_dataset_earlymed.csv")

# Create same features used during training
df["Flow_Resistance"] = (
    df["High_BP"] +
    df["High_Cholesterol"] +
    df["Smoking"] +
    df["Obesity"]
)

df["Cardiac_Workload"] = (
    df["High_BP"] *
    df["Age"] *
    (df["Palpitations"] + 1)
)

df["MAP_Proxy"] = (
    2 * df["High_BP"] +
    df["Obesity"] +
    df["Sedentary_Lifestyle"]
)

df["Atherosclerosis_Index"] = (
    df["Age"] *
    df["High_Cholesterol"]
)

df["Risk_Load"] = (
    df["Age"] *
    (
        df["Diabetes"] +
        df["High_BP"] +
        df["Smoking"]
    )
)

X = df.drop([
    "Heart_Risk",
    "Chest_Pain",
    "Pain_Arms_Jaw_Back",
    "Cold_Sweats_Nausea",
    "Dizziness"
], axis=1)

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Load model
model = load_model("heart_model.keras")

# Predict first patient
sample = X_scaled[0].reshape(1, -1)

prediction = model.predict(sample)

print("Risk Probability:", prediction[0][0])

if prediction[0][0] > 0.5:
    print("HIGH HEART DISEASE RISK")
else:
    print("LOW HEART DISEASE RISK")