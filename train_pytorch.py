import pandas as pd
import numpy as np
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

# =====================================
# LOAD DATASET
# =====================================

df = pd.read_csv("heart_disease_risk_dataset_earlymed.csv")

# =====================================
# PHYSICS-INFORMED FEATURES
# =====================================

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

# =====================================
# FEATURES & TARGET
# =====================================

X = df.drop([
    "Heart_Risk",
    "Chest_Pain",
    "Pain_Arms_Jaw_Back",
    "Cold_Sweats_Nausea",
    "Dizziness"
], axis=1)

y = df["Heart_Risk"]

# =====================================
# SCALING
# =====================================

scaler = StandardScaler()
X = scaler.fit_transform(X)

# =====================================
# TRAIN TEST SPLIT
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# =====================================
# CONVERT TO TENSORS
# =====================================

X_train = torch.FloatTensor(X_train)
X_test = torch.FloatTensor(X_test)

y_train = torch.FloatTensor(
    y_train.values
).reshape(-1, 1)

y_test = torch.FloatTensor(
    y_test.values
).reshape(-1, 1)

# =====================================
# MODEL
# =====================================

class HeartNet(nn.Module):
    def __init__(self, input_size):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 16),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(8, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)

model = HeartNet(X_train.shape[1])

# =====================================
# LOSS & OPTIMIZER
# =====================================

criterion = nn.BCELoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# =====================================
# TRAINING
# =====================================

epochs = 15

for epoch in range(epochs):

    model.train()

    optimizer.zero_grad()

    outputs = model(X_train)

    loss = criterion(
        outputs,
        y_train
    )

    loss.backward()

    optimizer.step()

    print(
        f"Epoch {epoch+1}/{epochs} "
        f"Loss: {loss.item():.4f}"
    )

# =====================================
# SAVE PTH FILE
# =====================================

torch.save(
    model.state_dict(),
    "heart_model.pth"
)

print("\nheart_model.pth saved successfully!")

# =====================================
# TEST ACCURACY
# =====================================

model.eval()

with torch.no_grad():

    predictions = model(X_test)

    predictions = (
        predictions > 0.5
    ).float()

acc = accuracy_score(
    y_test,
    predictions
)

print(
    "\nAccuracy:",
    round(acc * 100, 2),
    "%"
)

print(
    classification_report(
        y_test,
        predictions
    )
)pip install streamlit