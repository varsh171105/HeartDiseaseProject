import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.regularizers import l2

# =====================================
# LOAD DATASET
# =====================================

df = pd.read_csv(
    "heart_disease_risk_dataset_earlymed.csv"
)

# =====================================
# PHYSICS-INFORMED FEATURES
# =====================================

# Poiseuille's Law
df["Flow_Resistance"] = (
    df["High_BP"] +
    df["High_Cholesterol"] +
    df["Smoking"] +
    df["Obesity"]
)

# Cardiac Work
df["Cardiac_Workload"] = (
    df["High_BP"] *
    df["Age"] *
    (df["Palpitations"] + 1)
)

# MAP Proxy
df["MAP_Proxy"] = (
    2 * df["High_BP"] +
    df["Obesity"] +
    df["Sedentary_Lifestyle"]
)

# Atherosclerosis
df["Atherosclerosis_Index"] = (
    df["Age"] *
    df["High_Cholesterol"]
)

# Risk Load
df["Risk_Load"] = (
    df["Age"] *
    (
        df["Diabetes"] +
        df["High_BP"] +
        df["Smoking"]
    )
)

# =====================================
# REMOVE STRONG FEATURES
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
# FEATURE SCALING
# =====================================

scaler = StandardScaler()

X = scaler.fit_transform(X)

X = X.astype(np.float32)
y = y.astype(np.float32)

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
# PINN-INSPIRED NETWORK
# =====================================

model = Sequential([

    Input(shape=(X_train.shape[1],)),

    Dense(
        16,
        activation='relu',
        kernel_regularizer=l2(0.01)
    ),

    Dropout(0.5),

    Dense(
        8,
        activation='relu',
        kernel_regularizer=l2(0.01)
    ),

    Dropout(0.5),

    Dense(
        1,
        activation='sigmoid'
    )
])

# =====================================
# COMPILE
# =====================================

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# =====================================
# EARLY STOPPING
# =====================================

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

# =====================================
# TRAIN
# =====================================

history = model.fit(
    X_train,
    y_train,
    validation_split=0.2,
    epochs=15,
    batch_size=128,
    callbacks=[early_stop],
    verbose=1
)

# =====================================
# PREDICTION
# =====================================

y_pred = model.predict(X_test)

y_pred = (y_pred > 0.5).astype(int)

# =====================================
# RESULTS
# =====================================

acc = accuracy_score(
    y_test,
    y_pred
)

print(
    "\nAccuracy :",
    round(acc*100,2),
    "%"
)

print(
    classification_report(
        y_test,
        y_pred
    )
)

# =====================================
# TRAIN VS VALIDATION ACCURACY
# =====================================

print(
    "\nFinal Training Accuracy:",
    round(history.history['accuracy'][-1]*100,2),
    "%"
)

print(
    "Final Validation Accuracy:",
    round(history.history['val_accuracy'][-1]*100,2),
    "%"
)
model.save("heart_model.keras")

print("Model Saved Successfully!") 