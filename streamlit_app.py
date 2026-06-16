import streamlit as st
import torch
import torch.nn as nn
import numpy as np

# ==========================
# PYTORCH MODEL
# ==========================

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

# ==========================
# LOAD MODEL
# ==========================

INPUT_SIZE = 19

model = HeartNet(INPUT_SIZE)

model.load_state_dict(
    torch.load(
        "heart_model.pth",
        map_location=torch.device("cpu")
    )
)

model.eval()

# ==========================
# PAGE
# ==========================

st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="❤️",
    layout="centered"
)

st.title("❤️ Heart Disease Risk Prediction")
st.markdown("Enter patient details and click Predict.")

# ==========================
# INPUTS
# ==========================

age = st.number_input(
    "Age",
    min_value=18,
    max_value=100,
    value=45
)

high_bp = st.selectbox(
    "High Blood Pressure",
    [0, 1]
)

high_chol = st.selectbox(
    "High Cholesterol",
    [0, 1]
)

smoking = st.selectbox(
    "Smoking",
    [0, 1]
)

obesity = st.selectbox(
    "Obesity",
    [0, 1]
)

diabetes = st.selectbox(
    "Diabetes",
    [0, 1]
)

palpitations = st.selectbox(
    "Palpitations",
    [0, 1]
)

sedentary = st.selectbox(
    "Sedentary Lifestyle",
    [0, 1]
)

# ==========================
# PREDICT
# ==========================

if st.button("Predict Risk"):

    flow_resistance = (
        high_bp +
        high_chol +
        smoking +
        obesity
    )

    cardiac_workload = (
        high_bp *
        age *
        (palpitations + 1)
    )

    map_proxy = (
        2 * high_bp +
        obesity +
        sedentary
    )

    atherosclerosis = (
        age *
        high_chol
    )

    risk_load = (
        age *
        (
            diabetes +
            high_bp +
            smoking
        )
    )

    sample = np.array([
    age,
    high_bp,
    high_chol,
    smoking,
    obesity,
    diabetes,
    palpitations,
    sedentary,

    flow_resistance,
    cardiac_workload,
    map_proxy,
    atherosclerosis,
    risk_load,

    0,
    0,
    0,
    0,
    0,
    0
], dtype=np.float32)

    sample = torch.tensor(
        sample.reshape(1, -1),
        dtype=torch.float32
    )

    with torch.no_grad():
        prediction = model(sample)

    risk = float(prediction.item())

    st.subheader("Prediction Result")

    st.progress(min(max(risk, 0.0), 1.0))

    st.write(
        f"Risk Probability: {risk*100:.2f}%"
    )

    if risk > 0.5:

        st.error(
            "⚠️ HIGH HEART DISEASE RISK"
        )

        st.markdown("""
### Recommendations

- Exercise regularly
- Reduce cholesterol
- Control blood pressure
- Stop smoking
- Consult a cardiologist
""")

    else:

        st.success(
            "✅ LOW HEART DISEASE RISK"
        )

        st.markdown("""
### Recommendations

- Maintain healthy lifestyle
- Continue regular exercise
- Eat balanced diet
- Attend regular health checkups
""")

    st.subheader("Physics-Informed Features")

    st.write("Flow Resistance:", flow_resistance)
    st.write("Cardiac Workload:", cardiac_workload)
    st.write("MAP Proxy:", map_proxy)
    st.write("Atherosclerosis Index:", atherosclerosis)
    st.write("Risk Load:", risk_load)