import streamlit as st

# ==================================
# PAGE CONFIG
# ==================================

st.set_page_config(
    page_title="Heart Disease Risk Management",
    page_icon="❤️",
    layout="wide"
)

# ==================================
# CUSTOM CSS
# ==================================

st.markdown("""
<style>

.main {
    background-color: #f5f7ff;
}

.big-title{
    text-align:center;
    color:#ff4b4b;
    font-size:45px;
    font-weight:bold;
}

.card{
    background:white;
    padding:20px;
    border-radius:15px;
    box-shadow:0px 2px 15px rgba(0,0,0,0.1);
}

</style>
""", unsafe_allow_html=True)

st.markdown(
    '<p class="big-title">❤️ Heart Disease Risk Management System</p>',
    unsafe_allow_html=True
)

# ==================================
# PATIENT INFO
# ==================================

st.header("👤 Patient Information")

col1,col2,col3 = st.columns(3)

with col1:
    age = st.slider("Age",18,100,40)
    gender = st.selectbox("Gender",["Male","Female"])

with col2:
    family_history = st.selectbox(
        "Family History",
        ["No","Yes"]
    )

    stress = st.slider(
        "Stress Level",
        0,10,5
    )

with col3:
    sleep = st.slider(
        "Sleep Hours",
        0,12,7
    )

    water = st.slider(
        "Water Intake (L)",
        0.0,5.0,2.5
    )

# ==================================
# MEDICAL CONDITIONS
# ==================================

st.header("🩺 Medical Conditions")

c1,c2,c3 = st.columns(3)

with c1:
    high_bp = st.checkbox("High Blood Pressure")
    diabetes = st.checkbox("Diabetes")

with c2:
    high_chol = st.checkbox("High Cholesterol")
    smoking = st.checkbox("Smoking")

with c3:
    obesity = st.checkbox("Obesity")
    sedentary = st.checkbox("Sedentary Lifestyle")

# ==================================
# SYMPTOMS
# ==================================

st.header("⚠ Symptom Tracker")

s1,s2,s3,s4 = st.columns(4)

with s1:
    chest_pain = st.checkbox("Chest Pain")
    fatigue = st.checkbox("Fatigue")

with s2:
    breath = st.checkbox("Shortness Of Breath")
    dizziness = st.checkbox("Dizziness")

with s3:
    palpitations = st.checkbox("Palpitations")
    swelling = st.checkbox("Swelling")

with s4:
    arm_pain = st.checkbox("Pain Arms/Jaw/Back")
    nausea = st.checkbox("Cold Sweats/Nausea")

# ==================================
# LIFESTYLE
# ==================================

st.header("🏃 Lifestyle Tracker")

steps = st.slider(
    "Daily Steps",
    0,20000,5000
)

exercise = st.slider(
    "Exercise Hours Per Week",
    0,20,5
)

# ==================================
# PREDICT
# ==================================

if st.button("🔍 Predict Heart Risk"):

    risk = 0

    risk += age/10

    risk += 10 if high_bp else 0
    risk += 10 if high_chol else 0
    risk += 10 if diabetes else 0
    risk += 10 if smoking else 0
    risk += 10 if obesity else 0
    risk += 5 if sedentary else 0
    risk += 5 if family_history=="Yes" else 0

    symptoms = [
        chest_pain,
        fatigue,
        breath,
        dizziness,
        palpitations,
        swelling,
        arm_pain,
        nausea
    ]

    risk += sum(symptoms)*5

    risk = min(100,risk)

    health_score = 100-risk

    # =============================
    # DASHBOARD
    # =============================

    st.header("📊 Prediction Dashboard")

    col1,col2 = st.columns(2)

    with col1:

        st.metric(
            "Heart Risk %",
            f"{risk:.1f}%"
        )

        st.progress(risk/100)

    with col2:

        st.metric(
            "Health Score",
            f"{health_score:.1f}%"
        )

        st.progress(health_score/100)

    # =============================
    # RISK LEVEL
    # =============================

    if risk < 25:
        st.success("✅ LOW RISK")

    elif risk < 50:
        st.info("🟡 MODERATE RISK")

    elif risk < 75:
        st.warning("🟠 HIGH RISK")

    else:
        st.error("🔴 VERY HIGH RISK")

    # =============================
    # EMERGENCY ALERT
    # =============================

    if chest_pain and arm_pain and nausea:
        st.error(
            "🚨 EMERGENCY ALERT: Seek Immediate Medical Attention"
        )

    # =============================
    # FOOD RECOMMENDATIONS
    # =============================

    st.header("🥗 Diet Recommendations")

    left,right = st.columns(2)

    with left:

        st.success("""
### ✅ Recommended Foods

• Oats

• Fish

• Fruits

• Vegetables

• Nuts

• Whole Grains

• Olive Oil

• Green Tea

• Avocado
""")

    with right:

        st.error("""
### ❌ Foods To Avoid

• Fried Foods

• Fast Foods

• Sugary Drinks

• Processed Meat

• Excess Salt

• Bakery Products

• Chips

• Soft Drinks

• Ice Cream
""")

    # =============================
    # EXERCISE PLAN
    # =============================

    st.header("🏋 Exercise Plan")

    if risk < 25:

        st.success("""
• Walk 20 mins daily

• Cycling

• Light jogging

• Yoga
""")

    elif risk < 50:

        st.info("""
• Walk 30 mins daily

• Cycling 3x/week

• Yoga

• Stretching
""")

    elif risk < 75:

        st.warning("""
• Walk 45 mins daily

• Weight reduction plan

• Supervised exercise

• Cardio workouts
""")

    else:

        st.error("""
• Consult Cardiologist

• Avoid heavy exercise

• Medical supervision required
""")

    # =============================
    # PERSONALIZED TIPS
    # =============================

    st.header("💡 Personalized Health Suggestions")

    if smoking:
        st.warning("🚭 Quit Smoking")

    if obesity:
        st.warning("⚖ Weight Reduction Recommended")

    if diabetes:
        st.warning("🩸 Monitor Blood Sugar")

    if high_bp:
        st.warning("💓 Monitor Blood Pressure")

    if stress > 7:
        st.warning("🧘 Practice Stress Management")

    if sleep < 6:
        st.warning("😴 Improve Sleep Quality")

    if water < 2:
        st.warning("💧 Increase Water Intake")

    # =============================
    # LIFESTYLE SCORE
    # =============================

    st.header("🌟 Lifestyle Score")

    lifestyle = 50

    lifestyle += min(steps/500,20)
    lifestyle += exercise*2

    lifestyle = min(100,lifestyle)

    st.metric(
        "Lifestyle Score",
        f"{lifestyle:.1f}/100"
    )

    st.progress(lifestyle/100)

    # =============================
    # FINAL MESSAGE
    # =============================

    st.balloons()

    st.success(
        "Analysis Completed Successfully"
    )