import streamlit as st
import pandas as pd

# -------------------------------
# Load Dataset
# -------------------------------
df = pd.read_csv("tr18.csv")

st.set_page_config(page_title="Train Axle Safety System", layout="centered")
st.title("🚆 Train Axle Temperature → Speed & Safety System")

# -------------------------------
# User Input
# -------------------------------
left_temp = st.number_input("Left Axle Temperature (°C)", 0.0, 150.0, 68.11)
right_temp = st.number_input("Right Axle Temperature (°C)", 0.0, 150.0, 63.32)

# -------------------------------
# BUTTON
# -------------------------------
if st.button("🔍 Predict Safety & Speed"):

    # -------------------------------
    # Calculations
    # -------------------------------
    avg_temp = (left_temp + right_temp) / 2
    temp_diff = abs(left_temp - right_temp)

    st.subheader("📊 Calculated Parameters")
    st.write(f"**Average Temperature:** {avg_temp:.2f} °C")
    st.write(f"**Temperature Difference:** {temp_diff:.2f} °C")

    # -------------------------------
    # Find Matching Row
    # -------------------------------
    matched_row = df[
        (df['left_temp'] == left_temp) &
        (df['right_temp'] == right_temp)
    ]

    if not matched_row.empty:
        actual_speed = matched_row.iloc[0]['speed']
        status = matched_row.iloc[0]['status']

        st.subheader("🚦 Actual Train Data (from Dataset)")
        st.write(f"🚆 **Actual Speed:** {actual_speed} km/h")
        st.write(f"📌 **Dataset Status:** {status}")

    else:
        actual_speed = None
        st.warning("⚠️ Exact data not found in dataset. Showing recommendation only.")

    # -------------------------------
    # Risk & Recommendation Logic
    # -------------------------------
    if avg_temp < 55:
        risk = "🟢 SAFE"
        rec_speed = "70–90 km/h"
        action = "✅ RUN TRAIN"

    elif avg_temp < 65:
        risk = "🟡 WARNING"
        rec_speed = "40–60 km/h"
        action = "⚠️ SLOW DOWN"

    elif avg_temp < 75:
        risk = "🟠 CRITICAL"
        rec_speed = "20–30 km/h"
        action = "🚨 REDUCE SPEED IMMEDIATELY"

    else:
        risk = "🔴 EXTREME"
        rec_speed = "0 km/h"
        action = "🛑 STOP TRAIN"

    # -------------------------------
    # Final Output
    # -------------------------------
    st.subheader("🛡️ Safety Recommendation")
    st.write(f"**Risk Level:** {risk}")
    st.write(f"**Recommended Speed:** {rec_speed}")
    st.write(f"**Action:** {action}")

    if actual_speed is not None and avg_temp >= 65:
        st.error(
            f"⚠️ Train is running at {actual_speed} km/h, "
            f"which is UNSAFE for current axle temperature!"
        )

    st.info(
        "ℹ️ As axle temperature increases, friction and bearing failure risk increases. "
        "To avoid derailment, train speed must be reduced or stopped."
    )
