import streamlit as st
import pandas as pd
import joblib
import sqlite3
from datetime import datetime
import os

st.set_page_config(page_title="CardioCare AI", page_icon="❤️", layout="wide")

# ---------- Database Setup (SQLite) ----------
DB_PATH = "history.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            age INTEGER,
            sex TEXT,
            bp INTEGER,
            cholesterol INTEGER,
            max_hr INTEGER,
            risk_label TEXT,
            risk_prob REAL
        )
    """)
    conn.commit()
    conn.close()

def save_prediction(age, sex, bp, chol, max_hr, risk_label, risk_prob):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "INSERT INTO predictions (timestamp, age, sex, bp, cholesterol, max_hr, risk_label, risk_prob) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (datetime.now().strftime("%Y-%m-%d %H:%M"), age, sex, bp, chol, max_hr, risk_label, risk_prob)
    )
    conn.commit()
    conn.close()

def load_history():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT timestamp, age, sex, bp, cholesterol, max_hr, risk_label, risk_prob FROM predictions ORDER BY id DESC",
        conn
    )
    conn.close()
    return df

init_db()

# ---------- Load Model Artifacts ----------
@st.cache_resource
def load_artifacts():
    model = joblib.load("LogisticRegression_heart.pkl")
    scaler = joblib.load("scaler.pkl")
    expected_columns = joblib.load("columns.pkl")
    return model, scaler, expected_columns

model, scaler, expected_columns = load_artifacts()

# ---------- Crash-Proof Gemini Helper ----------
def ask_gemini(prompt):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        try:
            api_key = st.secrets.get("GEMINI_API_KEY")
        except Exception:
            api_key = None

    if not api_key:
        return "Gemini API key not configured. Add `GEMINI_API_KEY` in `.streamlit/secrets.toml` (local) or Streamlit Cloud Secrets."

    try:
        from google import genai
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-3.5-flash",
            contents=(
                "You are CardioCare AI, a supportive educational assistant. "
                "Explain clearly in simple language without giving a medical diagnosis. "
                "Always remind users to consult a doctor for medical advice.\n\n"
                f"User query: {prompt}"
            ),
        )
        return response.text
    except Exception as e:
        return f"Could not reach Gemini API: {e}"

# ---------- UI Layout ----------
st.title("❤️ CardioCare AI — Heart Health Risk Platform")
st.caption("Educational screening tool built by Arya | Not a substitute for professional medical diagnosis.")

tab1, tab2, tab3 = st.tabs(["🩺 Risk Assessment", "📊 Prediction History", "🤖 AI Health Assistant"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        age = st.slider("Age", 18, 100, 40)
        sex = st.selectbox("Sex", ["M", "F"])
        chest_pain = st.selectbox("Chest Pain Type", ["ATA", "NAP", "TA", "ASY"])
        resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)
        cholesterol = st.number_input("Cholesterol (mg/dL)", 100, 600, 200)
        fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dL", [0, 1])

    with col2:
        resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
        max_hr = st.slider("Max Heart Rate", 60, 220, 150)
        exercise_angina = st.selectbox("Exercise-Induced Angina", ["Y", "N"])
        oldpeak = st.slider("Oldpeak (ST Depression)", 0.0, 6.0, 1.0)
        st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

    if st.button("Predict Heart Risk", type="primary", use_container_width=True):
        raw_input = {
            "Age": age,
            "RestingBP": resting_bp,
            "Cholesterol": cholesterol,
            "FastingBS": fasting_bs,
            "MaxHR": max_hr,
            "Oldpeak": oldpeak,
            f"Sex_{sex}": 1,
            f"ChestPainType_{chest_pain}": 1,
            f"RestingECG_{resting_ecg}": 1,
            f"ExerciseAngina_{exercise_angina}": 1,
            f"ST_Slope_{st_slope}": 1,
        }

        input_df = pd.DataFrame([raw_input])
        for col in expected_columns:
            if col not in input_df.columns:
                input_df[col] = 0
        input_df = input_df[expected_columns]

        scaled_input = scaler.transform(input_df)
        prediction = int(model.predict(scaled_input)[0])
        risk_prob = float(model.predict_proba(scaled_input)[0][1]) * 100 if hasattr(model, "predict_proba") else 0.0
        risk_label = "High Risk" if prediction == 1 else "Low Risk"

        save_prediction(age, sex, resting_bp, cholesterol, max_hr, risk_label, round(risk_prob, 1))

        st.divider()
        m1, m2 = st.columns(2)
        with m1:
            if prediction == 1:
                st.error("⚠️ High Risk of Heart Disease")
            else:
                st.success("✅ Low Risk of Heart Disease")
        with m2:
            st.metric("Estimated Risk Probability", f"{risk_prob:.1f}%")
            st.progress(min(max(risk_prob / 100.0, 0.0), 1.0))

        st.info("Saved to Prediction History. This tool is for educational purposes only — consult a qualified doctor for medical advice.")

        with st.spinner("Generating simple AI explanation..."):
            exp = ask_gemini(
                f"A {age}-year-old ({sex}) has BP {resting_bp} mm Hg, cholesterol {cholesterol} mg/dL, "
                f"max HR {max_hr}, oldpeak {oldpeak}. The Logistic Regression screening model predicted {risk_label} "
                f"({risk_prob:.1f}% probability). Briefly explain what these numbers mean in simple words."
            )
            st.markdown("### 🤖 AI Explanation")
            st.write(exp)

with tab2:
    st.subheader("Saved Assessments (SQLite)")
    hist_df = load_history()
    if hist_df.empty:
        st.info("No predictions yet. Run an assessment in the first tab to see history here.")
    else:
        st.dataframe(hist_df, use_container_width=True)
        st.line_chart(hist_df.set_index("timestamp")["risk_prob"])
        csv = hist_df.to_csv(index=False).encode("utf-8")
        st.download_button("Download History CSV", csv, "cardiocare_history.csv", "text/csv")

with tab3:
    st.subheader("Ask CardioCare AI")
    user_q = st.text_input("Ask any general heart-health question (e.g., What is Oldpeak or resting BP?):")
    if st.button("Ask AI"):
        if user_q.strip():
            with st.spinner("Thinking..."):
                st.write(ask_gemini(user_q))
        else:
            st.warning("Please enter a question first.")
