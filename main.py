import streamlit as st
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Diabetes Risk Predictor",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Background */
.stApp { background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%); }

/* Sidebar */
[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.05);
    backdrop-filter: blur(10px);
    border-right: 1px solid rgba(255,255,255,0.1);
}
[data-testid="stSidebar"] * { color: #e0e0e0 !important; }

/* Cards */
.metric-card {
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 16px;
    padding: 20px 24px;
    backdrop-filter: blur(10px);
    text-align: center;
    transition: transform 0.2s;
}
.metric-card:hover { transform: translateY(-3px); }

.result-card-safe {
    background: linear-gradient(135deg, rgba(6,214,160,0.15), rgba(6,214,160,0.05));
    border: 2px solid rgba(6,214,160,0.5);
    border-radius: 20px;
    padding: 32px;
    text-align: center;
    backdrop-filter: blur(10px);
}
.result-card-risk {
    background: linear-gradient(135deg, rgba(255,99,132,0.15), rgba(255,99,132,0.05));
    border: 2px solid rgba(255,99,132,0.5);
    border-radius: 20px;
    padding: 32px;
    text-align: center;
    backdrop-filter: blur(10px);
}

.big-label {
    font-size: 13px;
    font-weight: 500;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: rgba(255,255,255,0.5);
    margin-bottom: 6px;
}
.big-result {
    font-size: 42px;
    font-weight: 700;
    margin: 8px 0;
}
.safe-color  { color: #06d6a0; }
.risk-color  { color: #ff6384; }
.white-text  { color: #ffffff; }
.muted-text  { color: rgba(255,255,255,0.55); font-size: 14px; }

h1, h2, h3 { color: #ffffff !important; }
p, li { color: #c9c9d4; }

/* Slider / input override */
.stSlider > div { color: #ffffff; }
label { color: #c9c9d4 !important; }

/* Button */
.stButton > button {
    width: 100%;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 14px 28px;
    font-size: 16px;
    font-weight: 600;
    letter-spacing: 0.5px;
    cursor: pointer;
    transition: opacity 0.2s, transform 0.2s;
    margin-top: 12px;
}
.stButton > button:hover { opacity: 0.88; transform: translateY(-2px); }
</style>
""", unsafe_allow_html=True)


# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load("naive_model.pkl")   # place the .pkl next to app.py

model = load_model()


# ── Sidebar – feature inputs ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🩺 Patient Data")
    st.markdown("<p class='muted-text'>Adjust the sliders to enter patient health metrics.</p>", unsafe_allow_html=True)
    st.markdown("---")

    pregnancies = st.slider("🤰 Pregnancies", 0, 17, 1)
    glucose     = st.slider("🍬 Glucose (mg/dL)", 0, 200, 110)
    blood_pressure = st.slider("💉 Blood Pressure (mm Hg)", 0, 122, 72)
    skin_thickness = st.slider("📏 Skin Thickness (mm)", 0, 99, 20)
    insulin     = st.slider("💊 Insulin (μU/mL)", 0, 846, 79)
    bmi         = st.slider("⚖️  BMI", 0.0, 67.1, 31.4, step=0.1)
    dpf         = st.slider("🧬 Diabetes Pedigree Function", 0.08, 2.42, 0.47, step=0.01)
    age         = st.slider("🎂 Age", 21, 81, 33)

    st.markdown("---")
    predict_btn = st.button("🔍  Predict Now")


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("<h1 style='text-align:center;font-size:38px;margin-bottom:4px;'>🩺 Diabetes Risk Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;color:rgba(255,255,255,0.5);font-size:15px;margin-bottom:36px;'>Powered by Gaussian Naïve Bayes · Pima Indians Dataset</p>", unsafe_allow_html=True)


# ── Top stat cards ────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
cards = [
    ("🧠", "Algorithm", "Gaussian NB"),
    ("📊", "Training Samples", "614"),
    ("🎯", "Features", "8"),
    ("🏷️", "Classes", "Diabetic / Non-Diabetic"),
]
for col, (icon, label, val) in zip([c1, c2, c3, c4], cards):
    col.markdown(f"""
    <div class="metric-card">
        <div style="font-size:28px">{icon}</div>
        <div class="big-label">{label}</div>
        <div style="color:#fff;font-weight:600;font-size:17px">{val}</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# ── Main content ──────────────────────────────────────────────────────────────
left, right = st.columns([1, 1], gap="large")

# ── Left: Radar chart ─────────────────────────────────────────────────────────
with left:
    st.markdown("### 📡 Health Profile Radar")
    feature_names = ["Pregnancies","Glucose","BloodPressure","SkinThickness",
                     "Insulin","BMI","DPF","Age"]
    raw_values    = [pregnancies, glucose, blood_pressure, skin_thickness,
                     insulin, bmi, dpf, age]
    # Normalise 0-1 against typical max values for visual clarity
    maxes = [17, 200, 122, 99, 846, 67.1, 2.42, 81]
    norm  = [min(v/m, 1.0) for v, m in zip(raw_values, maxes)]

    fig_radar = go.Figure(go.Scatterpolar(
        r    = norm + [norm[0]],
        theta= feature_names + [feature_names[0]],
        fill = "toself",
        fillcolor="rgba(102,126,234,0.25)",
        line = dict(color="#667eea", width=2.5),
        hovertemplate="<b>%{theta}</b><br>Normalised: %{r:.2f}<extra></extra>",
    ))
    fig_radar.update_layout(
        polar=dict(
            bgcolor="rgba(255,255,255,0.03)",
            radialaxis=dict(visible=True, range=[0,1], gridcolor="rgba(255,255,255,0.1)", tickfont=dict(color="rgba(255,255,255,0.4)", size=10)),
            angularaxis=dict(gridcolor="rgba(255,255,255,0.1)", tickfont=dict(color="#c9c9d4", size=12)),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor ="rgba(0,0,0,0)",
        margin=dict(t=20, b=20, l=30, r=30),
        height=350,
    )
    st.plotly_chart(fig_radar, use_container_width=True)


# ── Right: Prediction result ──────────────────────────────────────────────────
with right:
    st.markdown("### 🎯 Prediction Result")

    if predict_btn:
        features = np.array([[pregnancies, glucose, blood_pressure,
                               skin_thickness, insulin, bmi, dpf, age]])
        pred      = model.predict(features)[0]
        proba     = model.predict_proba(features)[0]
        prob_risk = proba[1] * 100
        prob_safe = proba[0] * 100

        if pred == 1:
            st.markdown(f"""
            <div class="result-card-risk">
                <div class="big-label">Prediction</div>
                <div class="big-result risk-color">⚠️ High Risk</div>
                <div style="color:#ff6384;font-size:18px;font-weight:600;">{prob_risk:.1f}% probability of diabetes</div>
                <div class="muted-text" style="margin-top:10px;">Consult a healthcare professional for a complete evaluation.</div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-card-safe">
                <div class="big-label">Prediction</div>
                <div class="big-result safe-color">✅ Low Risk</div>
                <div style="color:#06d6a0;font-size:18px;font-weight:600;">{prob_safe:.1f}% probability of no diabetes</div>
                <div class="muted-text" style="margin-top:10px;">Maintain a healthy lifestyle and schedule regular check-ups.</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Probability gauge
        fig_gauge = go.Figure(go.Indicator(
            mode  = "gauge+number+delta",
            value = prob_risk,
            title = {"text": "Diabetes Risk Score", "font": {"size": 15, "color": "#ffffff"}},
            number= {"suffix": "%", "font": {"size": 36, "color": "#ffffff"}},
            gauge = {
                "axis"     : {"range": [0, 100], "tickcolor": "rgba(255,255,255,0.4)", "tickfont": {"color": "#aaa"}},
                "bar"      : {"color": "#ff6384" if pred == 1 else "#06d6a0", "thickness": 0.3},
                "bgcolor"  : "rgba(255,255,255,0.04)",
                "bordercolor": "rgba(255,255,255,0.1)",
                "steps"    : [
                    {"range": [0,  40], "color": "rgba(6,214,160,0.15)"},
                    {"range": [40, 70], "color": "rgba(255,193,7,0.12)"},
                    {"range": [70,100], "color": "rgba(255,99,132,0.15)"},
                ],
                "threshold": {"line": {"color": "white", "width": 3}, "thickness": 0.8, "value": prob_risk},
            },
        ))
        fig_gauge.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font={"color": "#ffffff"},
            height=240,
            margin=dict(t=30, b=10, l=20, r=20),
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

    else:
        st.markdown("""
        <div style="background:rgba(255,255,255,0.05);border:1px dashed rgba(255,255,255,0.2);border-radius:16px;padding:60px 20px;text-align:center;">
            <div style="font-size:52px;">👈</div>
            <div style="color:rgba(255,255,255,0.6);font-size:16px;margin-top:12px;">
                Adjust the sliders in the sidebar<br>and hit <b>Predict Now</b> to see your result.
            </div>
        </div>""", unsafe_allow_html=True)


# ── Feature importance bar chart ──────────────────────────────────────────────
st.markdown("---")
st.markdown("### 📊 Feature Contribution to Risk (Variance-based)")

# Use per-class variance as a proxy for feature importance in GNB
var_importance = model.var_[1]  # variance in diabetic class
feat_df = pd.DataFrame({
    "Feature": ["Pregnancies","Glucose","Blood Pressure","Skin Thickness",
                 "Insulin","BMI","DPF","Age"],
    "Importance": var_importance / var_importance.sum() * 100,
}).sort_values("Importance", ascending=True)

fig_bar = px.bar(
    feat_df, x="Importance", y="Feature", orientation="h",
    text=feat_df["Importance"].map(lambda v: f"{v:.1f}%"),
    color="Importance",
    color_continuous_scale=["#302b63", "#667eea", "#764ba2"],
)
fig_bar.update_traces(textposition="outside", textfont_color="#ffffff")
fig_bar.update_layout(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor ="rgba(0,0,0,0)",
    font={"color": "#c9c9d4"},
    xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.07)", title="Relative Importance (%)"),
    yaxis=dict(showgrid=False),
    coloraxis_showscale=False,
    height=340,
    margin=dict(t=10, b=10, l=10, r=60),
)
st.plotly_chart(fig_bar, use_container_width=True)


# ── Input summary table ───────────────────────────────────────────────────────
st.markdown("### 🗂️ Current Input Summary")
summary_df = pd.DataFrame({
    "Feature": ["Pregnancies","Glucose","Blood Pressure","Skin Thickness",
                 "Insulin","BMI","Diabetes Pedigree Fn","Age"],
    "Value"  : [pregnancies, glucose, blood_pressure, skin_thickness,
                 insulin, f"{bmi:.1f}", f"{dpf:.2f}", age],
    "Unit"   : ["count","mg/dL","mm Hg","mm","μU/mL","kg/m²","index","years"],
})
st.dataframe(
    summary_df,
    hide_index=True,
    use_container_width=True,
    column_config={
        "Feature": st.column_config.TextColumn("🔬 Feature"),
        "Value"  : st.column_config.TextColumn("📌 Value"),
        "Unit"   : st.column_config.TextColumn("📐 Unit"),
    },
)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown("""
<p style='text-align:center;color:rgba(255,255,255,0.25);font-size:12px;'>
⚕️ This tool is for educational purposes only and does not constitute medical advice.
Always consult a qualified healthcare professional.
</p>""", unsafe_allow_html=True)