import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="CKD Diagnostic System",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CSS — Clean White Clinical Theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Libre+Baskerville:wght@400;700&family=Outfit:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

/* Remove black Streamlit header bar */
[data-testid="stHeader"],
header[data-testid="stHeader"],
.stApp > header,
#stDecoration,
[data-testid="stToolbar"],
[data-testid="stAppToolbar"],
.stAppDeployButton { display: none !important; height: 0 !important; min-height: 0 !important; }

html, body,
[data-testid="stAppViewContainer"],
[data-testid="stAppViewContainer"] > .main {
    background: #f8f9fb !important;
    color: #0f1c30 !important;
    font-family: 'Outfit', sans-serif !important;
    font-weight: 500 !important;
}

/* ── Main content area ──────────────────── */
.main .block-container {
    padding: 1.5rem 1.8rem 2rem 1.8rem !important;
    max-width: 100% !important;
}

/* ── Sidebar ──────────────────────────── */
[data-testid="stSidebar"] {
    background: #ffffff !important;
    border-right: 2px solid #e8edf5 !important;
    box-shadow: 2px 0 12px rgba(0,0,0,0.06) !important;
}
[data-testid="stSidebar"] > div { padding: 0 !important; }
[data-testid="stSidebar"] * { font-family: 'Outfit', sans-serif !important; }

/* ── Inputs ───────────────────────────── */
[data-testid="stNumberInput"] input {
    background: #f0f4ff !important;
    border: 1.5px solid #c8d4f0 !important;
    border-radius: 8px !important;
    color: #1a2332 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.95rem !important;
    font-weight: 600 !important;
    color: #0f1c30 !important;
}
[data-testid="stNumberInput"] input:focus {
    border-color: #2563eb !important;
    box-shadow: 0 0 0 3px rgba(37,99,235,0.12) !important;
}
[data-testid="stNumberInput"] button {
    background: #e8edf8 !important;
    border-color: #c8d4f0 !important;
    color: #4a6080 !important;
}
[data-testid="stNumberInput"] button:hover { background: #d0daee !important; }

/* ── Button ───────────────────────────── */
[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #1d4ed8, #0891b2) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Outfit', sans-serif !important;
    font-size: 1rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.04em !important;
    padding: 0.75rem 2rem !important;
    box-shadow: 0 4px 16px rgba(29,78,216,0.3) !important;
    transition: all 0.2s !important;
}
[data-testid="stButton"] > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 24px rgba(29,78,216,0.4) !important;
}

/* ── Alerts ───────────────────────────── */
[data-testid="stAlert"] {
    border-radius: 10px !important;
    font-family: 'Outfit', sans-serif !important;
    font-size: 0.88rem !important;
}

/* ── HR ───────────────────────────────── */
hr { border-color: #e0e6f0 !important; margin: 1.2rem 0 !important; }

/* ── Scrollbar ────────────────────────── */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: #f0f4ff; }
::-webkit-scrollbar-thumb { background: #c8d4f0; border-radius: 3px; }

/* ══════════════════════════════════════
   CUSTOM COMPONENT CLASSES
══════════════════════════════════════ */

/* Page header */
.page-hdr {
    background: linear-gradient(135deg, #1e3a5f 0%, #0c6e8a 100%);
    border-radius: 16px;
    padding: 1.4rem 2rem;
    margin-bottom: 1.4rem;
    display: flex;
    align-items: center;
    gap: 1.2rem;
    box-shadow: 0 4px 20px rgba(30,58,95,0.18);
}
.page-hdr-icon { font-size: 2.2rem; }
.page-hdr-title {
    font-family: 'Libre Baskerville', serif;
    font-size: 1.55rem;
    font-weight: 700;
    color: #ffffff;
    line-height: 1.2;
}
.page-hdr-sub {
    font-size: 0.78rem;
    color: #a0c8e0;
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-top: 0.3rem;
}

/* Sidebar guide panel */
.guide-header {
    background: linear-gradient(135deg, #1e3a5f, #0c6e8a);
    padding: 1.2rem 1rem;
    text-align: center;
}
.guide-header-title {
    font-family: 'Libre Baskerville', serif;
    font-size: 1rem;
    font-weight: 700;
    color: #fff;
}
.guide-header-sub {
    font-size: 0.68rem;
    color: #a0c8e0;
    font-family: 'JetBrains Mono', monospace;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 0.2rem;
}
.guide-body { padding: 0.8rem 0.9rem; }
.guide-item {
    background: #fff;
    border: 1px solid #e8edf5;
    border-radius: 10px;
    padding: 0.7rem 0.9rem;
    margin-bottom: 0.6rem;
    border-left: 3px solid #2563eb;
}
.guide-feat {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    font-weight: 700;
    color: #1d4ed8;
    letter-spacing: 0.04em;
}
.guide-range {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    font-weight: 500;
    color: #2a3d58;
    margin-top: 0.2rem;
}
.guide-norm {
    font-size: 0.68rem;
    color: #059669;
    margin-top: 0.15rem;
    font-weight: 500;
}
.guide-tip {
    font-size: 0.7rem;
    color: #374151;
    margin-top: 0.2rem;
    line-height: 1.4;
    font-style: italic;
}

/* Section label */
.sec-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    font-weight: 600;
    color: #3a4f6e;
    padding-bottom: 0.4rem;
    border-bottom: 1px solid #e0e6f0;
    margin-bottom: 0.9rem;
}

/* Input card */
.inp-card {
    background: #fff;
    border: 1px solid #e0e8f8;
    border-radius: 12px;
    padding: 1rem 1.1rem 0.7rem 1.1rem;
    box-shadow: 0 2px 8px rgba(30,58,95,0.06);
}
.inp-card-title {
    font-size: 0.82rem;
    font-weight: 700;
    color: #1a3faa;
    margin-bottom: 0.1rem;
    font-family: 'Outfit', sans-serif;
}
.inp-card-unit {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.66rem;
    font-weight: 500;
    color: #374151;
    margin-bottom: 0.4rem;
}
.inp-card-range {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    font-weight: 500;
    color: #4a6080;
    margin-top: 0.2rem;
}

/* Result block */
.verdict-ckd {
    background: linear-gradient(135deg, #fff1f1, #ffe4e4);
    border: 2px solid #fca5a5;
    border-radius: 16px;
    padding: 1.4rem 1.8rem;
    text-align: center;
}
.verdict-clear {
    background: linear-gradient(135deg, #f0fff8, #dcfce7);
    border: 2px solid #6ee7b7;
    border-radius: 16px;
    padding: 1.4rem 1.8rem;
    text-align: center;
}
.verdict-title {
    font-family: 'Libre Baskerville', serif;
    font-size: 1.5rem;
    font-weight: 700;
    margin-bottom: 0.3rem;
}
.verdict-sub { font-size: 0.86rem; font-weight: 500; color: #1f2937; }

.ml-card {
    background: #fff;
    border: 1px solid #e0e8f8;
    border-radius: 14px;
    padding: 1.1rem;
    text-align: center;
    box-shadow: 0 2px 8px rgba(30,58,95,0.07);
}
.ml-num {
    font-family: 'Libre Baskerville', serif;
    font-size: 2.6rem;
    font-weight: 700;
    background: linear-gradient(135deg,#1d4ed8,#0891b2);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text;
}
.ml-lbl {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.66rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #2e4a72;
    margin-top: 0.3rem;
}

.score-card {
    background: #fff;
    border: 1px solid #e0e8f8;
    border-radius: 14px;
    padding: 1.1rem;
    box-shadow: 0 2px 8px rgba(30,58,95,0.07);
}
.score-num {
    font-family: 'Libre Baskerville', serif;
    font-size: 2rem;
    font-weight: 700;
    color: #1a2332;
}
.score-bar-track {
    height: 7px; background: #e8edf8;
    border-radius: 4px; overflow: hidden; margin: 0.5rem 0;
}
.risk-badge {
    display: inline-block;
    padding: 0.3rem 1rem;
    border-radius: 100px;
    font-size: 0.75rem;
    font-weight: 600;
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}

/* GFR stage strip */
.stage-strip {
    border-radius: 12px;
    padding: 1rem 1.3rem;
    margin-bottom: 0.8rem;
    border-left: 5px solid;
}
.stage-label-sm {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.62rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    opacity: 0.6;
}
.stage-name {
    font-family: 'Libre Baskerville', serif;
    font-size: 1.2rem;
    font-weight: 700;
}

/* Finding row */
.find-row {
    display: flex; align-items: flex-start; gap: 10px;
    padding: 0.65rem 0.9rem;
    border-radius: 9px;
    margin-bottom: 0.45rem;
    font-size: 0.87rem;
    font-weight: 600;
    line-height: 1.5;
    font-family: 'Outfit', sans-serif;
}
.find-crit { background:#fff5f5; border-left:3px solid #ef4444; color:#7f1d1d; }
.find-warn { background:#fffbeb; border-left:3px solid #f59e0b; color:#78350f; }
.find-info { background:#eff6ff; border-left:3px solid #3b82f6; color:#1e3a8a; }
.find-ok   { background:#f0fdf4; border-left:3px solid #22c55e; color:#14532d; }

/* Recommendation card */
.rec-card {
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin-top: 0.6rem;
    font-size: 0.88rem;
    font-weight: 500;
    line-height: 1.6;
    font-family: 'Outfit', sans-serif;
}
.rec-title {
    font-family: 'Outfit', sans-serif;
    font-size: 0.95rem;
    font-weight: 800;
    margin-bottom: 0.35rem;
    color: inherit;
}
.rec-urgent  { background:#fff5f5; border:1px solid #fca5a5; color:#7f1d1d; }
.rec-high    { background:#fffbeb; border:1px solid #fcd34d; color:#78350f; }
.rec-mod     { background:#eff6ff; border:1px solid #93c5fd; color:#1e3a8a; }
.rec-low     { background:#f0fdf4; border:1px solid #86efac; color:#14532d; }

/* Diet section */
.diet-card {
    background: #fff;
    border: 1px solid #e0e8f8;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.7rem;
    box-shadow: 0 2px 6px rgba(30,58,95,0.05);
}
.diet-title {
    font-family: 'Outfit', sans-serif;
    font-size: 0.94rem;
    font-weight: 800;
    margin-bottom: 0.5rem;
    display: flex;
    align-items: center;
    gap: 7px;
}
.diet-item {
    font-size: 0.83rem;
    font-weight: 500;
    color: #1f2937;
    padding: 0.25rem 0;
    padding-left: 1rem;
    position: relative;
    line-height: 1.5;
}
.diet-item::before {
    content: '→';
    position: absolute;
    left: 0;
    color: #2563eb;
    font-size: 0.75rem;
}
.diet-avoid-item::before { color: #ef4444; }

/* Precaution card */
.prec-card {
    background: #fef9ff;
    border: 1px solid #e9d5ff;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.6rem;
}
.prec-title {
    font-family: 'Outfit', sans-serif;
    font-weight: 800;
    font-size: 0.92rem;
    color: #5b17a8;
    margin-bottom: 0.4rem;
}
.prec-item {
    font-size: 0.83rem;
    font-weight: 500;
    color: #1f2937;
    padding: 0.22rem 0;
    padding-left: 1rem;
    position: relative;
    line-height: 1.5;
}
.prec-item::before {
    content: '•';
    position: absolute;
    left: 0.2rem;
    color: #9333ea;
}

/* Value bar */
.val-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.4rem 0;
    border-bottom: 1px solid #f0f4ff;
    font-size: 0.8rem;
}
.val-row:last-child { border-bottom: none; }
.val-feat { color: #1f3356; font-family: 'Outfit'; font-weight: 600; font-size: 0.83rem; }
.val-num  { font-family: 'JetBrains Mono', monospace; font-size: 0.86rem; font-weight: 600; color: #1535a8; }
.val-unit { font-size: 0.68rem; color: #9ba8c0; margin-left: 3px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# FEATURE METADATA
# ─────────────────────────────────────────────
FEATURES = {
    "FastingBloodSugar": {
        "label": "Fasting Blood Sugar", "unit": "mg/dL",
        "min": 70.0, "max": 200.0, "mean": 132.5,
        "normal": "70 – 100 mg/dL (fasting)",
        "tip": "Measure after 8–12 hrs of fasting. Values >126 indicate diabetes.",
        "critical_high": 126, "warn_high": 100, "warn_low": None,
    },
    "SerumCreatinine": {
        "label": "Serum Creatinine", "unit": "mg/dL",
        "min": 0.5, "max": 5.0, "mean": 2.75,
        "normal": "0.6 – 1.2 mg/dL (adult)",
        "tip": "Waste product filtered by kidneys. Elevated = reduced kidney function.",
        "critical_high": 2.0, "warn_high": 1.2, "warn_low": None,
    },
    "BUNLevels": {
        "label": "BUN Levels", "unit": "mg/dL",
        "min": 5.0, "max": 50.0, "mean": 27.6,
        "normal": "7 – 20 mg/dL",
        "tip": "Blood Urea Nitrogen — measures kidney filtering of urea from blood.",
        "critical_high": 40, "warn_high": 20, "warn_low": None,
    },
    "GFR": {
        "label": "GFR", "unit": "mL/min",
        "min": 15.0, "max": 120.0, "mean": 66.8,
        "normal": "≥90 mL/min (normal)",
        "tip": "Glomerular Filtration Rate — most important CKD staging marker.",
        "critical_high": None, "warn_high": None, "warn_low": 60,
    },
    "ProteinInUrine": {
        "label": "Protein in Urine", "unit": "g/day",
        "min": 0.0, "max": 5.0, "mean": 2.5,
        "normal": "<0.15 g/day",
        "tip": "Proteinuria indicates kidney damage. Values >0.3 are clinically significant.",
        "critical_high": 1.0, "warn_high": 0.3, "warn_low": None,
    },
    "MuscleCramps": {
        "label": "Muscle Cramps Score", "unit": "score (0–7)",
        "min": 0.0, "max": 7.0, "mean": 3.5,
        "normal": "Lower is better",
        "tip": "Rate frequency/severity of cramps. High scores suggest electrolyte imbalance.",
        "critical_high": None, "warn_high": 5.0, "warn_low": None,
    },
    "Itching": {
        "label": "Itching Score", "unit": "score (0–10)",
        "min": 0.0, "max": 10.0, "mean": 5.1,
        "normal": "Lower is better",
        "tip": "Uraemic pruritis: persistent itching from toxin buildup in CKD.",
        "critical_high": None, "warn_high": 7.0, "warn_low": None,
    },
}

# ─────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────
@st.cache_resource
def get_model():
    if os.path.exists("ckd_model.pkl") and os.path.exists("scaler.pkl"):
        m = joblib.load("ckd_model.pkl")
        s = joblib.load("scaler.pkl")
        return m, s, list(s.feature_names_in_)
    CSV = "Chronic_Kidney_Dsease_data.csv"
    if not os.path.exists(CSV):
        return None, None, None
    df = pd.read_csv(CSV)
    df.drop(columns=["PatientID","DoctorInCharge"], errors="ignore", inplace=True)
    X = df.drop("Diagnosis", axis=1); y = df["Diagnosis"]
    sel = SelectKBest(score_func=f_classif, k=7); sel.fit(X, y)
    feats = X.columns[sel.get_support()].tolist()
    scaler = StandardScaler()
    Xs = scaler.fit_transform(df[feats])
    model = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42)
    model.fit(Xs, y)
    joblib.dump(model, "ckd_model.pkl"); joblib.dump(scaler, "scaler.pkl")
    return model, scaler, feats

model, scaler, feature_names = get_model()

# ─────────────────────────────────────────────
# CLINICAL HELPERS
# ─────────────────────────────────────────────
def gfr_stage(v):
    if v >= 90:   return "Stage 1", "Normal kidney function",    "#059669", "#ecfdf5"
    elif v >= 60: return "Stage 2", "Mildly reduced",            "#65a30d", "#f7fee7"
    elif v >= 30: return "Stage 3", "Moderately reduced",        "#d97706", "#fffbeb"
    elif v >= 15: return "Stage 4", "Severely reduced",          "#dc2626", "#fff5f5"
    else:         return "Stage 5", "Kidney Failure",            "#7c3aed", "#faf5ff"

def clinical_score(inp):
    score = 0; flags = []
    g=inp["GFR"]; s=inp["SerumCreatinine"]; b=inp["BUNLevels"]
    p=inp["ProteinInUrine"]; f=inp["FastingBloodSugar"]
    mc=inp["MuscleCramps"]; it=inp["Itching"]
    if g<30:   score+=4; flags.append(("crit",f"GFR {g:.1f} mL/min — severely reduced kidney filtration (Stage 3–5)"))
    elif g<60: score+=3; flags.append(("warn",f"GFR {g:.1f} mL/min — moderately reduced kidney filtration"))
    elif g<90: score+=1; flags.append(("info",f"GFR {g:.1f} mL/min — mildly reduced (monitor closely)"))
    if s>2.0:  score+=3; flags.append(("crit",f"Serum Creatinine {s:.2f} mg/dL — significantly elevated (normal <1.2)"))
    elif s>1.2:score+=2; flags.append(("warn",f"Serum Creatinine {s:.2f} mg/dL — mildly elevated"))
    if p>1.0:  score+=3; flags.append(("crit",f"Protein in Urine {p:.2f} g/day — heavy proteinuria detected"))
    elif p>0.3:score+=2; flags.append(("warn",f"Protein in Urine {p:.2f} g/day — microalbuminuria present"))
    if b>40:   score+=3; flags.append(("crit",f"BUN {b:.1f} mg/dL — severe waste retention in blood"))
    elif b>20: score+=1; flags.append(("info",f"BUN {b:.1f} mg/dL — mildly elevated waste markers"))
    if f>126:  score+=2; flags.append(("warn",f"Fasting Blood Sugar {f:.1f} mg/dL — diabetic range (major CKD risk)"))
    elif f>100:score+=1; flags.append(("info",f"Fasting Blood Sugar {f:.1f} mg/dL — pre-diabetic range"))
    if mc>5:   score+=1; flags.append(("warn",f"Muscle Cramps score {mc:.1f} — possible electrolyte imbalance"))
    if it>7:   score+=1; flags.append(("warn",f"Itching score {it:.1f} — uraemic pruritis possible"))
    if not flags: flags.append(("ok","All key kidney parameters are within acceptable clinical range"))
    return score, flags

def risk_label(score):
    if score>=8:  return "Very High Risk","#dc2626","#fff5f5","#fca5a5"
    elif score>=5:return "High Risk","#d97706","#fffbeb","#fcd34d"
    elif score>=3:return "Moderate Risk","#2563eb","#eff6ff","#93c5fd"
    else:         return "Low Risk","#059669","#f0fdf4","#86efac"

def stage_precautions(stage_name, gfr):
    precs = {
        "Stage 1": [
            "Monitor blood pressure — keep below 130/80 mmHg",
            "Annual kidney function tests (GFR, creatinine, urine protein)",
            "Control blood sugar if diabetic — HbA1c below 7%",
            "Stay well hydrated — 2–3 litres of water daily",
            "Avoid nephrotoxic drugs (NSAIDs like ibuprofen, naproxen)",
            "Maintain healthy BMI and exercise regularly",
        ],
        "Stage 2": [
            "Bi-annual nephrology visits and kidney function monitoring",
            "Strict blood pressure control — target <130/80 mmHg",
            "Limit protein intake moderately — consult dietitian",
            "Avoid smoking and alcohol — both accelerate CKD progression",
            "Monitor for anaemia — check haemoglobin every 6 months",
            "Control phosphorus and potassium intake",
        ],
        "Stage 3": [
            "Regular nephrology consultations every 3–4 months",
            "Strict low-protein diet (0.6–0.8 g/kg/day)",
            "Phosphate binders may be needed — consult doctor",
            "Monitor calcium, phosphorus, PTH levels regularly",
            "Erythropoietin therapy if anaemia present",
            "Limit fluid intake as directed by your nephrologist",
            "Avoid herbal supplements — many are nephrotoxic",
        ],
        "Stage 4": [
            "Prepare for renal replacement therapy (dialysis or transplant)",
            "Monthly nephrology visits — closely monitor GFR decline",
            "Very strict fluid, potassium and phosphorus restrictions",
            "Low-protein diet strictly — 0.6 g/kg/day",
            "Manage complications: anaemia, bone disease, hypertension",
            "Discuss dialysis access creation (AV fistula) in advance",
            "Vaccinations: Hepatitis B, influenza, pneumococcal",
        ],
        "Stage 5": [
            "Initiate dialysis or evaluate for kidney transplant immediately",
            "Strict fluid restriction — as directed by nephrologist",
            "Renal diet: very low potassium, phosphorus, sodium",
            "Daily weight monitoring to detect fluid overload",
            "Manage uraemic symptoms: nausea, fatigue, itching",
            "Transplant evaluation and listing if eligible",
            "Palliative care consultation if dialysis not chosen",
        ],
    }
    return precs.get(stage_name.split("—")[0].strip(), precs["Stage 3"])

def feature_precautions(inp):
    precs = []
    if inp["GFR"] < 60:
        precs.append(("Low GFR", [
            "Avoid NSAIDs (ibuprofen, naproxen) — they reduce blood flow to kidneys",
            "Contrast dyes for CT scans need nephrologist clearance first",
            "Dose-adjust all medications through your doctor",
            "Monitor fluid output daily — report significant changes",
        ]))
    if inp["SerumCreatinine"] > 1.2:
        precs.append(("High Creatinine", [
            "Reduce red meat and high-protein foods in daily diet",
            "Increase water intake to help flush waste products",
            "Avoid intense exercise before creatinine blood tests",
            "Report any sudden swelling in feet or ankles immediately",
        ]))
    if inp["ProteinInUrine"] > 0.3:
        precs.append(("Proteinuria", [
            "ACE inhibitors or ARBs can reduce protein leakage — ask your doctor",
            "Strict blood pressure control protects kidney filtration",
            "Reduce sodium intake to <2g/day to lower protein loss",
            "Urine albumin-to-creatinine ratio test every 3 months",
        ]))
    if inp["BUNLevels"] > 20:
        precs.append(("Elevated BUN", [
            "Moderate protein restriction — 0.8 g/kg/day or less",
            "Stay well hydrated to help kidneys excrete urea",
            "Avoid high-protein supplements and protein shakes",
            "Monitor for signs of uraemia: fatigue, confusion, nausea",
        ]))
    if inp["FastingBloodSugar"] > 100:
        precs.append(("Blood Sugar", [
            "Follow a low glycaemic index diet — avoid refined sugars",
            "Regular moderate exercise — 30 min walk 5x per week",
            "Check blood sugar regularly and report spikes",
            "Metformin should be used cautiously in CKD — ask doctor",
        ]))
    if inp["MuscleCramps"] > 5:
        precs.append(("Muscle Cramps", [
            "Check potassium and calcium levels — imbalance causes cramps",
            "Gentle stretching and warm baths may relieve cramps",
            "Avoid banana and oranges if potassium is already high",
            "Report persistent or worsening cramps to your doctor",
        ]))
    if inp["Itching"] > 7:
        precs.append(("Skin Itching", [
            "Phosphate binders reduce uraemic pruritis — discuss with doctor",
            "Moisturise skin regularly with fragrance-free lotions",
            "Cool baths (not hot) reduce itching sensation",
            "Avoid wool/synthetic fabrics — wear soft cotton",
        ]))
    return precs

def diet_recommendations(inp, stage_name):
    stage_num = int(stage_name.split(" ")[1]) if stage_name[0]=="S" else 3
    avoid_high_k = inp["MuscleCramps"]>4 or stage_num>=3
    avoid_high_p = stage_num>=3
    low_protein  = stage_num>=3 or inp["SerumCreatinine"]>2.0
    diabetic     = inp["FastingBloodSugar"]>126

    eat = []
    avoid = []

    # Universal kidney-friendly foods
    eat += [
        "🫐 Blueberries & strawberries — antioxidants, low potassium",
        "🥬 Cabbage, cauliflower & garlic — anti-inflammatory, low potassium",
        "🍞 White bread & white rice — lower potassium/phosphorus than whole grain",
        "🫒 Olive oil — healthy fat, anti-inflammatory",
        "🍎 Apples & red grapes — antioxidants, kidney-friendly",
    ]
    if not low_protein:
        eat.append("🐟 Egg whites & fish — high-quality, kidney-friendly protein")
    else:
        eat.append("🥚 Egg whites only — limit yolk (high phosphorus)")
        eat.append("🐟 Small portions of white fish (60–90g/day max)")

    if diabetic:
        eat.append("🥑 Avocado (small portion) — healthy fat, stabilises blood sugar")
        avoid += [
            "🚫 Sugar, sweets, soft drinks — spike blood sugar rapidly",
            "🚫 White pasta in large portions — high glycaemic index",
            "🚫 Fruit juices — concentrated sugar without fibre",
        ]
    if avoid_high_k:
        avoid += [
            "🚫 Bananas, oranges, potatoes — very high potassium",
            "🚫 Tomatoes & tomato sauce — high potassium",
            "🚫 Dried fruits and nuts — concentrated potassium",
        ]
    if avoid_high_p:
        avoid += [
            "🚫 Dairy products (milk, cheese, yoghurt) — very high phosphorus",
            "🚫 Cola drinks — high phosphoric acid content",
            "🚫 Processed/packaged foods — hidden phosphate additives",
            "🚫 Dark-coloured sodas and beer",
        ]
    # Universal avoid
    avoid += [
        "🚫 Table salt and salty snacks — raise blood pressure",
        "🚫 Red meat in large portions — increases creatinine and BUN",
        "🚫 NSAIDs (ibuprofen) with food or any form",
        "🚫 Herbal teas and supplements without doctor approval",
    ]
    # Deduplicate
    avoid = list(dict.fromkeys(avoid))
    eat   = list(dict.fromkeys(eat))
    return eat[:8], avoid[:8]

# ═════════════════════════════════════════════
# SIDEBAR — Reference Guide
# ═════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div class="guide-header">
        <div class="guide-header-title">📋 Clinical Reference Guide</div>
        <div class="guide-header-sub">Normal Ranges & Input Help</div>
    </div>
    <div class="guide-body">
    """, unsafe_allow_html=True)

    for feat, meta in FEATURES.items():
        st.markdown(f"""
        <div class="guide-item">
            <div class="guide-feat">{meta['label']}</div>
            <div class="guide-range">📏 Dataset range: {meta['min']} – {meta['max']} {meta['unit']}</div>
            <div class="guide-norm">✅ Normal: {meta['normal']}</div>
            <div class="guide-tip">{meta['tip']}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("""
    <div style="padding:0.7rem 0.9rem; background:#f0f4ff; border-top:1px solid #e0e8f8;">
        <div style="font-family:'JetBrains Mono',monospace; font-size:0.6rem; color:#6b7c99;
                    text-transform:uppercase; letter-spacing:0.08em; line-height:1.8;">
        Filter Method · SelectKBest k=7<br>
        Random Forest · n=300 · Balanced<br>
        For clinical decision support only
        </div>
    </div>
    """, unsafe_allow_html=True)

# ═════════════════════════════════════════════
# MAIN PAGE
# ═════════════════════════════════════════════
st.markdown("""
<div class="page-hdr">
    <div class="page-hdr-icon">🫀</div>
    <div>
        <div class="page-hdr-title">Chronic Kidney Disease Diagnostic System</div>
        <div class="page-hdr-sub">Random Forest Classifier · Clinical Scoring Engine · v3.0</div>
    </div>
</div>
""", unsafe_allow_html=True)

if model is None:
    st.error("❌ CSV file not found. Place `Chronic_Kidney_Dsease_data__2_.csv` in the same folder.")
    st.stop()

# ─────────────────────────────────────────────
# INPUT SECTION — 3 + 3 + 1 layout
# ─────────────────────────────────────────────
st.markdown('<div class="sec-label">Patient Biomarker Input</div>', unsafe_allow_html=True)

user_inputs = {}

# Row 1: 3 primary kidney markers
col1, col2, col3 = st.columns(3)
row1_feats = ["GFR", "SerumCreatinine", "BUNLevels"]
for col, feat in zip([col1, col2, col3], row1_feats):
    meta = FEATURES[feat]
    with col:
        st.markdown(f"""
        <div class="inp-card">
            <div class="inp-card-title">{meta['label']}</div>
            <div class="inp-card-unit">{meta['unit']} · normal: {meta['normal']}</div>
        </div>
        """, unsafe_allow_html=True)
        user_inputs[feat] = st.number_input(
            feat, min_value=float(meta["min"]), max_value=float(meta["max"]),
            value=float(round(meta["mean"],2)), step=0.001, format="%.3f",
            label_visibility="collapsed", key=feat
        )
        st.markdown(f'<div class="inp-card-range">Range: {meta["min"]} – {meta["max"]}</div>',
                    unsafe_allow_html=True)

st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

# Row 2: 3 secondary markers
col4, col5, col6 = st.columns(3)
row2_feats = ["ProteinInUrine", "FastingBloodSugar", "MuscleCramps"]
for col, feat in zip([col4, col5, col6], row2_feats):
    meta = FEATURES[feat]
    with col:
        st.markdown(f"""
        <div class="inp-card">
            <div class="inp-card-title">{meta['label']}</div>
            <div class="inp-card-unit">{meta['unit']} · normal: {meta['normal']}</div>
        </div>
        """, unsafe_allow_html=True)
        user_inputs[feat] = st.number_input(
            feat, min_value=float(meta["min"]), max_value=float(meta["max"]),
            value=float(round(meta["mean"],2)), step=0.001, format="%.3f",
            label_visibility="collapsed", key=feat
        )
        st.markdown(f'<div class="inp-card-range">Range: {meta["min"]} – {meta["max"]}</div>',
                    unsafe_allow_html=True)

st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

# Row 3: last feature centered
_, col_mid, _ = st.columns([1, 1, 1])
feat = "Itching"
meta = FEATURES[feat]
with col_mid:
    st.markdown(f"""
    <div class="inp-card">
        <div class="inp-card-title">{meta['label']}</div>
        <div class="inp-card-unit">{meta['unit']} · normal: {meta['normal']}</div>
    </div>
    """, unsafe_allow_html=True)
    user_inputs[feat] = st.number_input(
        feat, min_value=float(meta["min"]), max_value=float(meta["max"]),
        value=float(round(meta["mean"],2)), step=0.001, format="%.3f",
        label_visibility="collapsed", key=feat
    )
    st.markdown(f'<div class="inp-card-range">Range: {meta["min"]} – {meta["max"]}</div>',
                unsafe_allow_html=True)

st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# DIAGNOSE BUTTON
# ─────────────────────────────────────────────
_, btn_col, _ = st.columns([2, 1, 2])
with btn_col:
    run = st.button("🔍 Run Diagnostic Assessment", use_container_width=True)

# ═════════════════════════════════════════════
# RESULTS
# ═════════════════════════════════════════════
if run:
    input_df   = pd.DataFrame([user_inputs])[feature_names]
    scaled     = scaler.transform(input_df)
    ml_prob    = model.predict_proba(scaled)[0][1]
    c_score, flags = clinical_score(user_inputs)
    r_label, r_color, r_bg, r_border = risk_label(c_score)
    final_ckd  = (c_score >= 4) or (ml_prob >= 0.6)
    stage_name, stage_desc, s_color, s_bg = gfr_stage(user_inputs["GFR"])
    score_pct  = min(c_score / 17 * 100, 100)

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown('<div class="sec-label">Diagnostic Results</div>', unsafe_allow_html=True)

    # ── Row A: Verdict + ML Score + Clinical Score ──────────────────────────
    va, vb, vc = st.columns([2, 1, 1])

    with va:
        if final_ckd:
            st.markdown(f"""
            <div class="verdict-ckd">
                <div class="verdict-title" style="color:#dc2626;">⚠ CKD Risk Detected</div>
                <div class="verdict-sub">Clinical and ML signals indicate elevated kidney disease risk.</div>
                <div style="margin-top:0.8rem;">
                    <span class="risk-badge" style="background:{r_bg};color:{r_color};border:1.5px solid {r_border};">
                        ◉ &nbsp;{r_label}
                    </span>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="verdict-clear">
                <div class="verdict-title" style="color:#059669;">✓ No CKD Detected</div>
                <div class="verdict-sub">Parameters are within acceptable clinical range. Routine monitoring advised.</div>
                <div style="margin-top:0.8rem;">
                    <span class="risk-badge" style="background:{r_bg};color:{r_color};border:1.5px solid {r_border};">
                        ◉ &nbsp;{r_label}
                    </span>
                </div>
            </div>
            """, unsafe_allow_html=True)

    with vb:
        st.markdown(f"""
        <div class="ml-card">
            <div class="ml-lbl">ML Similarity Score</div>
            <div class="ml-num">{ml_prob*100:.1f}<span style="font-size:1rem;opacity:0.5;">%</span></div>
            <div class="ml-lbl" style="margin-top:0.2rem;">Pattern Match to CKD</div>
            <div style="font-size:0.7rem;color:#9ba8c0;margin-top:0.5rem;line-height:1.4;">
                Similarity to CKD cases in training data. Not a standalone diagnosis.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with vc:
        st.markdown(f"""
        <div class="score-card">
            <div class="ml-lbl">Clinical Score</div>
            <div class="score-num">{c_score} <span style="font-size:1rem;color:#9ba8c0;">/ 17</span></div>
            <div class="score-bar-track">
                <div style="width:{score_pct:.1f}%;height:100%;background:linear-gradient(90deg,{r_color}88,{r_color});border-radius:4px;"></div>
            </div>
            <div style="margin-top:0.6rem;">
                <div class="ml-lbl">GFR Kidney Stage</div>
                <div style="font-family:'Libre Baskerville',serif;font-size:1.1rem;font-weight:700;color:{s_color};">{stage_name}</div>
                <div style="font-size:0.75rem;color:#6b7c99;margin-top:2px;">{stage_desc}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    # ── Row B: Findings + Patient Values ───────────────────────────────────
    st.markdown('<div class="sec-label">Clinical Findings & Patient Values</div>', unsafe_allow_html=True)
    fb1, fb2 = st.columns([3, 2])

    with fb1:
        for sev, msg in flags:
            css = {"crit":"find-crit","warn":"find-warn","info":"find-info","ok":"find-ok"}[sev]
            icon = {"crit":"🔴","warn":"🟡","info":"🔵","ok":"🟢"}[sev]
            st.markdown(f'<div class="find-row {css}">{icon}&nbsp; {msg}</div>', unsafe_allow_html=True)

        # Recommendation
        if c_score >= 8:
            rc, rt, rb = "rec-urgent","⚡ Immediate Nephrology Referral Required","Multiple critical markers. Urgent: kidney biopsy consideration, dialysis evaluation, transplant assessment. Do not delay specialist consultation."
        elif c_score >= 5:
            rc, rt, rb = "rec-high","⚠ Refer to Nephrologist","Significant abnormalities detected. Initiate/intensify treatment for hypertension and diabetes. Repeat labs in 4–6 weeks."
        elif c_score >= 3:
            rc, rt, rb = "rec-mod","📋 Close Monitoring Required","Moderate risk. Schedule nephrology follow-up in 3 months. Lifestyle modifications, BP and sugar control advised."
        else:
            rc, rt, rb = "rec-low","✓ Routine Monitoring","Low risk based on current values. Annual kidney function tests recommended. Maintain healthy lifestyle."

        st.markdown(f'<div class="rec-card {rc}"><div class="rec-title">{rt}</div>{rb}</div>',
                    unsafe_allow_html=True)

    with fb2:
        st.markdown('<div style="background:#fff;border:1px solid #e0e8f8;border-radius:12px;padding:1rem 1.2rem;box-shadow:0 2px 8px rgba(30,58,95,0.06);">', unsafe_allow_html=True)
        for feat in feature_names:
            meta  = FEATURES[feat]
            val   = user_inputs[feat]
            mn, mx = meta["min"], meta["max"]
            pct   = (val - mn) / (mx - mn) * 100
            # colour by deviation
            if feat == "GFR":
                bar_c = "#22c55e" if val>=90 else ("#f59e0b" if val>=60 else "#ef4444")
            else:
                ch = meta.get("critical_high"); wh = meta.get("warn_high"); wl = meta.get("warn_low")
                if ch and val>ch: bar_c="#ef4444"
                elif wh and val>wh: bar_c="#f59e0b"
                elif wl and val<wl: bar_c="#f59e0b"
                else: bar_c="#22c55e"

            st.markdown(f"""
            <div class="val-row">
                <span class="val-feat">{meta['label']}</span>
                <span><span class="val-num">{val:.3f}</span><span class="val-unit">{meta['unit']}</span></span>
            </div>
            <div style="margin-bottom:0.5rem;">
                <div style="height:3px;background:#f0f4ff;border-radius:2px;overflow:hidden;">
                    <div style="width:{pct:.1f}%;height:100%;background:{bar_c};border-radius:2px;"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    # ── Row C: Stage Precautions + Feature-Based Precautions ───────────────
    st.markdown('<div class="sec-label">Precautions & Clinical Guidance</div>', unsafe_allow_html=True)
    pc1, pc2 = st.columns(2)

    with pc1:
        prec_list = stage_precautions(stage_name, user_inputs["GFR"])
        stage_bg_map = {"Stage 1":"#ecfdf5","Stage 2":"#f7fee7","Stage 3":"#fffbeb","Stage 4":"#fff5f5","Stage 5":"#faf5ff"}
        stage_col_map = {"Stage 1":"#059669","Stage 2":"#65a30d","Stage 3":"#d97706","Stage 4":"#dc2626","Stage 5":"#7c3aed"}
        sn = stage_name.split(" ")[0]+" "+stage_name.split(" ")[1]
        bg_ = stage_bg_map.get(sn, "#fffbeb"); cl_ = stage_col_map.get(sn, "#d97706")
        st.markdown(f"""
        <div class="prec-card" style="background:{bg_};border-color:{cl_}44;">
            <div class="prec-title" style="color:{cl_};">
                🏥 {stage_name} — Stage-Based Precautions
            </div>
            {''.join(f'<div class="prec-item">{p}</div>' for p in prec_list)}
        </div>
        """, unsafe_allow_html=True)

    with pc2:
        feat_precs = feature_precautions(user_inputs)
        if feat_precs:
            for title, items in feat_precs:
                st.markdown(f"""
                <div class="prec-card">
                    <div class="prec-title">⚠ {title} — Specific Actions</div>
                    {''.join(f'<div class="prec-item">{p}</div>' for p in items)}
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="prec-card" style="background:#f0fdf4;border-color:#86efac;">
                <div class="prec-title" style="color:#059669;">✓ No Feature-Specific Concerns</div>
                <div class="prec-item">All biomarker values are within acceptable ranges.</div>
                <div class="prec-item">Continue routine healthy lifestyle habits.</div>
                <div class="prec-item">Annual kidney function tests as preventive care.</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    # ── Row D: Diet Recommendations ────────────────────────────────────────
    st.markdown('<div class="sec-label">Personalised Diet & Nutrition Guide</div>', unsafe_allow_html=True)
    eat_list, avoid_list = diet_recommendations(user_inputs, stage_name)

    d1, d2 = st.columns(2)
    with d1:
        items_html = "".join(f'<div class="diet-item">{e}</div>' for e in eat_list)
        st.markdown(f"""
        <div class="diet-card">
            <div class="diet-title" style="color:#059669;">
                🥦 Foods to Eat & Encourage
            </div>
            {items_html}
        </div>
        """, unsafe_allow_html=True)

    with d2:
        items_html = "".join(f'<div class="diet-item diet-avoid-item">{a}</div>' for a in avoid_list)
        st.markdown(f"""
        <div class="diet-card">
            <div class="diet-title" style="color:#dc2626;">
                🚫 Foods to Avoid or Restrict
            </div>
            {items_html}
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("""
    <div style="text-align:center;font-family:'JetBrains Mono',monospace;font-size:0.62rem;
                color:#9ba8c0;letter-spacing:0.06em;padding-bottom:1rem;">
    ⚠ FOR CLINICAL DECISION SUPPORT ONLY · ALL RESULTS MUST BE INTERPRETED BY A QUALIFIED HEALTHCARE PROVIDER
    </div>
    """, unsafe_allow_html=True)