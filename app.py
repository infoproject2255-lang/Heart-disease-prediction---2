from pathlib import Path
import pickle
import numpy as np
import Orange
import streamlit as st

st.set_page_config(page_title="Heart Disease Risk Predictor", page_icon="❤️")
st.title("❤️ Heart Disease Report Screening")
st.write(
    "Enter the patient's clinical report values below to run the trained model."
)


@st.cache_resource
def load_model():
  model_path = Path(__file__).resolve().parent / "heart_model.pkcls"
  with open(model_path, "rb") as f:
    return pickle.load(f)


model = load_model()
domain = model.domain

with st.form("patient_form"):
  col1, col2 = st.columns(2)

  with col1:
    age = st.number_input("Age (years)", min_value=1, max_value=120, value=54)
    sex = st.selectbox(
        "Sex", options=[1, 0], format_func=lambda x: "Male (1)" if x == 1 else "Female (0)"
    )
    cp = st.selectbox(
        "Chest Pain Type (cp)",
        options=[1, 2, 3, 4],
        format_func=lambda x: {
            1: "1 - Typical Angina",
            2: "2 - Atypical Angina",
            3: "3 - Non-anginal Pain",
            4: "4 - Asymptomatic",
        }[x],
    )
    trestbps = st.number_input(
        "Resting Blood Pressure (trestbps, mm Hg)", min_value=50, max_value=250, value=130
    )
    chol = st.number_input(
        "Serum Cholesterol (chol, mg/dl)", min_value=50, max_value=600, value=240
    )
    fbs = st.selectbox(
        "Fasting Blood Sugar > 120 mg/dl (fbs)",
        options=[0, 1],
        format_func=lambda x: "1 - True (>120 mg/dl)" if x == 1 else "0 - False (≤120 mg/dl)",
    )
    restecg = st.selectbox(
        "Resting ECG (restecg)",
        options=[0, 1, 2],
        format_func=lambda x: {
            0: "0 - Normal",
            1: "1 - ST-T Wave Abnormality",
            2: "2 - Left Ventricular Hypertrophy",
        }[x],
    )

  with col2:
    thalach = st.number_input(
        "Max Heart Rate Achieved (thalach)", min_value=50, max_value=250, value=150
    )
    exang = st.selectbox(
        "Exercise Induced Angina (exang)",
        options=[0, 1],
        format_func=lambda x: "1 - Yes" if x == 1 else "0 - No",
    )
    oldpeak = st.number_input(
        "ST Depression (oldpeak)", min_value=-5.0, max_value=10.0, value=1.0, step=0.1
    )
    slope = st.selectbox(
        "Peak Exercise ST Slope (slope)",
        options=[1, 2, 3],
        format_func=lambda x: {
            1: "1 - Upsloping",
            2: "2 - Flat",
            3: "3 - Downsloping",
        }[x],
    )
    ca = st.selectbox("Major Vessels Colored by Fluoroscopy (ca)", options=[0, 1, 2, 3])
    thal = st.selectbox(
        "Thalassemia (thal)",
        options=[3, 6, 7],
        format_func=lambda x: {
            3: "3 - Normal",
            6: "6 - Fixed Defect",
            7: "7 - Reversible Defect",
        }[x],
    )

  submitted = st.form_submit_button("Predict Patient Risk")

if submitted:
  inputs = {
      "age": age,
      "sex": sex,
      "cp": cp,
      "trestbps": trestbps,
      "chol": chol,
      "fbs": fbs,
      "restecg": restecg,
      "thalach": thalach,
      "exang": exang,
      "oldpeak": oldpeak,
      "slope": slope,
      "ca": ca,
      "thal": thal,
  }
  normalized_inputs = {k.strip().lower(): v for k, v in inputs.items()}

  row_vals = []
  for attr in domain.attributes:
    key = attr.name.strip().lower()
    val = normalized_inputs.get(key, 0.0)

    if attr.is_discrete:
      str_val = "" if val is None else str(val).strip()
      if str_val in attr.values:
        code = float(attr.values.index(str_val))
      else:
        matched_idx = next(
            (
                i
                for i, v in enumerate(attr.values)
                if str(v).strip().rstrip("0").rstrip(".")
                == str_val.rstrip("0").rstrip(".")
            ),
            0,
        )
        code = float(matched_idx)
      row_vals.append(code)
    else:
      try:
        num_val = float(val)
        row_vals.append(0.0 if not np.isfinite(num_val) else num_val)
      except (TypeError, ValueError):
        row_vals.append(0.0)

  feature_domain = Orange.data.Domain(domain.attributes)
  X_input = np.nan_to_num(
      np.array([row_vals], dtype=float).reshape(1, len(domain.attributes)),
      nan=0.0,
      posinf=0.0,
      neginf=0.0,
  )
  patient_table = Orange.data.Table.from_numpy(feature_domain, X=X_input)

  pred_idx = int(model(patient_table)[0])
  probs = model(patient_table, model.Probs)[0]
  class_values = list(domain.class_var.values) if domain.class_var else ["0", "1"]
  pred_label = class_values[pred_idx] if pred_idx < len(class_values) else str(pred_idx)
  risk_prob = float(probs[1]) * 100 if len(probs) > 1 else 0.0

  with st.expander("Debug"):
    st.write(
        "Attributes:",
        [
            (a.name, a.is_discrete, list(a.values) if a.is_discrete else None)
            for a in domain.attributes
        ],
    )
    st.write("row_vals:", row_vals)
    st.write("probs:", [float(p) for p in probs])

  st.divider()
  if str(pred_label) == "1":
    st.error(
        f"**Prediction: Heart Disease Detected (Class 1)** — Estimated Risk Probability: **{risk_prob:.1f}%**"
    )
  else:
    st.success(
        f"**Prediction: No Heart Disease Detected (Class 0)** — Estimated Risk Probability: **{risk_prob:.1f}%**"
    )
  st.caption(
      "Note: For academic/screening demonstration only; not a substitute for clinical medical diagnosis."
  )
