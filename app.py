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

MODEL_PATH = Path(__file__).resolve().parent / "heart_model.pkcls"


@st.cache_resource
def load_model(file_mtime: float, file_size: int):
  with open(MODEL_PATH, "rb") as f:
    return pickle.load(f)


stat = MODEL_PATH.stat()
model = load_model(stat.st_mtime, stat.st_size)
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


def map_features_to_domain(domain_attrs, raw_vals):
  """Map clinical inputs to Orange's Feature N / Feature N=val attributes."""
  base_map = {
      "1": raw_vals["age"],
      "2": raw_vals["sex"],
      "3": raw_vals["cp"],
      "4": raw_vals["trestbps"],
      "5": raw_vals["chol"],
      "6": raw_vals["fbs"],
      "7": raw_vals["restecg"],
      "8": raw_vals["thalach"],
      "9": raw_vals["exang"],
      "10": raw_vals["oldpeak"],
      "11": raw_vals["slope"],
      "12": raw_vals["ca"],
      "13": raw_vals["thal"],
  }

  mapped = []
  for attr in domain_attrs:
    name = attr.name.strip()
    if name.startswith("Feature "):
      spec = name.replace("Feature ", "", 1).strip()
      if "=" in spec:
        feat_num, category_str = spec.split("=", 1)
        feat_num = feat_num.strip()
        category_str = category_str.strip()
        val = base_map.get(feat_num)
        val_str = "" if val is None else str(val).strip()
        is_match = (val_str == category_str) or (
            val_str.rstrip("0").rstrip(".") == category_str.rstrip("0").rstrip(".")
        )
        mapped.append(1.0 if is_match else 0.0)
      else:
        val = base_map.get(spec, 0.0)
        try:
          num = float(val)
          mapped.append(0.0 if not np.isfinite(num) else num)
        except (TypeError, ValueError):
          mapped.append(0.0)
    else:
      mapped.append(0.0)

  return mapped


if submitted:
  raw_inputs = {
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

  row_vals = map_features_to_domain(domain.attributes, raw_inputs)

  feature_domain = Orange.data.Domain(domain.attributes)
  X_input = np.nan_to_num(
      np.array([row_vals], dtype=float).reshape(1, len(domain.attributes)),
      nan=0.0,
      posinf=0.0,
      neginf=0.0,
  )
  patient_table = Orange.data.Table.from_numpy(feature_domain, X=X_input)

  pred_idx = int(model(patient_table)[0])
  probs = [float(p) for p in model(patient_table, model.Probs)[0]]
  class_values = list(domain.class_var.values) if domain.class_var else [str(i) for i in range(len(probs))]
  pred_label = class_values[pred_idx] if pred_idx < len(class_values) else str(pred_idx)

  # Total disease probability across all non-zero severity classes (1..4)
  total_disease_prob = (1.0 - probs[0]) * 100.0 if len(probs) > 1 else 0.0
  class_breakdown = {
      f"Class {lbl}": f"{p * 100:.1f}%" for lbl, p in zip(class_values, probs)
  }

  with st.expander("Debug"):
    st.write("Model type:", str(type(model)))
    st.write("Class values:", class_values)
    st.write("Class breakdown:", class_breakdown)
    st.write("row_vals:", row_vals)
    st.write("probs:", probs)

  st.divider()
  if str(pred_label) != "0":
    st.error(
        f"**Prediction: Heart Disease Detected (Class {pred_label})** — Total Disease Probability (Classes 1–4): **{total_disease_prob:.1f}%**"
    )
  else:
    st.success(
        f"**Prediction: No Heart Disease Detected (Class 0)** — Total Disease Probability (Classes 1–4): **{total_disease_prob:.1f}%**"
    )
  st.caption(
      "Note: For academic/screening demonstration only; not a substitute for clinical medical diagnosis."
  )
