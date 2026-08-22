# Carb Sync Risk Model Card & Technical Transparency Document

## 1. Model Overview
- **Model Name**: Hypoglycemia Risk Engine (`v1-hybrid-ml` / `v0-rules-only`)
- **Task**: 30–60 minute forward hypoglycemia risk estimation for Type 1 Diabetes self-management.
- **Model Type**: Hybrid Multi-Tier Engine (Rule-based Conservative Safety Net + Logistic Regression ML Model).
- **Output**: 
  - Risk Level: `LOW`, `MEDIUM`, `HIGH`
  - Model-Estimated Risk Probability: $P \in [0.0, 1.0]$
  - Prediction Horizon: $30\text{--}90\text{ minutes}$ (dependent on active insulin pharmacokinetics)
  - Human-Readable Attribution Reasons (rules + log-odds linear contributions)

---

## 2. Evidence Source Separation Architecture

Carb Sync maintains strict separation between clinical food intelligence and risk modeling evidence sources:

```text
┌────────────────────────────────────────────────────────┐
│             ICMR-NIN 2017 Food Database                │
│ Grounded in Indian Food Composition Tables (NIN, Hyd). │
│ Used ONLY for Indian meal carbohydrate estimation.      │
└────────────────────────────────────────────────────────┘
                           ≠
┌────────────────────────────────────────────────────────┐
│             OhioT1DM T1D Risk Benchmark                │
│ Continuous glucose, insulin, and activity time-series. │
│ Used ONLY for hypoglycemia risk model training/eval.   │
└────────────────────────────────────────────────────────┘
```

---

## 3. Training & Evaluation Protocol
- **Dataset**: OhioT1DM Benchmark (Ohio University / Blood Glucose Level Prediction Challenge).
- **Target Definition**: Hypoglycemia event ($y = 1$) if minimum future blood glucose $< 70\text{ mg/dL}$ within 30–60 minutes; else $y = 0$.
- **Feature Vector**:
  1. `current_glucose` ($\text{mg/dL}$)
  2. `rate_of_change` ($\text{mg/dL/min}$)
  3. `time_since_insulin` ($\text{minutes}$)
  4. `insulin_dose` ($\text{Units}$)
  5. `recent_carbs` ($\text{grams}$)
  6. `activity_duration` ($\text{minutes}$)
  7. `hour_of_day` ($0\text{--}23$)
- **Evaluation Methodology**: Patient-Aware Split (Leave-Patients-Out split) to eliminate subject-level data leakage.

---

## 4. Configurable Prototype Fusion & Safety Overrides
- **Safety Override**: If glucose is critical ($< 70\text{ mg/dL}$) or experiencing a rapid precipitous drop, the rule layer unconditionally forces `HIGH` risk tier regardless of model probability.
- **Prototype Fusion Weighting**: $P_{\text{fused}} = 0.40 \cdot P_{\text{rule}} + 0.60 \cdot P_{\text{ML}}$ (configurable prototype weighting).

---

## 5. Clinical Safety & Operational Limitations
- **No Clinical Validation on Indian Cohort**: Model training and evaluation use US cohort data (OhioT1DM). Results do not constitute clinical validation for Indian patients.
- **No Automated Insulin Dosing**: The platform **NEVER** provides automated insulin dosing recommendations (*"Inject X units"*). All outputs are advisory decision-support signals.
