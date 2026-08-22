# Carb Sync — Decision-Support Backend API

> **Innovate4Impact AI4SDG 2026 — Team Cltr+Alt+Deliv (I4I 193)**  
> Category: Healthcare / Wellbeing / Accessibility  
> Problem Statement: PS-I02

---

## What is Carb Sync?

Carb Sync is an explainable decision-support platform designed for Type 1 Diabetes (T1D) patients in India. It bridges critical gaps in diabetes self-management by combining:

1. **Indian Food Carbohydrate Engine**: Decomposes complex Indian mixed meals (e.g., *Rajma Chawal*, *Masala Dosa*, *Dal Tadka*) into carbohydrates using curated data derived from the **ICMR-NIN Indian Food Composition Tables (2017)**. It avoids the inaccuracies of per-item Western databases by estimating composite dishes as eaten.
2. **Hypoglycemia Risk Engine (Hybrid Rules + ML)**: Combines conservative clinical safety rules with a reproducible **Logistic Regression** pipeline (StandardScaler + LogisticRegression) predicting low-glucose events 30–90 minutes ahead.
3. **Explainable Recommendation Engine**: Employs the clinical 15-15 rule with personalized adjustments and human-readable reasoning.
4. **Adaptive Personal Response Profile**: Bayesian calibration updating risk sensitivity based on logged post-alert outcomes.
5. **Firebase Authentication & Firestore Persistence**: Token-verified user identity, idempotent event logging, and personalized clinical history.

> ⚠️ **Clinical Safety Notice**: Carb Sync is an advisory decision-support tool. It is **NOT** a certified medical device, does **NOT** provide medical diagnosis, and **NEVER** outputs automated insulin dosing recommendations (*"Inject X units"*). All guidance is strictly advisory.

---

## Machine Learning Risk Modeling & OhioT1DM Dataset

### 1. Dataset & Purpose
- **Dataset**: OhioT1DM Dataset (Ohio University / Blood Glucose Level Prediction Challenge).
- **Purpose**: Used for benchmark development and evaluation of glucose, insulin, meal, and physical activity time-series patterns.
- **Critical Clinical Limitation**: OhioT1DM is a United States cohort dataset. **It is NOT clinically validated for Indian T1D patients.** Physiological baselines, insulin formulations (e.g. high NPH prevalence in India vs. continuous subcutaneous insulin infusion/rapid analogues in OhioT1DM), and dietary patterns differ significantly.

### 2. Separation of Evidence Sources
Carb Sync strictly maintains two independent sources of evidence:
```text
OhioT1DM Data (US) ────────────► Glucose/Insulin/Activity Dynamics & Risk Modeling
ICMR-NIN 2017 Tables (India) ──► Indian Meal Carbohydrate Decomposition
```

### 3. Target Definition
- **Hypoglycemia Event ($y = 1$)**: Minimum future blood glucose $< 70\text{ mg/dL}$ within a $30\text{--}60\text{ minute}$ prediction horizon.
- **Non-Event ($y = 0$)**: Blood glucose remains $\ge 70\text{ mg/dL}$ throughout the horizon.

### 4. Features
The feature extraction pipeline produces a 7-dimensional vector:
1. `current_glucose`: Current blood glucose level (mg/dL).
2. `rate_of_change`: Rate of glucose change over the last 15–30 min (mg/dL/min).
3. `time_since_insulin`: Elapsed minutes since the most recent insulin administration.
4. `insulin_dose`: Magnitude of the active insulin dose (Units).
5. `recent_carbs`: Carbohydrate intake from meals within the lookback window (grams).
6. `activity_duration`: Physical activity duration within the lookback window (minutes).
7. `hour_of_day`: Circadian time-of-day factor (0–23).

### 5. Patient-Aware Evaluation Protocol
To prevent patient-level data leakage, samples are partitioned strictly by subject ID (Leave-Patients-Out split):
- **Train Set**: Observations from patient subset $A$ (e.g., 559, 563, 570, 575).
- **Test Set**: Observations from held-out patient subset $B$ (e.g., 588, 591).

### 6. Training & Evaluation Pipeline Commands
To train the model on raw OhioT1DM XML patient files:
```bash
cd backend
python scripts/train_risk_model.py \
    --data-dir /path/to/ohiot1dm/xmls/ \
    --output-model models/risk_model_v1.pkl \
    --output-metadata models/risk_model_metadata.json
```

To evaluate an existing model artifact:
```bash
python scripts/evaluate_risk_model.py \
    --model models/risk_model_v1.pkl \
    --data-dir /path/to/ohiot1dm/xmls/
```

*Note: In accordance with clinical AI safety policy, synthetic clinical metrics and fabricated model weights are never generated when raw data files are not present in the environment.*

---

## Rule + ML Fusion Architecture

The risk assessment engine uses a multi-tier safety architecture:

```text
               User Input (Glucose, Insulin, Meal, Activity)
                                   │
                                   ▼
                       Feature Extraction Pipeline
                                   │
                ┌──────────────────┴──────────────────┐
                ▼                                     ▼
      Rule-Based Safety Layer               ML Risk Model (LogReg)
     (Conservative Clinical Rules)        (Statistical Pattern Scoring)
                │                                     │
                └──────────────────┬──────────────────┘
                                   ▼
                              Fusion Layer
      ┌────────────────────────────────────────────────────────┐
      │ • Safety Override: Glucose < 70 or rapid drop         │
      │   unconditionally forces HIGH risk tier.               │
      │ • Weighted fusion: 0.40 * RuleProb + 0.60 * MLProb     │
      │ • Explainability: Linear log-odds feature attribution  │
      └────────────────────────────────────────────────────────┘
                                   │
                                   ▼
               RiskAssessResponse (Tier, Prob, Reasons)
```

---

## API Endpoints

| Method | Path | Auth | Description |
|---|---|---|---|
| `GET` | `/api/v1/health` | Public | Liveness probe & service metadata |
| `POST` | `/api/v1/carb/decompose` | Public | Decomposes Indian meal into component carbs |
| `POST` | `/api/v1/risk/assess` | Public | Hybrid rule + ML hypoglycemia risk estimation |
| `POST` | `/api/v1/recommendation` | Public | Generates 15-15 rule advisory recommendations |
| `POST` | `/api/v1/demo/run` | Public | Deterministic end-to-end demo pipeline |
| `POST` | `/api/v1/log` | Bearer Token | Authenticated clinical log entry + Firestore persistence |
| `GET` | `/api/v1/history` | Bearer Token | Authenticated clinical history scoped to verified UID |
| `POST` | `/api/v1/outcomes` | Bearer Token | Logs post-alert outcome & updates Bayesian calibration |

---

## Running the Automated Test Suite

```bash
cd backend
python -m pytest app/tests/ -v
```

**125 passing tests** across 8 test suites:
- `test_carb_engine.py`: ICMR-NIN database lookups, fuzzy matching, and fallback handling.
- `test_risk_engine.py`: Rule-based safety overrides and insulin pharmacokinetics.
- `test_recommendation.py`: 15-15 clinical branching and disclaimers.
- `test_demo_endpoint.py`: Public demo pipeline determinism.
- `test_auth.py`: Firebase token decoding, 401/503 rejection, and UID isolation.
- `test_log_endpoint.py`: Authenticated logging pipeline, validation, and persistence warnings.
- `test_persistence.py`: Firestore service idempotency, Bayesian calibration, and history scoping.
- `test_ml_model.py`: ML model interface, vectorization, explainability, and rule fusion overrides.
