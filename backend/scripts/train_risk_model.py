#!/usr/bin/env python3
"""OhioT1DM Hypoglycemia Risk Model Training & Evaluation Pipeline.

This script trains a reproducible Logistic Regression pipeline (StandardScaler + LogisticRegression)
for 30-60 minute hypoglycemia risk prediction using patient-aware cross-validation.

Target Definition:
    Hypoglycemia Event (y = 1): Future blood glucose < 70 mg/dL within the prediction horizon (30-60 min).
    Non-Event (y = 0): Blood glucose remains >= 70 mg/dL throughout the horizon.

Dataset:
    OhioT1DM dataset (Ohio University / Blood Glucose Level Prediction Challenge).
    Input files: XML or CSV format per patient (e.g., 559-ws-training.xml, 563-ws-training.xml, etc.)

Patient-Aware Splitting:
    Data is partitioned strictly by patient ID. Observations from the test patients are NEVER
    present in the training set, preventing subject-level data leakage.

Usage:
    python scripts/train_risk_model.py --data-dir /path/to/ohiot1dm/xmls/ --output-model models/risk_model_v1.pkl
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train_risk_model")

FEATURE_NAMES = [
    "current_glucose",
    "rate_of_change",
    "time_since_insulin",
    "insulin_dose",
    "recent_carbs",
    "activity_duration",
    "hour_of_day",
]


def parse_ohiot1dm_xml(file_path: Path) -> dict[str, Any]:
    """Parse an OhioT1DM XML patient file into structured time series."""
    tree = ET.parse(file_path)
    root = tree.getroot()
    patient_id = root.attrib.get("id", file_path.stem.split("-")[0])

    glucose_records = []
    for elem in root.findall(".//glucose_level/event"):
        ts_str = elem.attrib.get("ts", "")
        val_str = elem.attrib.get("value", "")
        if ts_str and val_str:
            try:
                dt = datetime.strptime(ts_str, "%d-%m-%Y %H:%M:%S")
                glucose_records.append((dt, float(val_str)))
            except ValueError:
                continue

    insulin_records = []
    for elem in root.findall(".//bolus/event"):
        ts_str = elem.attrib.get("ts", "")
        val_str = elem.attrib.get("dose", "")
        if ts_str and val_str:
            try:
                dt = datetime.strptime(ts_str, "%d-%m-%Y %H:%M:%S")
                insulin_records.append((dt, float(val_str)))
            except ValueError:
                continue

    meal_records = []
    for elem in root.findall(".//meal/event"):
        ts_str = elem.attrib.get("ts", "")
        val_str = elem.attrib.get("carbs", "")
        if ts_str and val_str:
            try:
                dt = datetime.strptime(ts_str, "%d-%m-%Y %H:%M:%S")
                meal_records.append((dt, float(val_str)))
            except ValueError:
                continue

    exercise_records = []
    for elem in root.findall(".//exercise/event"):
        ts_str = elem.attrib.get("ts", "")
        val_str = elem.attrib.get("duration", "0")
        if ts_str:
            try:
                dt = datetime.strptime(ts_str, "%d-%m-%Y %H:%M:%S")
                exercise_records.append((dt, float(val_str or 0)))
            except ValueError:
                continue

    glucose_records.sort(key=lambda x: x[0])
    insulin_records.sort(key=lambda x: x[0])
    meal_records.sort(key=lambda x: x[0])
    exercise_records.sort(key=lambda x: x[0])

    return {
        "patient_id": str(patient_id),
        "glucose": glucose_records,
        "insulin": insulin_records,
        "meals": meal_records,
        "exercise": exercise_records,
    }


def extract_patient_samples(
    patient_data: dict[str, Any],
    horizon_minutes: float = 60.0,
    hypo_threshold_mg_dl: float = 70.0,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Extract feature vectors (X) and binary labels (y) from patient time series."""
    glucose = patient_data["glucose"]
    insulin = patient_data["insulin"]
    meals = patient_data["meals"]
    exercise = patient_data["exercise"]
    patient_id = patient_data["patient_id"]

    X_list = []
    y_list = []
    pids = []

    for i in range(len(glucose)):
        t_curr, g_curr = glucose[i]

        # Rate of change from previous reading (15 min window)
        prev_readings = [g for t, g in glucose[max(0, i - 3) : i] if (t_curr - t).total_seconds() <= 1200]
        if prev_readings:
            delta_t_min = (t_curr - glucose[max(0, i - len(prev_readings))][0]).total_seconds() / 60.0
            roc = (g_curr - prev_readings[0]) / max(delta_t_min, 1.0)
        else:
            roc = 0.0

        # Recent insulin
        recent_ins = [
            (t, dose)
            for t, dose in insulin
            if 0 <= (t_curr - t).total_seconds() <= 360 * 60
        ]
        if recent_ins:
            t_ins, dose = max(recent_ins, key=lambda x: x[0])
            mins_ins = (t_curr - t_ins).total_seconds() / 60.0
        else:
            mins_ins = 360.0
            dose = 0.0

        # Recent meal (past 120 min)
        recent_m = [
            carbs
            for t, carbs in meals
            if 0 <= (t_curr - t).total_seconds() <= 120 * 60
        ]
        carbs = recent_m[-1] if recent_m else 0.0

        # Recent exercise (past 120 min)
        recent_ex = [
            dur
            for t, dur in exercise
            if 0 <= (t_curr - t).total_seconds() <= 120 * 60
        ]
        ex_dur = recent_ex[-1] if recent_ex else 0.0

        hour = float(t_curr.hour)

        # Label: future glucose within horizon < hypo_threshold
        future_readings = [
            g
            for t, g in glucose[i + 1 :]
            if 0 < (t - t_curr).total_seconds() <= horizon_minutes * 60
        ]
        if not future_readings:
            continue

        label = 1 if min(future_readings) < hypo_threshold_mg_dl else 0

        X_list.append([g_curr, roc, mins_ins, dose, carbs, ex_dur, hour])
        y_list.append(label)
        pids.append(patient_id)

    if not X_list:
        return np.empty((0, len(FEATURE_NAMES))), np.empty((0,)), []

    return np.array(X_list, dtype=np.float64), np.array(y_list, dtype=np.int32), pids


def train_and_evaluate(
    data_dir: Path,
    output_model_path: Path,
    output_meta_path: Path,
    horizon_minutes: float = 60.0,
    hypo_threshold_mg_dl: float = 70.0,
) -> dict[str, Any]:
    """Train patient-aware Logistic Regression model and write artifacts."""
    xml_files = list(data_dir.glob("*.xml")) + list(data_dir.glob("*/*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"No XML files found in dataset directory: {data_dir}")

    logger.info("Found %d patient XML files in %s", len(xml_files), data_dir)

    all_X = []
    all_y = []
    all_pids = []

    for xml_file in sorted(xml_files):
        pdata = parse_ohiot1dm_xml(xml_file)
        X_p, y_p, pids_p = extract_patient_samples(
            pdata,
            horizon_minutes=horizon_minutes,
            hypo_threshold_mg_dl=hypo_threshold_mg_dl,
        )
        if len(y_p) > 0:
            all_X.append(X_p)
            all_y.append(y_p)
            all_pids.extend(pids_p)
            logger.info(
                "Patient %s: %d samples (%.1f%% positive)",
                pdata["patient_id"],
                len(y_p),
                100.0 * np.mean(y_p),
            )

    X = np.vstack(all_X)
    y = np.concatenate(all_y)
    unique_patients = sorted(list(set(all_pids)))

    if len(unique_patients) < 2:
        raise ValueError("At least 2 distinct patients are required for patient-aware train/test split.")

    # Split patients: 75% train patients, 25% test patients
    n_train_p = max(1, int(len(unique_patients) * 0.75))
    train_pids = set(unique_patients[:n_train_p])
    test_pids = set(unique_patients[n_train_p:])

    train_mask = np.array([pid in train_pids for pid in all_pids])
    test_mask = np.array([pid in test_pids for pid in all_pids])

    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    logger.info(
        "Patient-aware split: Train patients %s (%d samples) | Test patients %s (%d samples)",
        list(train_pids),
        len(y_train),
        list(test_pids),
        len(y_test),
    )

    # Train Pipeline: StandardScaler + LogisticRegression
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    solver="liblinear",
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)

    # Evaluate on held-out test patients
    y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_pred_proba >= 0.5).astype(int)

    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    roc_auc = float(roc_auc_score(y_test, y_pred_proba)) if len(np.unique(y_test)) > 1 else 0.5
    pr_auc = float(average_precision_score(y_test, y_pred_proba)) if len(np.unique(y_test)) > 1 else 0.0
    cm = confusion_matrix(y_test, y_pred).tolist()

    logger.info("Evaluation results on test patients %s:", list(test_pids))
    logger.info("  Precision: %.4f", prec)
    logger.info("  Recall:    %.4f", rec)
    logger.info("  F1-Score:  %.4f", f1)
    logger.info("  ROC-AUC:   %.4f", roc_auc)
    logger.info("  PR-AUC:    %.4f", pr_auc)
    logger.info("  Confusion Matrix: %s", cm)

    # Serialize model artifact
    output_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output_model_path)
    logger.info("Serialized model artifact to %s", output_model_path)

    # Serialize metadata
    metadata = {
        "model_name": "hypoglycemia_risk",
        "version": "v1-logistic-regression",
        "algorithm": "logistic_regression",
        "dataset": "OhioT1DM",
        "status": "active",
        "created": datetime.now(tz=timezone.utc).isoformat(),
        "target_definition": {
            "event": "hypoglycemia",
            "threshold_mg_dl": hypo_threshold_mg_dl,
            "horizon_minutes": horizon_minutes,
        },
        "features": FEATURE_NAMES,
        "evaluation": {
            "methodology": "patient_aware_split",
            "total_patients": len(unique_patients),
            "train_patients": list(train_pids),
            "test_patients": list(test_pids),
            "train_samples": int(len(y_train)),
            "test_samples": int(len(y_test)),
            "positive_prevalence_test": float(np.mean(y_test)),
            "metrics": {
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "roc_auc": round(roc_auc, 4),
                "pr_auc": round(pr_auc, 4),
                "confusion_matrix": cm,
            },
        },
        "limitations": [
            "Model development and evaluation uses OhioT1DM data (US cohort) and does not constitute clinical validation on Indian patients.",
            "Carbohydrate and food intelligence are handled separately via ICMR-NIN Indian Food Composition Tables.",
            "All model probability estimates are advisory decision-support signals and must never be used for automated insulin dosing.",
        ],
    }

    output_meta_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    logger.info("Wrote model metadata to %s", output_meta_path)

    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OhioT1DM Hypoglycemia Risk Model")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Path to directory containing OhioT1DM XML patient data files.",
    )
    parser.add_argument(
        "--output-model",
        type=Path,
        default=Path("models/risk_model_v1.pkl"),
        help="Path where serialized model (.pkl) will be saved.",
    )
    parser.add_argument(
        "--output-metadata",
        type=Path,
        default=Path("models/risk_model_metadata.json"),
        help="Path where model metadata (.json) will be saved.",
    )
    parser.add_argument(
        "--horizon-minutes",
        type=float,
        default=60.0,
        help="Prediction horizon in minutes (default: 60.0).",
    )
    parser.add_argument(
        "--hypo-threshold",
        type=float,
        default=70.0,
        help="Hypoglycemia glucose threshold in mg/dL (default: 70.0).",
    )

    args = parser.parse_args()

    if args.data_dir is None or not args.data_dir.exists():
        print("=" * 80)
        print("DATASET AVAILABILITY BLOCKER REPORT:")
        print("The OhioT1DM dataset is not present in the local environment.")
        print("OhioT1DM is a restricted-access benchmark dataset (Ohio University DUA required).")
        print()
        print("To train on real OhioT1DM data:")
        print("  1. Request access from the Ohio University Blood Glucose Prediction Challenge.")
        print("  2. Place patient XML files (e.g. 559-ws-training.xml) into a data folder.")
        print("  3. Run:")
        print("     python scripts/train_risk_model.py --data-dir /path/to/ohiot1dm/xmls/")
        print()
        print("In accordance with clinical AI safety policy, synthetic clinical metrics and")
        print("fabricated model weights have NOT been generated.")
        print("=" * 80)
        sys.exit(1)

    try:
        train_and_evaluate(
            data_dir=args.data_dir,
            output_model_path=args.output_model,
            output_meta_path=args.output_metadata,
            horizon_minutes=args.horizon_minutes,
            hypo_threshold_mg_dl=args.hypo_threshold,
        )
    except Exception as e:
        logger.exception("Training failed: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
