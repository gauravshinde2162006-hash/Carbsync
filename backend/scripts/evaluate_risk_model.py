#!/usr/bin/env python3
"""Evaluate a serialized Hypoglycemia Risk Model artifact against an OhioT1DM patient dataset.

Usage:
    python scripts/evaluate_risk_model.py --model models/risk_model_v1.pkl --data-dir /path/to/ohiot1dm/xmls/
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Import parsing routines from train script
from train_risk_model import extract_patient_samples, parse_ohiot1dm_xml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("evaluate_risk_model")


def evaluate(
    model_path: Path,
    data_dir: Path,
    horizon_minutes: float = 60.0,
    hypo_threshold_mg_dl: float = 70.0,
) -> dict[str, Any]:
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    pipeline = joblib.load(model_path)
    logger.info("Loaded model from %s", model_path)

    xml_files = list(data_dir.glob("*.xml")) + list(data_dir.glob("*/*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"No XML files found in dataset directory: {data_dir}")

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

    X = np.vstack(all_X)
    y = np.concatenate(all_y)
    unique_pids = sorted(list(set(all_pids)))

    y_pred_proba = pipeline.predict_proba(X)[:, 1]
    y_pred = (y_pred_proba >= 0.5).astype(int)

    prec = float(precision_score(y, y_pred, zero_division=0))
    rec = float(recall_score(y, y_pred, zero_division=0))
    f1 = float(f1_score(y, y_pred, zero_division=0))
    roc_auc = float(roc_auc_score(y, y_pred_proba)) if len(np.unique(y)) > 1 else 0.5
    pr_auc = float(average_precision_score(y, y_pred_proba)) if len(np.unique(y)) > 1 else 0.0
    cm = confusion_matrix(y, y_pred).tolist()

    print("\n" + "=" * 60)
    print(f"EVALUATION REPORT — {model_path.name}")
    print("=" * 60)
    print(f"Evaluated Patients: {unique_pids} (Total: {len(unique_pids)})")
    print(f"Total Samples:      {len(y)}")
    print(f"Positive Events:    {int(np.sum(y))} ({100.0 * np.mean(y):.2f}%)")
    print("-" * 60)
    print(f"Precision:          {prec:.4f}")
    print(f"Recall:             {rec:.4f}")
    print(f"F1-Score:           {f1:.4f}")
    print(f"ROC-AUC:            {roc_auc:.4f}")
    print(f"PR-AUC:             {pr_auc:.4f}")
    print(f"Confusion Matrix:   TN={cm[0][0]}, FP={cm[0][1]}, FN={cm[1][0]}, TP={cm[1][1]}")
    print("=" * 60 + "\n")

    return {
        "patients": unique_pids,
        "total_samples": len(y),
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": cm,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Hypoglycemia Risk Model")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/risk_model_v1.pkl"),
        help="Path to serialized model (.pkl).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Path to OhioT1DM dataset directory.",
    )
    args = parser.parse_args()

    if args.data_dir is None or not args.data_dir.exists():
        print("Dataset directory not specified or does not exist.")
        sys.exit(1)

    try:
        evaluate(args.model, args.data_dir)
    except Exception as e:
        logger.exception("Evaluation failed: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
