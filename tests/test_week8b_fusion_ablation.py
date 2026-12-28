"""Automated tests for Week 8B Zeek Lab Local Rules, Calibrated Fusion, Ablation & Robustness."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.models.run_week8b_zeek_fusion_ablation import (
    ABLATION_CONFIGS,
    ZeekRulesBaseline,
    calibrate_rule_threshold,
    compute_binary_metrics,
    run_week8b_fusion_ablation,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = REPO_ROOT / "data" / "lab_metadata" / "zeek_lab_metadata_v1.parquet"
LOCAL_WEEK8B_DIR = REPO_ROOT / "build/experiments/week8b"
KAGGLE_WEEK8B_DIR = REPO_ROOT.parent / "Notebook" / "Checkpoint" / "week8b"
if (LOCAL_WEEK8B_DIR / "zeek_calibrated_fusion.joblib").is_file():
    KAGGLE_WEEK8B_DIR = LOCAL_WEEK8B_DIR
FUSION_CKPT_PATH = KAGGLE_WEEK8B_DIR / "zeek_calibrated_fusion.joblib"
REPORT_JSON_PATH = REPO_ROOT / "report" / "week8_ablation_l34_vs_l56_fusion.json"
REPORT_MD_PATH = REPO_ROOT / "report" / "week8_ablation_l34_vs_l56_fusion.md"


def test_zeek_rules_baseline_three_regimes_and_cr02_renewal_safety() -> None:
    df = pd.read_parquet(DATASET_PATH)
    df_train = df[df["split"] == "train"].reset_index(drop=True)
    df_test = df[df["split"] == "test"].reset_index(drop=True)

    for regime in ABLATION_CONFIGS:
        rules = ZeekRulesBaseline(regime=regime).fit(df_train)
        scores, reasons = rules.score_with_reasons(df_test)
        assert len(scores) == len(df_test)
        assert len(reasons) == len(df_test)
        assert np.all(np.isfinite(scores))
        assert float(scores.min()) >= 0.0 and float(scores.max()) <= 1.0

    # L5/L6 and Full rules must catch untrusted cert (CR-02) and legacy SSH KEX (CR-04)
    rules_full = ZeekRulesBaseline("full_l3_l4_l5_l6").fit(df_train)
    scores_full, reasons_full = rules_full.score_with_reasons(df_test)
    untrusted_idx = df_test.index[df_test["cert_status"].astype(str) == "untrusted"].tolist()
    assert untrusted_idx, "Expected untrusted cert rows in test split"
    assert all("RULE_CR02_CERT_IDENTITY_UNTRUSTED" in reasons_full[i] for i in untrusted_idx)
    assert all(scores_full[i] >= 0.90 for i in untrusted_idx)

    # Renewal benign rows must have 0.0 FPR at calibrated threshold
    df_val = df[df["split"] == "val"].reset_index(drop=True)
    scores_val, _ = rules_full.score_with_reasons(df_val)
    threshold = calibrate_rule_threshold(df_val, scores_val)
    assert compute_binary_metrics(df_val, scores_val, threshold)["FPR_on_tls_cert_renewal"] == 0.0
    assert all(scores_full[i] >= threshold for i in untrusted_idx)
    renewal_metrics = compute_binary_metrics(df_test, scores_full, threshold)
    assert renewal_metrics["n_tls_cert_renewal"] == 45
    assert renewal_metrics["FPR_on_tls_cert_renewal"] == 0.0


def test_week8b_ablation_report_json_md_and_fusion_checkpoint() -> None:
    assert REPORT_JSON_PATH.is_file(), f"Missing {REPORT_JSON_PATH}"
    assert REPORT_MD_PATH.is_file(), f"Missing {REPORT_MD_PATH}"

    payload = json.loads(REPORT_JSON_PATH.read_text(encoding="utf-8"))
    assert payload["seed"] == 42
    assert payload["dataset"]["total_rows"] == 2847
    assert payload["dataset"]["val_rows"] == 402
    assert payload["dataset"]["test_rows"] == 373

    ab = payload["ablation_results"]
    for cfg in ABLATION_CONFIGS:
        assert cfg in ab
        models = ab[cfg]["models"]
        for mkey in ("rules", "random_forest", "isolation_forest", "lstm", "calibrated_fusion"):
            assert mkey in models
            assert 0.0 <= models[mkey]["test"]["ROC-AUC"] <= 1.0
            assert 0.0 <= models[mkey]["test"]["F1"] <= 1.0
        w = models["calibrated_fusion"]["weights"]
        assert abs(sum(w.values()) - 1.0) < 1e-6
        assert all(v >= 0.0 for v in w.values())
        assert models["calibrated_fusion"]["test"]["FPR_on_tls_cert_renewal"] == 0.0

    # Full L3/L4 + L5/L6 Fusion must outperform both L3/L4-only and L5/L6-only Fusion on Test F1 & ROC-AUC
    hc = payload["headline_comparison"]
    assert hc["full_l3_l4_l5_l6_fusion"]["F1"] > hc["l3_l4_only_fusion"]["F1"]
    assert hc["full_l3_l4_l5_l6_fusion"]["F1"] > hc["l5_l6_only_fusion"]["F1"]
    assert hc["full_l3_l4_l5_l6_fusion"]["ROC-AUC"] > hc["l3_l4_only_fusion"]["ROC-AUC"]
    assert hc["full_l3_l4_l5_l6_fusion"]["ROC-AUC"] > hc["l5_l6_only_fusion"]["ROC-AUC"]

    # Robustness suite must cover all 5 perturbation scenarios with CR-02/CR-03/CR-05 flags
    rob = payload["fingerprint_and_metadata_robustness"]
    assert rob["cr02_tls_cert_renewal_fpr_full_fusion"] == 0.0
    assert rob["cr03_ech_neutral_policy_enforced"] is True
    assert rob["cr05_fingerprint_only_escalation_blocked"] is True
    pe = rob["perturbation_experiments"]
    for pname in ("baseline_full", "tls_ech_masked", "x509_cert_masked", "ssh_algo_masked", "all_l5_l6_masked"):
        assert pname in pe
        assert pe[pname]["fusion_test"]["FPR_on_tls_cert_renewal"] == 0.0

    # Markdown report must contain all 4 required tables
    md_text = REPORT_MD_PATH.read_text(encoding="utf-8")
    for heading in ("## Table 1", "## Table 2", "## Table 3", "## Table 4"):
        assert heading in md_text


@pytest.mark.skipif(not FUSION_CKPT_PATH.is_file(), reason="Run python experiments/run.py week8b to generate checkpoints")
def test_week8b_fusion_checkpoint_portable_and_reproducible(tmp_path: Path) -> None:
    ckpt = joblib.load(FUSION_CKPT_PATH)
    assert isinstance(ckpt, dict)
    assert ckpt["model_name"] == "week8b_zeek_calibrated_fusion"
    assert ckpt["ablation_config"] == "full_l3_l4_l5_l6"
    assert abs(sum(ckpt["weights"].values()) - 1.0) < 1e-6

    # Re-run into tmp_path and confirm deterministic bit-exact match on headline metrics
    rerun = run_week8b_fusion_ablation(
        dataset_path=DATASET_PATH,
        kaggle_week8b_dir=KAGGLE_WEEK8B_DIR,
        checkpoint_out_path=tmp_path / "zeek_calibrated_fusion.joblib",
        report_json_path=tmp_path / "week8b.json",
        report_md_path=tmp_path / "week8b.md",
        seed=42,
    )
    # Compare the rerun to the report produced with these exact checkpoints.
    report = LOCAL_WEEK8B_DIR / REPORT_JSON_PATH.name if KAGGLE_WEEK8B_DIR == LOCAL_WEEK8B_DIR else REPORT_JSON_PATH
    saved = json.loads(report.read_text(encoding="utf-8"))
    assert rerun["headline_comparison"] == saved["headline_comparison"]
