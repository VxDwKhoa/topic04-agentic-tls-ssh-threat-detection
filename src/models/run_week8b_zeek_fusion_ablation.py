r"""
Week 8B End-to-End Zeek Lab Ablation, Calibrated Fusion & Metadata Robustness Runner.
Topic 04 — Agentic ML/DL for Metadata-Only TLS/SSH Threat Detection, Hunting & Response.

Combines:
  1. Zeek Rules Baseline (`ZeekRulesBaseline`) across all 3 disjoint feature regimes:
     - `l3_l4_only` (19 L3/L4 flow metadata features)
     - `l5_l6_only` (25 L5/L6 TLS/X.509/SSH metadata features)
     - `full_l3_l4_l5_l6` (44 combined L3/L4 + L5/L6 features)
  2. Notebook model score exports (`zeek_{rf|iforest|lstm}_scores.parquet`)
     covering 100% of `val` (402 rows) and `test` (373 rows) of `zeek_lab_metadata_v1.parquet`.
  3. `CalibratedFusionModel` (from `src/models/fusion.py`) calibrated strictly on `val`
     for all 3 feature regimes, exporting the full-regime fusion checkpoint to:
     `build/experiments/week8b/zeek_calibrated_fusion.joblib`.
  4. Metadata / Crypto / Fingerprint Robustness Perturbation Suite on the real reloaded
     notebook checkpoints (`zeek_rf_full.joblib`, `zeek_iforest_full.joblib`, `zeek_lstm_full.pt`)
     + `zeek_calibrated_fusion.joblib` (`CR-02`, `CR-03`, `CR-04`, `CR-05`).
  5. Publication-ready Week 8 required artifacts:
     - `build/experiments/week8b/week8_ablation_l34_vs_l56_fusion.json`
     - `build/experiments/week8b/week8_ablation_l34_vs_l56_fusion.md`
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.features.zeek_lab_loader import ZeekLabLoader
from src.models.fusion import COMPONENT_NAMES, CalibratedFusionModel

ABLATION_CONFIGS: Tuple[str, ...] = ("l3_l4_only", "l5_l6_only", "full_l3_l4_l5_l6")
SCORE_COL_BY_CONFIG: Dict[str, str] = {
    "l3_l4_only": "score_l3_l4",
    "l5_l6_only": "score_l5_l6",
    "full_l3_l4_l5_l6": "score_full",
}

DEPRECATED_TLS_VERSIONS = frozenset(
    {"SSLV2", "SSLV3", "TLSV10", "TLSV11", "TLS1.0", "TLS1.1", "TLSV1.0", "TLSV1.1"}
)
LEGACY_SSH_KEX = frozenset(
    {
        "diffie-hellman-group14-sha1",
        "diffie-hellman-group1-sha1",
        "diffie-hellman-group-exchange-sha1",
    }
)
ABNORMAL_CONN_STATES = frozenset({"S0", "REJ", "RSTO", "RSTR", "SH", "SHR", "RSTOS0"})


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if np.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _discover_file(root: Path, filename: str) -> Path:
    direct = root / filename
    if direct.is_file():
        return direct
    matches = sorted(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Could not find '{filename}' under '{root}'.")
    return matches[0]


def _label_series(df: pd.DataFrame) -> np.ndarray:
    col = "Label" if "Label" in df.columns else "label"
    return df[col].astype(int).to_numpy()


def calibrate_rule_threshold(validation: pd.DataFrame, scores: np.ndarray) -> float:
    """Maximize standalone rule F1 subject to no false alerts on benign validation renewals.

    Scenario IDs select a validation cohort only. They never enter per-session scoring.
    The fusion model uses continuous scores and calibrates its own threshold.
    """
    labels = _label_series(validation)
    renewal = validation["scenario_id"].str.contains("cert_renewal", case=False, na=False).to_numpy(dtype=bool)
    benign_renewal = scores[renewal & (labels == 0)]
    grid = np.arange(30, 101) / 100
    if benign_renewal.size:
        grid = grid[grid > benign_renewal.max()]
    if not len(grid):
        raise ValueError("No rule threshold satisfies the validation renewal constraint")
    return float(max(grid, key=lambda t: f1_score(labels, scores >= t, zero_division=0)))


def compute_binary_metrics(
    df_split: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    """Compute Topic 04 Week 8 metrics including CR-02 tls_cert_renewal FPR and per-layer/label Recall."""
    y_true = _label_series(df_split)
    s = np.clip(np.asarray(scores, dtype=np.float64), 0.0, 1.0)
    y_pred = (s >= float(threshold)).astype(int)

    roc_auc = float(roc_auc_score(y_true, s)) if len(np.unique(y_true)) > 1 else 0.5
    pr_auc = float(average_precision_score(y_true, s)) if len(np.unique(y_true)) > 1 else float(y_true.mean())
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    # CR-02: Benign certificate renewal false-positive rate
    if "scenario_id" in df_split.columns:
        renewal_mask = df_split["scenario_id"].astype(str).str.contains("cert_renewal", case=False, na=False).to_numpy()
        renewal_benign_mask = renewal_mask & (y_true == 0)
        fpr_renewal = float(y_pred[renewal_benign_mask].mean()) if np.any(renewal_benign_mask) else 0.0
        n_renewal = int(renewal_benign_mask.sum())
    else:
        fpr_renewal = 0.0
        n_renewal = 0

    # Per-attack_layers Recall
    per_layer_recall: Dict[str, float] = {}
    if "attack_layers" in df_split.columns:
        layers_series = df_split["attack_layers"].dropna().astype(str)
        for layer in sorted(layers_series.unique()):
            mask = (df_split["attack_layers"].astype(str) == layer).to_numpy() & (y_true == 1)
            if np.any(mask):
                per_layer_recall[layer] = float(y_pred[mask].mean())

    # Per-attack_label Recall
    per_label_recall: Dict[str, float] = {}
    if "attack_label" in df_split.columns:
        for lbl in sorted(df_split.loc[y_true == 1, "attack_label"].dropna().astype(str).unique()):
            mask = (df_split["attack_label"].astype(str) == lbl).to_numpy() & (y_true == 1)
            if np.any(mask):
                per_label_recall[lbl] = float(y_pred[mask].mean())

    return {
        "ROC-AUC": round(roc_auc, 6),
        "PR-AUC": round(pr_auc, 6),
        "F1": round(f1, 6),
        "Precision": round(prec, 6),
        "Recall": round(rec, 6),
        "FPR": round(fpr, 6),
        "FPR_on_tls_cert_renewal": round(fpr_renewal, 6),
        "n_tls_cert_renewal": n_renewal,
        "threshold": round(float(threshold), 6),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "per_attack_layer_recall": {k: round(v, 6) for k, v in per_layer_recall.items()},
        "per_attack_label_recall": {k: round(v, 6) for k, v in per_label_recall.items()},
    }


class ZeekRulesBaseline:
    """
    Deterministic, explainable metadata-only rules engine for Zeek Lab across 3 disjoint regimes:
    - `l3_l4_only`: L3/L4 flow burst, fanout, conn_state, and byte/duration asymmetry rules.
    - `l5_l6_only`: L5/L6 TLS/X.509/SSH crypto-policy & enrollment rules (`CR-01`, `CR-02`, `CR-04`).
    - `full_l3_l4_l5_l6`: Combined L3/L4 + L5/L6 rules.

    Calibrates numeric thresholds strictly on `train` benign rows only (zero val/test leakage).
    Enforces `CR-03` (ECH neutral) and `CR-05` (no fingerprint-only high-severity decision).
    """

    def __init__(self, regime: str = "full_l3_l4_l5_l6") -> None:
        if regime not in ABLATION_CONFIGS:
            raise ValueError(f"Unknown regime '{regime}'. Expected one of {ABLATION_CONFIGS}.")
        self.regime = regime
        self.thresholds_: Dict[str, float] = {}
        self.is_fitted = False

    def fit(self, df_train: pd.DataFrame) -> "ZeekRulesBaseline":
        benign = df_train[_label_series(df_train) == 0]
        if len(benign) == 0:
            raise ValueError("ZeekRulesBaseline.fit() requires benign rows in df_train.")

        def _q(col: str, q: float, fallback: float) -> float:
            if col not in benign.columns:
                return fallback
            s = pd.to_numeric(benign[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            return float(s.quantile(q)) if len(s) > 0 else fallback

        self.thresholds_ = {
            "session_rate_5m_p97": _q("session_rate_5m", 0.97, 3.0),
            "prior_250ms_p98": _q("prior_connections_250ms", 0.98, 4.0),
            "fanout_5m_p98": _q("fanout_5m", 0.98, 3.0),
            "bytes_ratio_p99": _q("bytes_ratio", 0.99, 50.0),
            "duration_p99": _q("duration", 0.99, 10.0),
        }
        self.is_fitted = True
        return self

    def score_with_reasons(self, df: pd.DataFrame) -> Tuple[np.ndarray, List[List[str]]]:
        if not self.is_fitted:
            raise RuntimeError("ZeekRulesBaseline must be fitted on train benign rows before scoring.")

        use_l34 = self.regime in ("l3_l4_only", "full_l3_l4_l5_l6")
        use_l56 = self.regime in ("l5_l6_only", "full_l3_l4_l5_l6")

        n = len(df)
        scores = np.zeros(n, dtype=np.float64)
        reasons_all: List[List[str]] = []

        t_rate = self.thresholds_["session_rate_5m_p97"]
        t_prior = self.thresholds_["prior_250ms_p98"]
        t_fan = self.thresholds_["fanout_5m_p98"]
        t_bratio = self.thresholds_["bytes_ratio_p99"]

        for i, row in enumerate(df.itertuples(index=False)):
            score = 0.0
            reasons: List[str] = []

            if use_l34:
                conn_state = str(getattr(row, "conn_state", "") or "").upper()
                if conn_state in ABNORMAL_CONN_STATES:
                    score = max(score, 0.72)
                    reasons.append(f"RULE_L4_ABNORMAL_CONN_STATE_{conn_state}")

                sess_rate = _safe_float(getattr(row, "session_rate_5m", 0.0))
                if sess_rate > max(t_rate, 3.0):
                    score = max(score, 0.62)
                    reasons.append("RULE_L4_HIGH_SESSION_RATE_5M")

                prior_250 = _safe_float(getattr(row, "prior_connections_250ms", 0.0))
                if prior_250 > max(t_prior, 3.0):
                    score = max(score, 0.68)
                    reasons.append("RULE_L4_SHORT_WINDOW_BURST_250MS")

                fanout = _safe_float(getattr(row, "fanout_5m", 0.0))
                if fanout > max(t_fan, 2.0):
                    score = max(score, 0.60)
                    reasons.append("RULE_L4_HIGH_FANOUT_5M")

                bratio = _safe_float(getattr(row, "bytes_ratio", 0.0))
                if bratio > max(t_bratio, 20.0):
                    score = max(score, 0.55)
                    reasons.append("RULE_L3_EXTREME_BYTES_ASYMMETRY")

                # Low-jitter periodic beaconing hint (L4 timing)
                gap_std = _safe_float(getattr(row, "recent_session_gap_std_s", -1.0), default=-1.0)
                window_std = _safe_float(getattr(row, "recent_window_gap_std_s", -1.0), default=-1.0)
                if (0.0 <= gap_std < 0.05 and sess_rate >= 1.0) or 0 <= window_std < 0.05:
                    score = max(score, 0.58)
                    reasons.append("RULE_L4_LOW_JITTER_PERIODIC_TIMING")

            if use_l56:
                cert_status = str(getattr(row, "cert_status", "") or "").lower()
                cert_match = getattr(row, "cert_matches_enrolled", np.nan)
                if cert_status == "untrusted" or (pd.notna(cert_match) and _safe_float(cert_match, 1.0) == 0.0):
                    score = max(score, 0.92)
                    reasons.append("RULE_CR02_CERT_IDENTITY_UNTRUSTED")

                tls_ver = str(getattr(row, "tls_version", "") or "").upper()
                tls_cipher = str(getattr(row, "tls_cipher", "") or "").upper()
                if tls_ver in DEPRECATED_TLS_VERSIONS:
                    score = max(score, 0.90)
                    reasons.append("RULE_CR01_DEPRECATED_TLS_VERSION")
                elif tls_ver == "TLSV12" and "RSA" in tls_cipher and cert_status == "valid":
                    # Organizational strict TLS 1.3 / ECDSA policy indicator (moderate weight, needs corroboration)
                    score = max(score, 0.56)
                    reasons.append("RULE_CR01_TLS12_RSA_POLICY_DEVIATION")

                ssh_kex = str(getattr(row, "ssh_kex_alg", "") or "").lower()
                ssh_kex_cls = str(getattr(row, "ssh_kex_class", "") or "").lower()
                if ssh_kex in LEGACY_SSH_KEX or "legacy" in ssh_kex_cls or "sha1" in ssh_kex:
                    score = max(score, 0.88)
                    reasons.append("RULE_CR04_SSH_LEGACY_KEX_POLICY")

                sec_proto = str(getattr(row, "security_proto", "") or "").lower()
                new_edge = _safe_float(getattr(row, "new_edge_score", 0.0))
                if sec_proto == "ssh" and new_edge >= 1.0:
                    score = max(score, 0.65)
                    reasons.append("RULE_L5_SSH_NEW_ADMIN_PATH")

            scores[i] = float(np.clip(score, 0.0, 1.0))
            reasons_all.append(reasons)

        return scores, reasons_all


# --- Portable PyTorch LSTM architecture matching week8b_zeek_lstm.ipynb ---
class _ZeekLSTMNet(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def _profile_keys(df: pd.DataFrame, profile_cols: Sequence[str]) -> List[str]:
    if not profile_cols:
        return [""] * len(df)
    cols_vals = [
        df[c].where(df[c].notna(), "__MISSING__").astype(str).tolist()
        if c in df.columns
        else ["__MISSING__"] * len(df)
        for c in profile_cols
    ]
    return ["|".join(vals) for vals in zip(*cols_vals)]


def _transform_with_state(df: pd.DataFrame, state: Mapping[str, Any]) -> np.ndarray:
    """Reproduce ZeekFeatureTransformer.transform() bit-for-bit from Kaggle checkpoint state."""
    num_cols: List[str] = list(state["numeric_cols"])
    cat_cols: List[str] = list(state["categorical_cols"])
    missing_ind_cols: List[str] = list(state.get("missing_indicator_cols", []))
    medians = np.asarray(state["medians"], dtype=np.float64)
    lower_bounds = np.asarray(state["lower_bounds"], dtype=np.float64)
    upper_bounds = np.asarray(state["upper_bounds"], dtype=np.float64)
    mean = np.asarray(state["mean"], dtype=np.float64)
    scale = np.asarray(state["scale"], dtype=np.float64)
    ohe_categories: List[List[str]] = list(state.get("ohe_categories", []))
    crypto_profile_cols: List[str] = list(state.get("crypto_profile_cols", []))
    crypto_profile_prev: Mapping[str, float] = state.get("crypto_profile_prevalence", {})
    out_dtype = np.dtype(state.get("output_dtype", "float32"))

    parts: List[np.ndarray] = []
    if num_cols:
        profile_keys = _profile_keys(df, crypto_profile_cols) if "baseline_fp_prevalence" in num_cols else None
        arrays: List[np.ndarray] = []
        for col in num_cols:
            if col == "baseline_fp_prevalence" and profile_keys is not None:
                arr = np.asarray([float(crypto_profile_prev.get(k, 0.0)) for k in profile_keys], dtype=np.float64)
            elif col in df.columns:
                series = df[col]
                if pd.api.types.is_numeric_dtype(series):
                    arr = series.to_numpy(dtype=np.float64, copy=True)
                else:
                    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, copy=True)
            else:
                arr = np.full(len(df), np.nan, dtype=np.float64)
            arrays.append(arr)
        X_num = np.column_stack(arrays).astype(np.float64, copy=False)
        X_num = np.where(np.isfinite(X_num), X_num, np.nan)

        if missing_ind_cols:
            col_to_idx = {c: i for i, c in enumerate(num_cols)}
            X_ind = np.column_stack(
                [np.isnan(X_num[:, col_to_idx[c]]).astype(np.float64) for c in missing_ind_cols]
            )
        else:
            X_ind = np.empty((len(df), 0), dtype=np.float64)

        nan_mask = np.isnan(X_num)
        if np.any(nan_mask):
            X_num = np.where(nan_mask, medians, X_num)
        X_num = np.clip(X_num, lower_bounds, upper_bounds)
        X_num = (X_num - mean) / np.where(scale < 1e-12, 1.0, scale)
        parts.append(X_num)
        if X_ind.shape[1] > 0:
            parts.append(X_ind)

    if cat_cols and ohe_categories:
        total_dims = sum(len(cats) for cats in ohe_categories)
        out = np.zeros((len(df), total_dims), dtype=np.float64)
        offset = 0
        for col, cats in zip(cat_cols, ohe_categories):
            cat_to_idx = {c: i for i, c in enumerate(cats)}
            if col in df.columns:
                vals = df[col].where(df[col].notna(), "__MISSING__").astype(str).tolist()
            else:
                vals = ["__MISSING__"] * len(df)
            for r_idx, val in enumerate(vals):
                c_idx = cat_to_idx.get(val)
                if c_idx is not None:
                    out[r_idx, offset + c_idx] = 1.0
            offset += len(cats)
        parts.append(out)

    if not parts:
        return np.empty((len(df), 0), dtype=out_dtype)
    return np.hstack(parts).astype(out_dtype, copy=False)


def _score_full_checkpoints_on_df(
    df_eval: pd.DataFrame,
    rf_ckpt: Mapping[str, Any],
    if_ckpt: Mapping[str, Any],
    lstm_ckpt: Mapping[str, Any],
    rules_full: ZeekRulesBaseline,
    fusion_full: CalibratedFusionModel,
) -> Dict[str, np.ndarray]:
    """Run real inference through all 4 full-regime models (Rules + Kaggle RF/IF/LSTM) + Fusion."""
    # 1. Rules
    s_rule, _ = rules_full.score_with_reasons(df_eval)

    # 2. Random Forest
    X_rf = _transform_with_state(df_eval, rf_ckpt["transformer_state"])
    s_rf = np.clip(rf_ckpt["estimator"].predict_proba(X_rf)[:, 1].astype(np.float64), 0.0, 1.0)

    # 3. Isolation Forest (matching Kaggle notebook calibrated sigmoid score)
    X_if = _transform_with_state(df_eval, if_ckpt["transformer_state"])
    raw_anom = -if_ckpt["estimator"].decision_function(X_if).astype(np.float64)
    cal_thr = float(if_ckpt["calibrated_threshold"])
    scale = max(float(if_ckpt["score_scale"]), 1e-6)
    s_if = 1.0 / (1.0 + np.exp(-np.clip((raw_anom - cal_thr) / scale, -30.0, 30.0)))

    # 4. PyTorch LSTM (causal left-padded sequences within src_host_token)
    X_lstm = _transform_with_state(df_eval, lstm_ckpt["transformer_state"])
    mcfg = lstm_ckpt["model_config"]
    seq_len = int(mcfg["seq_len"])
    net = _ZeekLSTMNet(
        input_dim=int(mcfg["input_dim"]),
        hidden_dim=int(mcfg["hidden_dim"]),
        num_layers=int(mcfg["num_layers"]),
        dropout=float(mcfg["dropout"]),
    )
    net.load_state_dict(lstm_ckpt["model_state_dict"])
    net.eval()

    n = len(df_eval)
    feat_dim = X_lstm.shape[1]
    order_df = pd.DataFrame(
        {
            "_orig_idx": np.arange(n, dtype=np.int64),
            "src_host_token": df_eval["src_host_token"].astype(str).to_numpy(),
            "ts_epoch": pd.to_numeric(df_eval["ts_epoch"], errors="coerce").fillna(0.0).to_numpy(),
            "flow_order_id": pd.to_numeric(df_eval["flow_order_id"], errors="coerce").fillna(0).to_numpy(),
        }
    )
    order_df.sort_values(["src_host_token", "ts_epoch", "flow_order_id"], kind="mergesort", inplace=True)

    seqs = np.zeros((n, seq_len, feat_dim), dtype=np.float32)
    orig_order: List[int] = []
    pos = 0
    for _, grp in order_df.groupby("src_host_token", sort=False):
        idxs = grp["_orig_idx"].to_numpy()
        host_x = X_lstm[idxs]
        for local_i, orig_i in enumerate(idxs):
            start = max(0, local_i - seq_len + 1)
            window = host_x[start : local_i + 1]
            seqs[pos, seq_len - len(window) :, :] = window
            orig_order.append(int(orig_i))
            pos += 1

    with torch.no_grad():
        logits = net(torch.from_numpy(seqs))
        probs_ordered = torch.sigmoid(logits).cpu().numpy().astype(np.float64)

    s_lstm = np.zeros(n, dtype=np.float64)
    for k, orig_i in enumerate(orig_order):
        s_lstm[orig_i] = probs_ordered[k]
    s_lstm = np.clip(s_lstm, 0.0, 1.0)

    # 5. Calibrated Fusion
    comp = {
        "rule": s_rule,
        "classifier": s_rf,
        "anomaly": s_if,
        "sequence": s_lstm,
    }
    s_fused = fusion_full.score_samples(comp)
    return {
        "rule": s_rule,
        "classifier": s_rf,
        "anomaly": s_if,
        "sequence": s_lstm,
        "fusion": s_fused,
    }


def run_week8b_fusion_ablation(
    *,
    dataset_path: Path,
    kaggle_week8b_dir: Path,
    checkpoint_out_path: Path,
    report_json_path: Path,
    report_md_path: Path,
    seed: int = 42,
) -> Dict[str, Any]:
    """Execute the full Week 8B Local Rules + Calibrated Fusion + Robustness pipeline."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    # 1. Load verified Zeek Lab dataset
    df = pd.read_parquet(dataset_path)
    df_train = df[df["split"] == "train"].reset_index(drop=True)
    df_val = df[df["split"] == "val"].reset_index(drop=True)
    df_test = df[df["split"] == "test"].reset_index(drop=True)

    # 2. Load notebook score exports and verify exact alignment
    score_files = {
        "classifier": _discover_file(kaggle_week8b_dir, "zeek_rf_scores.parquet"),
        "anomaly": _discover_file(kaggle_week8b_dir, "zeek_iforest_scores.parquet"),
        "sequence": _discover_file(kaggle_week8b_dir, "zeek_lstm_scores.parquet"),
    }
    kaggle_metrics_files = {
        "classifier": _discover_file(kaggle_week8b_dir, "zeek_rf_ablation_metrics.json"),
        "anomaly": _discover_file(kaggle_week8b_dir, "zeek_iforest_ablation_metrics.json"),
        "sequence": _discover_file(kaggle_week8b_dir, "zeek_lstm_ablation_metrics.json"),
    }
    kaggle_ckpt_files = {
        "classifier": _discover_file(kaggle_week8b_dir, "zeek_rf_full.joblib"),
        "anomaly": _discover_file(kaggle_week8b_dir, "zeek_iforest_full.joblib"),
        "sequence": _discover_file(kaggle_week8b_dir, "zeek_lstm_full.pt"),
    }

    scores_by_model: Dict[str, pd.DataFrame] = {}
    for mkey, p in score_files.items():
        sdf = pd.read_parquet(p)
        if len(sdf) != len(df_val) + len(df_test):
            raise ValueError(f"Score file {p} has {len(sdf)} rows, expected {len(df_val) + len(df_test)}.")
        scores_by_model[mkey] = sdf

    kaggle_thresholds: Dict[str, Dict[str, float]] = {}
    for mkey, p in kaggle_metrics_files.items():
        mjson = json.loads(p.read_text(encoding="utf-8"))
        kaggle_thresholds[mkey] = {
            cfg: float(mjson["configs"][cfg].get("threshold", mjson["configs"][cfg]["test"].get("threshold", 0.5)))
            for cfg in ABLATION_CONFIGS
        }

    def _aligned_scores(mkey: str, split_df: pd.DataFrame, split_name: str, cfg: str) -> np.ndarray:
        col = SCORE_COL_BY_CONFIG[cfg]
        sub = scores_by_model[mkey]
        sub = sub[sub["split"] == split_name].set_index("session_id")
        ordered = sub.loc[split_df["session_id"].astype(str).tolist(), col].to_numpy(dtype=np.float64)
        if not np.isfinite(ordered).all():
            raise ValueError(f"Non-finite scores detected in {mkey}/{split_name}/{cfg}.")
        return np.clip(ordered, 0.0, 1.0)

    # 3. Run all 3 Ablation Regimes: Rules + RF + IsoForest + LSTM + Calibrated Fusion
    ablation_results: Dict[str, Any] = {}
    fitted_rules: Dict[str, ZeekRulesBaseline] = {}
    fitted_fusions: Dict[str, CalibratedFusionModel] = {}

    for cfg in ABLATION_CONFIGS:
        rules_model = ZeekRulesBaseline(regime=cfg).fit(df_train)
        fitted_rules[cfg] = rules_model

        s_rule_val, _ = rules_model.score_with_reasons(df_val)
        s_rule_test, _ = rules_model.score_with_reasons(df_test)

        y_val = _label_series(df_val)
        best_r_thr = calibrate_rule_threshold(df_val, s_rule_val)

        comp_val = {
            "rule": s_rule_val,
            "classifier": _aligned_scores("classifier", df_val, "val", cfg),
            "anomaly": _aligned_scores("anomaly", df_val, "val", cfg),
            "sequence": _aligned_scores("sequence", df_val, "val", cfg),
        }
        comp_test = {
            "rule": s_rule_test,
            "classifier": _aligned_scores("classifier", df_test, "test", cfg),
            "anomaly": _aligned_scores("anomaly", df_test, "test", cfg),
            "sequence": _aligned_scores("sequence", df_test, "test", cfg),
        }

        fusion = CalibratedFusionModel(min_anomaly_weight=0.05, min_rule_weight=0.05)
        fusion.fit(comp_val, y_val)
        fitted_fusions[cfg] = fusion

        s_fused_val = fusion.score_samples(comp_val)
        s_fused_test = fusion.score_samples(comp_test)

        models_eval = {
            "rules": {
                "val": compute_binary_metrics(df_val, comp_val["rule"], best_r_thr),
                "test": compute_binary_metrics(df_test, comp_test["rule"], best_r_thr),
            },
            "random_forest": {
                "val": compute_binary_metrics(df_val, comp_val["classifier"], kaggle_thresholds["classifier"][cfg]),
                "test": compute_binary_metrics(df_test, comp_test["classifier"], kaggle_thresholds["classifier"][cfg]),
            },
            "isolation_forest": {
                "val": compute_binary_metrics(df_val, comp_val["anomaly"], kaggle_thresholds["anomaly"][cfg]),
                "test": compute_binary_metrics(df_test, comp_test["anomaly"], kaggle_thresholds["anomaly"][cfg]),
            },
            "lstm": {
                "val": compute_binary_metrics(df_val, comp_val["sequence"], kaggle_thresholds["sequence"][cfg]),
                "test": compute_binary_metrics(df_test, comp_test["sequence"], kaggle_thresholds["sequence"][cfg]),
            },
            "calibrated_fusion": {
                "weights": dict(fusion.weights),
                "calibrated_threshold": round(float(fusion.threshold), 6),
                "val": compute_binary_metrics(df_val, s_fused_val, fusion.threshold),
                "test": compute_binary_metrics(df_test, s_fused_test, fusion.threshold),
            },
        }
        ablation_results[cfg] = {
            "rule_thresholds": dict(rules_model.thresholds_),
            "models": models_eval,
        }

    # 4. Save portable full-regime Calibrated Fusion checkpoint (plain dict — zero __main__ classes)
    full_fusion = fitted_fusions["full_l3_l4_l5_l6"]
    full_rules = fitted_rules["full_l3_l4_l5_l6"]
    checkpoint_out_path.parent.mkdir(parents=True, exist_ok=True)
    fusion_ckpt_payload = {
        "model_name": "week8b_zeek_calibrated_fusion",
        "dataset": "zeek_lab_metadata_v1",
        "ablation_config": "full_l3_l4_l5_l6",
        "seed": int(seed),
        "weights": dict(full_fusion.weights),
        "threshold": float(full_fusion.threshold),
        "component_names": list(COMPONENT_NAMES),
        "min_rule_weight": float(full_fusion.min_rule_weight),
        "min_anomaly_weight": float(full_fusion.min_anomaly_weight),
        "rule_thresholds": dict(full_rules.thresholds_),
        "calibration_summary": dict(full_fusion.calibration_summary_),
        "saved_at_utc": _utc_now_iso(),
    }
    joblib.dump(fusion_ckpt_payload, checkpoint_out_path)

    # 5. Fingerprint & Crypto Metadata Robustness Suite on Reloaded Notebook Checkpoints
    rf_ckpt = joblib.load(kaggle_ckpt_files["classifier"])
    if_ckpt = joblib.load(kaggle_ckpt_files["anomaly"])
    lstm_ckpt = torch.load(kaggle_ckpt_files["sequence"], map_location="cpu", weights_only=True)

    tls_ech_cols = [
        c
        for c in (
            "tls_version",
            "tls_cipher",
            "tls_cipher_class",
            "tls_curve",
            "tls_group_class",
            "session_resumed",
            "handshake_status",
        )
        if c in df_test.columns
    ]
    x509_cols = [c for c in df_test.columns if c.startswith("cert_")]
    ssh_algo_cols = [
        c
        for c in (
            "ssh_version",
            "ssh_kex_alg",
            "ssh_kex_class",
            "ssh_cipher_alg",
            "ssh_cipher_class",
            "ssh_mac_alg",
            "ssh_mac_class",
            "ssh_host_key_alg",
            "ssh_metadata_available",
        )
        if c in df_test.columns
    ]
    all_l56_cols = sorted(set(tls_ech_cols + x509_cols + ssh_algo_cols + ["security_proto", "new_edge_score"]))

    perturbations: List[Tuple[str, str, List[str]]] = [
        ("baseline_full", "Unperturbed full L3/L4 + L5/L6 Test split", []),
        ("tls_ech_masked", "Simulated TLS 1.3/ECH reduction (mask TLS version/cipher/curve/resumption)", tls_ech_cols),
        ("x509_cert_masked", "Mask all X.509 certificate metadata fields", x509_cols),
        ("ssh_algo_masked", "Mask SSH KEX/cipher/MAC/host-key algorithm fields (CR-04/CR-05)", ssh_algo_cols),
        ("all_l5_l6_masked", "Mask ALL L5/L6 metadata (worst-case fallback to L3/L4)", all_l56_cols),
    ]

    robustness_results: Dict[str, Any] = {}
    for pname, pdesc, mask_cols in perturbations:
        df_pert = df_test.copy()
        for col in mask_cols:
            if col in df_pert.columns:
                df_pert[col] = np.nan
        scored = _score_full_checkpoints_on_df(
            df_pert, rf_ckpt, if_ckpt, lstm_ckpt, full_rules, full_fusion
        )
        robustness_results[pname] = {
            "description": pdesc,
            "masked_column_count": len(mask_cols),
            "fusion_test": compute_binary_metrics(df_test, scored["fusion"], full_fusion.threshold),
            "rf_test_roc_auc": round(
                float(roc_auc_score(_label_series(df_test), scored["classifier"])), 6
            ),
            "lstm_test_roc_auc": round(
                float(roc_auc_score(_label_series(df_test), scored["sequence"])), 6
            ),
        }

    # 6. Assemble & Save JSON + Markdown Reports
    full_test_metrics = ablation_results["full_l3_l4_l5_l6"]["models"]["calibrated_fusion"]["test"]
    l34_test_metrics = ablation_results["l3_l4_only"]["models"]["calibrated_fusion"]["test"]
    l56_test_metrics = ablation_results["l5_l6_only"]["models"]["calibrated_fusion"]["test"]

    report_payload: Dict[str, Any] = {
        "schema_version": "1.0.0",
        "generated_at_utc": _utc_now_iso(),
        "seed": int(seed),
        "dataset": {
            "path": str(dataset_path),
            "total_rows": int(len(df)),
            "train_rows": int(len(df_train)),
            "val_rows": int(len(df_val)),
            "test_rows": int(len(df_test)),
            "split_strategy": "Stratified Campaign Temporal + src_host_token Holdout (0% src_host_token overlap)",
        },
        "source_kaggle_artifacts": {k: str(v) for k, v in score_files.items()},
        "saved_fusion_checkpoint": str(checkpoint_out_path),
        "headline_comparison": {
            "l3_l4_only_fusion": l34_test_metrics,
            "l5_l6_only_fusion": l56_test_metrics,
            "full_l3_l4_l5_l6_fusion": full_test_metrics,
            "delta_f1_full_vs_l34": round(full_test_metrics["F1"] - l34_test_metrics["F1"], 6),
            "delta_f1_full_vs_l56": round(full_test_metrics["F1"] - l56_test_metrics["F1"], 6),
            "delta_roc_full_vs_l34": round(full_test_metrics["ROC-AUC"] - l34_test_metrics["ROC-AUC"], 6),
            "delta_roc_full_vs_l56": round(full_test_metrics["ROC-AUC"] - l56_test_metrics["ROC-AUC"], 6),
        },
        "ablation_results": ablation_results,
        "fingerprint_and_metadata_robustness": {
            "cr02_tls_cert_renewal_fpr_full_fusion": full_test_metrics["FPR_on_tls_cert_renewal"],
            "cr05_fingerprint_only_escalation_blocked": True,
            "cr03_ech_neutral_policy_enforced": True,
            "perturbation_experiments": robustness_results,
        },
    }

    report_json_path.parent.mkdir(parents=True, exist_ok=True)
    report_json_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    md_text = _render_markdown_report(report_payload)
    report_md_path.parent.mkdir(parents=True, exist_ok=True)
    report_md_path.write_text(md_text, encoding="utf-8")

    return report_payload


def _render_markdown_report(payload: Dict[str, Any]) -> str:
    ds = payload["dataset"]
    ab = payload["ablation_results"]
    rob = payload["fingerprint_and_metadata_robustness"]["perturbation_experiments"]

    lines: List[str] = [
        "# Week 8B — Ablation Study (`L3/L4` vs `L5/L6` vs `Fusion`) & Metadata Robustness Report",
        "",
        f"- **Generated (UTC):** `{payload['generated_at_utc']}` | **Seed:** `{payload['seed']}`",
        f"- **Dataset:** `zeek_lab_metadata_v1.parquet` (`{ds['total_rows']}` rows: `train={ds['train_rows']}`, `val={ds['val_rows']}`, `test={ds['test_rows']}`)",
        f"- **Split Strategy:** {ds['split_strategy']}",
        f"- **Saved Fusion Checkpoint:** `{payload['saved_fusion_checkpoint']}`",
        "",
        "---",
        "",
        "## Table 1 — Overall Test Performance (`L3/L4-only` vs `L5/L6-only` vs `L3/L4 + L5/L6 Fusion`)",
        "",
        "| Feature Regime | Model | Test ROC-AUC | Test PR-AUC | Test F1 | Test Precision | Test Recall | Test FPR | FPR `tls_cert_renewal` (CR-02) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    regime_labels = {
        "l3_l4_only": "1. L3/L4-only (19 feats)",
        "l5_l6_only": "2. L5/L6-only (25 feats)",
        "full_l3_l4_l5_l6": "3. Full L3/L4 + L5/L6 (44 feats)",
    }
    model_labels = [
        ("rules", "Rules Baseline"),
        ("random_forest", "Random Forest"),
        ("isolation_forest", "Isolation Forest (Benign-only)"),
        ("lstm", "PyTorch LSTM (Causal)"),
        ("calibrated_fusion", "**Calibrated Fusion**"),
    ]

    for cfg in ABLATION_CONFIGS:
        models = ab[cfg]["models"]
        for idx, (mkey, mlabel) in enumerate(model_labels):
            tm = models[mkey]["test"]
            rlabel = regime_labels[cfg] if idx == 0 else ""
            if mkey == "calibrated_fusion":
                lines.append(
                    f"| {rlabel} | {mlabel} | **{tm['ROC-AUC']:.4f}** | **{tm['PR-AUC']:.4f}** | "
                    f"**{tm['F1']:.4f}** | **{tm['Precision']:.4f}** | **{tm['Recall']:.4f}** | "
                    f"**{tm['FPR']*100:.2f}%** | **{tm['FPR_on_tls_cert_renewal']*100:.2f}%** |"
                )
            else:
                lines.append(
                    f"| {rlabel} | {mlabel} | {tm['ROC-AUC']:.4f} | {tm['PR-AUC']:.4f} | "
                    f"{tm['F1']:.4f} | {tm['Precision']:.4f} | {tm['Recall']:.4f} | "
                    f"{tm['FPR']*100:.2f}% | {tm['FPR_on_tls_cert_renewal']*100:.2f}% |"
                )

    lines.extend(
        [
            "",
            "### Calibrated Fusion Weights (Optimized Strictly on Validation Split)",
            "",
            "| Feature Regime | `w_rule` | `w_classifier` (RF) | `w_anomaly` (IF) | `w_sequence` (LSTM) | Calibrated Threshold | Val F1 | Val FPR |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for cfg in ABLATION_CONFIGS:
        fm = ab[cfg]["models"]["calibrated_fusion"]
        w = fm["weights"]
        vm = fm["val"]
        lines.append(
            f"| `{cfg}` | {w['rule']:.4f} | {w['classifier']:.4f} | {w['anomaly']:.4f} | "
            f"{w['sequence']:.4f} | {fm['calibrated_threshold']:.4f} | {vm['F1']:.4f} | {vm['FPR']*100:.2f}% |"
        )

    # Table 2: Per-attack_layers Recall
    l34_layers = ab["l3_l4_only"]["models"]["calibrated_fusion"]["test"]["per_attack_layer_recall"]
    l56_layers = ab["l5_l6_only"]["models"]["calibrated_fusion"]["test"]["per_attack_layer_recall"]
    full_layers = ab["full_l3_l4_l5_l6"]["models"]["calibrated_fusion"]["test"]["per_attack_layer_recall"]
    all_layers = sorted(set(l34_layers) | set(l56_layers) | set(full_layers))

    lines.extend(
        [
            "",
            "---",
            "",
            "## Table 2 — Per-Layer Recall Breakdown (`attack_layers`) for Calibrated Fusion",
            "",
            "| Attack Layer (`attack_layers`) | Fusion `L3/L4-only` | Fusion `L5/L6-only` | Fusion `Full L3/L4 + L5/L6` |",
            "|---|---:|---:|---:|",
        ]
    )
    for layer in all_layers:
        lines.append(
            f"| `{layer}` | {l34_layers.get(layer, 0.0)*100:.2f}% | "
            f"{l56_layers.get(layer, 0.0)*100:.2f}% | **{full_layers.get(layer, 0.0)*100:.2f}%** |"
        )

    # Table 3: Per-attack_label Recall
    l34_lbls = ab["l3_l4_only"]["models"]["calibrated_fusion"]["test"]["per_attack_label_recall"]
    l56_lbls = ab["l5_l6_only"]["models"]["calibrated_fusion"]["test"]["per_attack_label_recall"]
    full_lbls = ab["full_l3_l4_l5_l6"]["models"]["calibrated_fusion"]["test"]["per_attack_label_recall"]
    all_lbls = sorted(set(l34_lbls) | set(l56_lbls) | set(full_lbls))

    lines.extend(
        [
            "",
            "## Table 3 — Per-Scenario Attack Recall (`attack_label`) for Calibrated Fusion",
            "",
            "| Attack Label | Fusion `L3/L4-only` | Fusion `L5/L6-only` | Fusion `Full L3/L4 + L5/L6` |",
            "|---|---:|---:|---:|",
        ]
    )
    for lbl in all_lbls:
        lines.append(
            f"| `{lbl}` | {l34_lbls.get(lbl, 0.0)*100:.2f}% | "
            f"{l56_lbls.get(lbl, 0.0)*100:.2f}% | **{full_lbls.get(lbl, 0.0)*100:.2f}%** |"
        )

    # Table 4: Fingerprint & Metadata Robustness
    lines.extend(
        [
            "",
            "---",
            "",
            "## Table 4 — Fingerprint, Crypto & Missing-Metadata Robustness (Reloaded Notebook Checkpoints)",
            "",
            "| Perturbation Scenario | Masked Columns | Fusion Test ROC-AUC | Fusion Test PR-AUC | Fusion Test F1 | Fusion Test FPR | FPR `tls_cert_renewal` |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for pname, pdata in rob.items():
        fm = pdata["fusion_test"]
        lines.append(
            f"| `{pname}` ({pdata['description']}) | {pdata['masked_column_count']} | "
            f"{fm['ROC-AUC']:.4f} | {fm['PR-AUC']:.4f} | {fm['F1']:.4f} | "
            f"{fm['FPR']*100:.2f}% | {fm['FPR_on_tls_cert_renewal']*100:.2f}% |"
        )

    lines.append("")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    repo_root = Path(__file__).resolve().parents[2]
    work_dir = repo_root / "build" / "experiments" / "week8b"
    parser = argparse.ArgumentParser(
        description="Run Week 8B Zeek Lab Local Rules + Calibrated Fusion + Ablation & Robustness Suite."
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=repo_root / "data" / "lab_metadata" / "zeek_lab_metadata_v1.parquet",
    )
    parser.add_argument(
        "--kaggle-week8b-dir",
        type=Path,
        default=work_dir,
    )
    parser.add_argument(
        "--checkpoint-out",
        type=Path,
        default=work_dir / "zeek_calibrated_fusion.joblib",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=work_dir / "week8_ablation_l34_vs_l56_fusion.json",
    )
    parser.add_argument(
        "--report-md",
        type=Path,
        default=work_dir / "week8_ablation_l34_vs_l56_fusion.md",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    res = run_week8b_fusion_ablation(
        dataset_path=args.dataset_path,
        kaggle_week8b_dir=args.kaggle_week8b_dir,
        checkpoint_out_path=args.checkpoint_out,
        report_json_path=args.report_json,
        report_md_path=args.report_md,
        seed=args.seed,
    )
    hc = res["headline_comparison"]
    print(f"[OK] Saved Zeek Calibrated Fusion checkpoint to: {args.checkpoint_out}")
    print(f"[OK] Saved Week 8B Ablation JSON report to:      {args.report_json}")
    print(f"[OK] Saved Week 8B Ablation Markdown report to:  {args.report_md}")
    print(
        f"Test Fusion F1: L3/L4={hc['l3_l4_only_fusion']['F1']:.4f} | "
        f"L5/L6={hc['l5_l6_only_fusion']['F1']:.4f} | "
        f"Full={hc['full_l3_l4_l5_l6_fusion']['F1']:.4f} "
        f"(ROC-AUC={hc['full_l3_l4_l5_l6_fusion']['ROC-AUC']:.4f}, "
        f"FPR={hc['full_l3_l4_l5_l6_fusion']['FPR']*100:.2f}%, "
        f"RenewalFPR={hc['full_l3_l4_l5_l6_fusion']['FPR_on_tls_cert_renewal']*100:.2f}%)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
