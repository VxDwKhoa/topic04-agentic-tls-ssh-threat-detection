"""
Automated verification tests for Week 8B Zeek Metadata-Only Ablation Notebooks:
- `week8b_zeek_random_forest.ipynb`
- `week8b_zeek_isolation_forest.ipynb`
- `week8b_zeek_lstm.ipynb`

Verifies:
1. 1:1 mirror parity between `D:\\Crypto\\DoAn\\Notebook\\` and `experiments\\`
2. nbformat v4 validity, OOP class separation, Kaggle recursive input scan + local fallback
3. Disjoint `l3_l4_only` vs `l5_l6_only` features, exclusion of 9 GT + 17 Context cols, No-L7 / No-IP audit
4. Train-only preprocessing & `baseline_fp_prevalence`, LSTM causal per-host sequence isolation
5. Headless end-to-end execution into temporary output dir, full-only portable checkpoints,
   zero `__main__` pickles, `weights_only=True` `.pt` load + reload prediction parity,
   metrics JSON contract, and 775-row scores Parquet contract.
"""

from __future__ import annotations

import ast
import json
import os
import zlib
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import nbformat
import numpy as np
import pandas as pd
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
NOTEBOOK_DIR = WORKSPACE_ROOT / "Notebook"
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
ZEEK_PARQUET_PATH = REPO_ROOT / "data" / "lab_metadata" / "zeek_lab_metadata_v1.parquet"

WEEK8B_SPECS: Dict[str, Dict[str, Any]] = {
    "rf": {
        "nb_name": "week8b_zeek_random_forest.ipynb",
        "ckpt_name": "zeek_rf_full.joblib",
        "metrics_name": "zeek_rf_ablation_metrics.json",
        "scores_name": "zeek_rf_scores.parquet",
        "model_cls": "ZeekRandomForestModel",
    },
    "iforest": {
        "nb_name": "week8b_zeek_isolation_forest.ipynb",
        "ckpt_name": "zeek_iforest_full.joblib",
        "metrics_name": "zeek_iforest_ablation_metrics.json",
        "scores_name": "zeek_iforest_scores.parquet",
        "model_cls": "ZeekIsolationForestModel",
    },
    "lstm": {
        "nb_name": "week8b_zeek_lstm.ipynb",
        "ckpt_name": "zeek_lstm_full.pt",
        "metrics_name": "zeek_lstm_ablation_metrics.json",
        "scores_name": "zeek_lstm_scores.parquet",
        "model_cls": "ZeekLSTMModel",
    },
}

EXPECTED_GROUND_TRUTH_COLS = {
    "label",
    "attack_family",
    "attack_label",
    "attack_layers",
    "attack_mapping",
    "attack_mapping_candidate",
    "attack_mapping_status",
    "ground_truth_source",
    "scenario_id",
}

EXPECTED_CONTEXT_COLS = {
    "session_id",
    "event_id",
    "flow_order_id",
    "window_id",
    "raw_window_id",
    "time_bucket",
    "ts_start",
    "ts_epoch",
    "src_host_token",
    "dst_host_token",
    "episode",
    "evidence_scope",
    "split",
    "split_cohort",
    "src_role",
    "dst_role",
    "proto_name",
}

EXPECTED_SCORE_COLUMNS = [
    "session_id",
    "split",
    "Label",
    "attack_label",
    "attack_layers",
    "scenario_id",
    "score_l3_l4",
    "score_l5_l6",
    "score_full",
]


def _read_code_cells(nb_path: Path) -> List[str]:
    nb = nbformat.read(str(nb_path), as_version=4)
    return [c.source for c in nb.cells if c.cell_type == "code"]


def _exec_notebook_cells(
    nb_path: Path,
    cell_indices: Tuple[int, ...],
    extra_ns: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    nb = nbformat.read(str(nb_path), as_version=4)
    ns: Dict[str, Any] = dict(extra_ns or {})
    for idx in cell_indices:
        exec(compile(nb.cells[idx].source, f"{nb_path.name}:cell_{idx}", "exec"), ns)
    return ns


@pytest.mark.parametrize("key", list(WEEK8B_SPECS.keys()))
def test_week8b_notebooks_exist_valid_nbformat_oop_and_mirror_parity(key: str) -> None:
    nb_name = WEEK8B_SPECS[key]["nb_name"]
    exp_path = EXPERIMENTS_DIR / nb_name
    assert exp_path.is_file(), f"Missing experiments notebook: {exp_path}"

    nb_exp = nbformat.read(str(exp_path), as_version=4)
    nbformat.validate(nb_exp)

    code_cells = [c for c in nb_exp.cells if c.cell_type == "code" and c.source.strip()]
    assert len(code_cells) >= 8, f"{nb_name} must have >= 8 non-empty code cells"

    cells_with_classes: List[List[str]] = []
    for cell in code_cells:
        cleaned = "\n".join(line for line in cell.source.splitlines() if not line.lstrip().startswith(("!", "%")))
        tree = ast.parse(cleaned)
        classes = [n.name for n in tree.body if isinstance(n, ast.ClassDef)]
        if classes:
            cells_with_classes.append(classes)
    assert len(cells_with_classes) >= 4, f"{nb_name} must define OOP classes across >= 4 code cells"

    full_code = "\n".join(c.source for c in code_cells)
    assert "train_test_split" not in full_code, f"{nb_name} must never use random train_test_split"
    assert "/kaggle/input" in full_code and "zeek_lab_metadata_v1.parquet" in full_code
    assert "42" in full_code and "set_global_seed" in full_code

    if NOTEBOOK_DIR.is_dir():
        pri_path = NOTEBOOK_DIR / nb_name
        assert pri_path.is_file(), f"Missing primary notebook: {pri_path}"
        assert pri_path.read_bytes() == exp_path.read_bytes(), f"1:1 byte parity mismatch for {nb_name}"


def test_week8b_path_resolver_kaggle_recursive_and_local_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    nb_path = EXPERIMENTS_DIR / WEEK8B_SPECS["rf"]["nb_name"]
    nb = nbformat.read(str(nb_path), as_version=4)
    src_lines = nb.cells[2].source.splitlines()
    cut_idx = next(i for i, line in enumerate(src_lines) if line.startswith("CONFIG = "))
    ns: Dict[str, Any] = {}
    exec(compile("\n".join(src_lines[:cut_idx]), "cell2_defs", "exec"), ns)

    kaggle_root = tmp_path / "kaggle" / "input"
    nested_dir = kaggle_root / "some-user-slug" / "nested-folder"
    nested_dir.mkdir(parents=True)
    target = nested_dir / "zeek_lab_metadata_v1.parquet"
    target.write_bytes(b"placeholder")

    found = ns["PathResolver"]._scan_kaggle_input(kaggle_root)
    assert found == target

    out_tmp = tmp_path / "out_dir"
    monkeypatch.setenv("TOPIC04_DATA_DIR", str(ZEEK_PARQUET_PATH))
    monkeypatch.setenv("TOPIC04_WEEK8B_OUTPUT_DIR", str(out_tmp))
    resolved = ns["PathResolver"].resolve(ns["ExperimentConfig"](seed=42))
    assert resolved["dataset_path"] == ZEEK_PARQUET_PATH
    assert resolved["output_dir"] == out_tmp
    assert out_tmp.is_dir()


@pytest.mark.parametrize("key", list(WEEK8B_SPECS.keys()))
def test_week8b_disjoint_features_privacy_and_split_integrity(
    key: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nb_path = EXPERIMENTS_DIR / WEEK8B_SPECS[key]["nb_name"]
    monkeypatch.setenv("TOPIC04_DATA_DIR", str(ZEEK_PARQUET_PATH))
    monkeypatch.setenv("TOPIC04_WEEK8B_OUTPUT_DIR", str(tmp_path / f"out_{key}"))

    ns = _exec_notebook_cells(nb_path, (2, 4))
    l34 = set(ns["L3_L4_FEATURES"])
    l56 = set(ns["L5_L6_FEATURES"])
    full = set(ns["FULL_FEATURES"])

    assert len(ns["L3_L4_FEATURES"]) == 19
    assert len(ns["L5_L6_FEATURES"]) == 25
    assert len(ns["FULL_FEATURES"]) == 44
    assert l34.isdisjoint(l56)
    assert full == (l34 | l56)
    assert full.isdisjoint(EXPECTED_GROUND_TRUTH_COLS)
    assert full.isdisjoint(EXPECTED_CONTEXT_COLS)
    assert set(ns["GROUND_TRUTH_COLUMNS"]) == EXPECTED_GROUND_TRUTH_COLS
    assert set(ns["CONTEXT_COLUMNS"]) == EXPECTED_CONTEXT_COLS

    splits = ns["splits"]
    assert len(splits["train"]) == 2072
    assert len(splits["val"]) == 402
    assert len(splits["test"]) == 373

    tr_h = set(splits["train"]["src_host_token"].astype(str))
    va_h = set(splits["val"]["src_host_token"].astype(str))
    te_h = set(splits["test"]["src_host_token"].astype(str))
    assert tr_h.isdisjoint(va_h) and tr_h.isdisjoint(te_h) and va_h.isdisjoint(te_h)

    loader = ns["data_loader"]
    df_sample = splits["train"].iloc[:20].copy()

    # Raw IPv4 / IPv6 rejection
    df_bad_ip = df_sample.copy()
    df_bad_ip.loc[0, "src_host_token"] = "192.168.1.10"
    with pytest.raises(ValueError, match="Privacy Validator FAILED"):
        loader.validate_dataframe_privacy(df_bad_ip, "bad_ip")

    df_bad_ip6 = df_sample.copy()
    df_bad_ip6.loc[0, "dst_host_token"] = "2001:0db8:85a3:0000:0000:8a2e:0370:7334"
    with pytest.raises(ValueError, match="Privacy Validator FAILED"):
        loader.validate_dataframe_privacy(df_bad_ip6, "bad_ip6")

    # Forbidden L7 rejection while valid ssh_kex_class remains allowed
    for bad_col in ("http_body", "ssh_command", "ssh_keystroke_count", "decrypted_payload", "raw_sni", "l7_proto"):
        df_bad = df_sample.copy()
        df_bad[bad_col] = "forbidden"
        with pytest.raises(ValueError, match="Privacy Validator FAILED"):
            loader.validate_dataframe_privacy(df_bad, f"bad_{bad_col}")


def test_week8b_transformer_train_only_baseline_fp_prevalence_no_leakage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nb_path = EXPERIMENTS_DIR / WEEK8B_SPECS["rf"]["nb_name"]
    monkeypatch.setenv("TOPIC04_DATA_DIR", str(ZEEK_PARQUET_PATH))
    monkeypatch.setenv("TOPIC04_WEEK8B_OUTPUT_DIR", str(tmp_path / "out_tf"))

    ns = _exec_notebook_cells(nb_path, (2, 4, 6))
    splits = ns["splits"]
    TransformerCls = ns["ZeekFeatureTransformer"]

    tf1 = TransformerCls(ns["L5_L6_FEATURES"]).fit(splits["train"])
    X_val_1 = tf1.transform(splits["val"])

    # Mutate val with unseen crypto profile; refitting on train must be unaffected and unseen maps to 0.0
    df_val_unseen = splits["val"].iloc[:2].copy().reset_index(drop=True)
    df_val_unseen["tls_cipher_class"] = "UNSEEN_CIPHER_XYZ"
    X_unseen = tf1.transform(df_val_unseen)
    assert np.all(np.isfinite(X_unseen)) and X_unseen.dtype == np.float32

    # Check raw baseline_fp_prevalence lookup gives 0.0 for unseen profile
    keys_unseen = tf1._profile_keys(df_val_unseen, tf1.crypto_profile_cols)
    assert all(tf1.crypto_profile_prevalence_.get(k, 0.0) == 0.0 for k in keys_unseen)

    # JSON round-trip state parity
    state = tf1.get_state()
    json_str = json.dumps(state, allow_nan=False)
    tf2 = TransformerCls.from_state(json.loads(json_str))
    X_val_2 = tf2.transform(splits["val"])
    assert np.allclose(X_val_1, X_val_2, atol=1e-7)


def test_week8b_lstm_causal_sequences_no_future_or_cross_host_leakage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nb_path = EXPERIMENTS_DIR / WEEK8B_SPECS["lstm"]["nb_name"]
    monkeypatch.setenv("TOPIC04_DATA_DIR", str(ZEEK_PARQUET_PATH))
    monkeypatch.setenv("TOPIC04_WEEK8B_OUTPUT_DIR", str(tmp_path / "out_lstm_seq"))

    ns = _exec_notebook_cells(nb_path, (2, 4, 6, 8))
    splits = ns["splits"]
    tf = ns["_smoke_tf"]
    SeqDsCls = ns["ZeekCausalSequenceDataset"]

    df_val = splits["val"].copy().reset_index(drop=True)
    ds_orig = SeqDsCls(df_val, tf, seq_len=8)
    assert len(ds_orig) == 402
    assert ds_orig.X.shape[1] == 8

    # Pick a host with >= 3 flows, find its earliest flow and latest flow in original df_val
    counts = df_val["src_host_token"].value_counts()
    short_host = counts[counts == 3].index[0]
    host_rows = (
        df_val[df_val["src_host_token"] == short_host]
        .sort_values(["ts_epoch", "flow_order_id"], kind="mergesort")
    )
    first_idx = int(host_rows.index[0])
    last_idx = int(host_rows.index[-1])

    # Modify the LAST flow of that host; the FIRST flow's causal window must stay bit-for-bit identical
    df_perturbed = df_val.copy()
    df_perturbed.loc[last_idx, "orig_bytes"] = 99999999
    ds_pert = SeqDsCls(df_perturbed, tf, seq_len=8)
    assert torch.equal(ds_orig.X[first_idx], ds_pert.X[first_idx])

    # Every other host's sequences must also remain bit-for-bit identical
    other_idx = int(df_val[df_val["src_host_token"] != short_host].index[0])
    assert torch.equal(ds_orig.X[other_idx], ds_pert.X[other_idx])


@pytest.fixture(scope="module")
def executed_week8b_artifacts(tmp_path_factory: pytest.TempPathFactory) -> Dict[str, Dict[str, Any]]:
    from nbconvert.preprocessors import ExecutePreprocessor

    out_dir = tmp_path_factory.mktemp("week8b_headless")
    results: Dict[str, Dict[str, Any]] = {}

    env_backup = {
        "TOPIC04_DATA_DIR": os.environ.get("TOPIC04_DATA_DIR"),
        "TOPIC04_WEEK8B_OUTPUT_DIR": os.environ.get("TOPIC04_WEEK8B_OUTPUT_DIR"),
    }
    try:
        os.environ["TOPIC04_DATA_DIR"] = str(ZEEK_PARQUET_PATH)
        os.environ["TOPIC04_WEEK8B_OUTPUT_DIR"] = str(out_dir)

        for key, spec in WEEK8B_SPECS.items():
            nb_path = EXPERIMENTS_DIR / spec["nb_name"]
            nb = nbformat.read(str(nb_path), as_version=4)
            ep = ExecutePreprocessor(timeout=300, kernel_name="python3")
            ep.preprocess(nb, {"metadata": {"path": str(nb_path.parent)}})

            text_chunks: List[str] = []
            png_count = 0
            for idx, cell in enumerate(nb.cells):
                if cell.cell_type != "code":
                    continue
                for out in cell.get("outputs", []):
                    assert out.get("output_type") != "error", f"{spec['nb_name']} cell {idx} errored: {out}"
                    if out.get("output_type") == "stream":
                        text_chunks.append(out.get("text", ""))
                    elif out.get("output_type") == "display_data" and "image/png" in out.get("data", {}):
                        png_count += 1

            results[key] = {
                "out_dir": out_dir,
                "stdout": "\n".join(text_chunks),
                "png_count": png_count,
                "nb_path": nb_path,
            }
    finally:
        for k, v in env_backup.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    return results


@pytest.mark.parametrize("key", list(WEEK8B_SPECS.keys()))
def test_week8b_headless_execution_outputs_checkpoints_and_parity(
    key: str,
    executed_week8b_artifacts: Dict[str, Dict[str, Any]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TOPIC04_DATA_DIR", str(ZEEK_PARQUET_PATH))
    monkeypatch.setenv("TOPIC04_WEEK8B_OUTPUT_DIR", str(tmp_path / f"reload_{key}"))
    spec = WEEK8B_SPECS[key]
    res = executed_week8b_artifacts[key]
    out_dir: Path = res["out_dir"]
    stdout: str = res["stdout"]

    # 1. Rendered visual plot and summary tables
    assert res["png_count"] >= 1, f"{spec['nb_name']} produced no rendered PNG plots"
    assert "ABLATION SUMMARY TABLE (VAL & TEST)" in stdout
    assert "TEST RECALL BY ATTACK LAYER" in stdout
    assert "TEST RECALL BY ATTACK LABEL" in stdout

    # 2. Only full_l3_l4_l5_l6 checkpoint saved (never l3_l4_only / l5_l6_only)
    ckpt_path = out_dir / spec["ckpt_name"]
    assert ckpt_path.is_file(), f"Missing full checkpoint: {ckpt_path}"
    for p in out_dir.iterdir():
        lname = p.name.lower()
        if lname.endswith((".joblib", ".pt", ".pkl")):
            assert "l3_l4_only" not in lname and "l5_l6_only" not in lname, f"Unexpected ablation ckpt: {p}"

    # 3. Metrics JSON contract
    metrics_path = out_dir / spec["metrics_name"]
    assert metrics_path.is_file()
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["seed"] == 42
    assert "versions" in metrics and "scikit-learn" in metrics["versions"] and "torch" in metrics["versions"]
    assert set(metrics["configs"].keys()) == {"l3_l4_only", "l5_l6_only", "full_l3_l4_l5_l6"}

    for cfg_name in ("l3_l4_only", "l5_l6_only", "full_l3_l4_l5_l6"):
        cfg = metrics["configs"][cfg_name]
        assert len(cfg["feature_columns"]) > 0
        for split_name in ("val", "test"):
            sm = cfg[split_name]
            for metric_key in ("ROC-AUC", "PR-AUC", "F1", "Precision", "Recall", "FPR", "FPR_on_tls_cert_renewal"):
                assert metric_key in sm and np.isfinite(sm[metric_key])
            assert set(sm["per_attack_layers_recall"].keys()) == {"L3/L4", "L5/L6", "L3/L4|L5/L6"}
            assert len(sm["per_attack_label_recall"]) == 8

    # 4. Scores Parquet contract (775 rows = 402 val + 373 test)
    scores_path = out_dir / spec["scores_name"]
    assert scores_path.is_file()
    scores_df = pd.read_parquet(scores_path)
    assert list(scores_df.columns) == EXPECTED_SCORE_COLUMNS
    assert len(scores_df) == 775
    assert scores_df["split"].value_counts().to_dict() == {"val": 402, "test": 373}
    assert set(scores_df["Label"].unique()).issubset({0, 1})

    df_src = pd.read_parquet(ZEEK_PARQUET_PATH)
    expected_val_test = df_src[df_src["split"].isin(["val", "test"])]
    assert set(scores_df["session_id"]) == set(expected_val_test["session_id"])

    for sc_col in ("score_l3_l4", "score_l5_l6", "score_full"):
        vals = scores_df[sc_col].to_numpy(dtype=np.float64)
        assert np.all(np.isfinite(vals))
        assert np.all((vals >= 0.0) & (vals <= 1.0))

    # 5. Portable checkpoint reload & prediction parity against score_full on test
    df_test = df_src[df_src["split"] == "test"].reset_index(drop=True)
    test_scores_exported = scores_df[scores_df["split"] == "test"]["score_full"].to_numpy(dtype=np.float64)

    if key in ("rf", "iforest"):
        raw = ckpt_path.read_bytes()
        try:
            uncompressed = zlib.decompress(raw)
        except zlib.error:
            uncompressed = raw
        assert b"__main__" not in uncompressed, f"Found __main__ pickle reference in {ckpt_path}"

        payload = joblib.load(ckpt_path)
        assert payload["ablation_config"] == "full_l3_l4_l5_l6"
        assert "estimator" in payload and "transformer_state" in payload
        ns = _exec_notebook_cells(res["nb_path"], (2, 4, 6, 10))
        tf = ns["ZeekFeatureTransformer"].from_state(payload["transformer_state"])
        model = ns[spec["model_cls"]].from_checkpoint(payload)
        reloaded_scores = model.predict_scores(tf.transform(df_test))
        assert np.allclose(test_scores_exported, reloaded_scores, atol=1e-6)
    else:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        assert payload["ablation_config"] == "full_l3_l4_l5_l6"
        assert all(isinstance(v, torch.Tensor) and not v.is_cuda for v in payload["model_state_dict"].values())
        ns = _exec_notebook_cells(res["nb_path"], (2, 4, 6, 8, 10))
        tf = ns["ZeekFeatureTransformer"].from_state(payload["transformer_state"])
        model = ns["ZeekLSTMModel"].from_checkpoint(payload, device="cpu")
        seq_ds = ns["ZeekCausalSequenceDataset"](df_test, tf, seq_len=model.seq_len)
        reloaded_scores = model.predict_scores(seq_ds, batch_size=128)
        assert np.allclose(test_scores_exported, reloaded_scores, atol=1e-5)
