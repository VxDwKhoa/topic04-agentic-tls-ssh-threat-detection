"""
Unit, privacy, integrity, split, and Week 9-10 integration tests for the
Topic 04 Weeks 3-4 Zeek Lab metadata pipeline.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data.schemas.privacy_validator import validate_dataframe_privacy
from src.agent import ScopePolicyGuard, ThreatHuntingAgent
from src.features.zeek_lab_loader import (
    FUSION_ZEEK_FEATURE_COLUMNS,
    L3_L4_ZEEK_FEATURE_COLUMNS,
    L5_L6_ZEEK_FEATURE_COLUMNS,
    ZeekLabLoader,
    compute_sha256,
    main as zeek_cli_main,
)
from src.hunting.schemas import GROUND_TRUTH_COLUMNS
from src.models.rules_baseline import RulesBaselineModel

REPO_ROOT = Path(__file__).resolve().parents[1]
LAB_DIR = REPO_ROOT / "data" / "lab_metadata"
MANIFEST_PATH = REPO_ROOT / "data" / "manifests" / "scenario_manifest.csv"
SCHEMA_ALLOWLIST_PATH = REPO_ROOT / "data" / "schemas" / "schema_allowlist.json"
PARQUET_PATH = LAB_DIR / "zeek_lab_metadata_v1.parquet"
SCHEMA_JSON_PATH = LAB_DIR / "schema.json"
PRIVACY_AUDIT_PATH = LAB_DIR / "privacy_audit_zeek_lab.json"
README_PATH = LAB_DIR / "README.md"
SOURCE_DATASET_DIR = Path(r"D:\Crypto\dataset\dataset")


def test_raw_artifacts_sha256_match_source_and_schema() -> None:
    expected_files = {
        "conn.json": LAB_DIR / "conn.json",
        "ssl.json": LAB_DIR / "ssl.json",
        "x509.json": LAB_DIR / "x509.json",
        "ssh.json": LAB_DIR / "ssh.json",
        "scenario_manifest.csv": MANIFEST_PATH,
    }
    for name, path in expected_files.items():
        assert path.is_file(), f"Missing packaged Zeek Lab artifact: {path}"

    assert SCHEMA_JSON_PATH.is_file(), f"Missing schema.json: {SCHEMA_JSON_PATH}"
    schema_data = json.loads(SCHEMA_JSON_PATH.read_text(encoding="utf-8"))
    checksums = schema_data["sha256_checksums"]

    for name, path in expected_files.items():
        actual_hash = compute_sha256(path)
        assert actual_hash == checksums[name], f"SHA-256 mismatch vs schema.json for {name}"

    assert compute_sha256(PARQUET_PATH) == checksums["zeek_lab_metadata_v1.parquet"]

    if SOURCE_DATASET_DIR.is_dir():
        source_map = {
            "conn.json": SOURCE_DATASET_DIR / "conn.json",
            "ssl.json": SOURCE_DATASET_DIR / "ssl.json",
            "x509.json": SOURCE_DATASET_DIR / "x509.json",
            "ssh.json": SOURCE_DATASET_DIR / "ssh.json",
            "scenario_manifest.csv": SOURCE_DATASET_DIR / "manifest.csv",
        }
        for name, src_path in source_map.items():
            assert expected_files[name].read_bytes().replace(b"\r\n", b"\n") == src_path.read_bytes().replace(b"\r\n", b"\n")

    # Reference sensor profile is now present.
    assert "Log::disable_stream" in (REPO_ROOT / "sensors" / "local.zeek").read_text()
    readme_text = README_PATH.read_text(encoding="utf-8").lower()
    assert "sensors/local.zeek" in readme_text
    assert "reference profile" in readme_text


def test_raw_json_and_manifest_join_integrity_and_unmatched_exclusion(tmp_path: Path) -> None:
    loader = ZeekLabLoader(repo_root=REPO_ROOT)
    conn_recs, ssl_recs, x509_recs, ssh_recs, manifest_df, _ = loader.load_raw_artifacts()

    assert len(conn_recs) == 2848
    assert len(ssl_recs) == 1669
    assert len(x509_recs) == 480
    assert len(ssh_recs) == 873
    assert len(manifest_df) == 2847
    assert len(manifest_df.columns) == 54

    audit = loader.audit_raw_and_joins(conn_recs, ssl_recs, x509_recs, ssh_recs, manifest_df)
    assert audit["conn_unique_uids"] == 2848
    assert audit["manifest_rows"] == 2847
    assert audit["unmatched_conn_uids"] == ["CIAEAg3uSqYunWHm3h"]
    assert audit["unmatched_conn_count"] == 1
    assert audit["missing_manifest_in_conn_count"] == 0
    assert audit["x509_matched_fingerprints"] == 480
    assert audit["x509_missing_fingerprints"] == 0
    assert audit["ssl_cert_chain_length_distribution"] == {"0": 660, "1": 680, "2": 329}
    assert audit["conn_proto_none_count"] == 400
    assert audit["ssh_missing_handshake_uids"] == ["CZy8vA2uXK5nReHwhj"]
    assert audit["field_consistency_mismatch_count"] == 0

    df_parquet = pd.read_parquet(PARQUET_PATH)
    assert len(df_parquet) == 2847
    assert "CIAEAg3uSqYunWHm3h" not in set(df_parquet["session_id"])
    assert (df_parquet["proto"] == 6).all()
    assert (df_parquet["proto_name"] == "tcp").all()

    aborted_ssh = df_parquet[df_parquet["session_id"] == "CZy8vA2uXK5nReHwhj"].iloc[0]
    assert aborted_ssh["ssh_metadata_available"] == 0.0
    assert pd.isna(aborted_ssh["ssh_kex_class"])

    # Verify JSONL fallback and corrupt JSON rejection
    jsonl_file = tmp_path / "sample.jsonl"
    jsonl_file.write_text('{"uid": "u1", "ts": 1.0}\n{"uid": "u2", "ts": 2.0}\n', encoding="utf-8")
    parsed_jsonl = loader.parse_zeek_json(jsonl_file)
    assert [r["uid"] for r in parsed_jsonl] == ["u1", "u2"]

    corrupt_file = tmp_path / "corrupt.json"
    corrupt_file.write_text('{"uid": "u1"}\n{not_valid_json\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt JSONL"):
        loader.parse_zeek_json(corrupt_file)


def test_privacy_validator_and_full_scan_rejects_ipv4_ipv6_l7_and_secrets() -> None:
    loader = ZeekLabLoader(repo_root=REPO_ROOT, strict_privacy=True)
    df = pd.read_parquet(PARQUET_PATH)

    pv_report = validate_dataframe_privacy(
        df, schema_path=str(SCHEMA_ALLOWLIST_PATH), dataset_name="zeek_lab_metadata_v1"
    )
    assert pv_report["passed_no_l7_audit"] is True
    assert pv_report["violations"] == []

    full_report = loader.validate_privacy(df, dataset_name="zeek_lab_metadata_v1")
    assert full_report["passed_no_l7_audit"] is True
    assert full_report["full_scan_counts"]["ipv4_hits"] == 0
    assert full_report["full_scan_counts"]["ipv6_hits"] == 0
    assert full_report["full_scan_counts"]["l7_forbidden_column_hits"] == 0
    assert full_report["full_scan_counts"]["secret_hits"] == 0

    audit_disk = json.loads(PRIVACY_AUDIT_PATH.read_text(encoding="utf-8"))
    assert audit_disk["passed_no_l7_audit"] is True
    assert audit_disk["raw_log_and_join_audit"]["unmatched_conn_uids"] == ["CIAEAg3uSqYunWHm3h"]

    # Negative 1: IPv4 placed past row 500 (beyond privacy_validator.py's head(500) sample)
    df_ipv4_late = df.iloc[:600].copy()
    df_ipv4_late.loc[df_ipv4_late.index[550], "src_host_token"] = "192.168.10.55"
    with pytest.raises(ValueError, match="Privacy audit failed"):
        loader.validate_privacy(df_ipv4_late, dataset_name="neg_ipv4_late")

    # Negative 2: Embedded IPv4 inside another string column
    df_ipv4_embed = df.iloc[:20].copy()
    df_ipv4_embed.loc[df_ipv4_embed.index[3], "src_role"] = "client_10.20.30.40"
    with pytest.raises(ValueError, match="IPv4"):
        loader.validate_privacy(df_ipv4_embed, dataset_name="neg_ipv4_embed")

    # Negative 3: Raw IPv6 literal
    df_ipv6 = df.iloc[:20].copy()
    df_ipv6.loc[df_ipv6.index[5], "dst_host_token"] = "2001:db8::42"
    with pytest.raises(ValueError, match="IPv6"):
        loader.validate_privacy(df_ipv6, dataset_name="neg_ipv6")

    # Negative 4: Forbidden L7 column
    df_l7 = df.iloc[:20].copy()
    df_l7["http_body"] = "GET /secret HTTP/1.1"
    with pytest.raises(ValueError, match="Privacy audit failed"):
        loader.validate_privacy(df_l7, dataset_name="neg_l7")

    # Negative 5: Secret material
    df_secret = df.iloc[:20].copy()
    df_secret.loc[df_secret.index[1], "handshake_status"] = "CLIENT_RANDOM 0123456789abcdef0123456789abcdef"
    with pytest.raises(ValueError, match="Privacy audit failed"):
        loader.validate_privacy(df_secret, dataset_name="neg_secret")


def test_canonical_mapping_ground_truth_stripping_and_ablation() -> None:
    expected_gt = {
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
    assert expected_gt.issubset(GROUND_TRUTH_COLUMNS)

    df = pd.read_parquet(PARQUET_PATH)
    assert len(df) == 2847
    assert int((df["label"] == 0).sum()) == 1837
    assert int((df["label"] == 1).sum()) == 1010

    label_counts = df["attack_label"].value_counts().to_dict()
    assert label_counts == {
        "benign": 1837,
        "ssh_bruteforce_behavior": 221,
        "scan/dos_context": 152,
        "ssh_new_path": 119,
        "aitm_fixture": 114,
        "ssh_crypto_policy_violation": 104,
        "tls_policy_violation": 100,
        "cert_identity_anomaly": 100,
        "encrypted_beacon": 100,
    }

    layer_counts = df["attack_layers"].fillna("").value_counts().to_dict()
    assert layer_counts == {
        "": 1837,
        "L3/L4|L5/L6": 440,
        "L5/L6": 418,
        "L3/L4": 152,
    }

    for col in (
        "tls_cipher_class",
        "ssh_kex_class",
        "ssh_cipher_class",
        "ssh_mac_class",
        "cert_status",
        "cert_spki_token",
        "label",
    ):
        assert col in df.columns

    # Untrusted cert_status on aitm_fixture & cert_identity_anomaly
    assert (df.loc[df["attack_label"] == "aitm_fixture", "cert_status"] == "untrusted").all()
    assert (df.loc[df["attack_label"] == "cert_identity_anomaly", "cert_status"] == "untrusted").all()
    assert (df.loc[df["attack_label"] == "tls_policy_violation", "cert_status"] == "valid").all()

    # Stripping removes all 9 GT columns including attack_mapping_candidate & attack_mapping_status
    df_stripped, stripped = ZeekLabLoader.strip_ground_truth(df)
    assert "attack_mapping_candidate" in stripped
    assert "attack_mapping_status" in stripped
    for gt_col in expected_gt:
        assert gt_col not in df_stripped.columns

    # Ablation feature selectors never leak GT
    df_l34 = ZeekLabLoader.select_feature_set(df, mode="L3_L4")
    df_l56 = ZeekLabLoader.select_feature_set(df, mode="L5_L6")
    df_fusion = ZeekLabLoader.select_feature_set(df, mode="fusion")
    assert list(df_l34.columns) == list(L3_L4_ZEEK_FEATURE_COLUMNS)
    assert list(df_l56.columns) == list(L5_L6_ZEEK_FEATURE_COLUMNS)
    assert list(df_fusion.columns) == list(FUSION_ZEEK_FEATURE_COLUMNS)
    for sub_df in (df_l34, df_l56, df_fusion):
        assert not (expected_gt & set(sub_df.columns))

    # schema.json is NaN-free and contains required metadata
    schema_raw = SCHEMA_JSON_PATH.read_text(encoding="utf-8")
    assert not re.search(r"\bNaN\b|\bInfinity\b", schema_raw)
    schema_obj = json.loads(schema_raw)
    assert schema_obj["feature_version"] == "1.0.0"
    assert schema_obj["label_version"] == "1.0.0"
    assert set(schema_obj["feature_groups"].keys()) == {
        "L3_L4",
        "L5_L6",
        "fusion",
        "context",
        "ground_truth",
    }


def test_temporal_host_holdout_split_and_unseen_attack_mode() -> None:
    df = pd.read_parquet(PARQUET_PATH)
    assert set(df["split"].unique()) == {"train", "val", "test"}

    hosts_train = set(df.loc[df["split"] == "train", "src_host_token"])
    hosts_val = set(df.loc[df["split"] == "val", "src_host_token"])
    hosts_test = set(df.loc[df["split"] == "test", "src_host_token"])

    assert len(hosts_train & hosts_val) == 0
    assert len(hosts_train & hosts_test) == 0
    assert len(hosts_val & hosts_test) == 0
    assert len(hosts_train) + len(hosts_val) + len(hosts_test) == df["src_host_token"].nunique()

    # All 9 attack_labels and 3 attack_layers represented in train, val, and test
    all_labels = set(df["attack_label"].unique())
    all_layers = set(df["attack_layers"].dropna().unique())
    for sp in ("train", "val", "test"):
        sub = df[df["split"] == sp]
        assert set(sub["attack_label"].unique()) == all_labels
        assert set(sub["attack_layers"].dropna().unique()) == all_layers

    # Verify chronological ordering within each split cohort
    for cohort, grp in df.groupby("split_cohort"):
        host_starts = grp.groupby(["split", "src_host_token"])["ts_epoch"].min().reset_index()
        tr = host_starts.loc[host_starts["split"] == "train", "ts_epoch"]
        va = host_starts.loc[host_starts["split"] == "val", "ts_epoch"]
        te = host_starts.loc[host_starts["split"] == "test", "ts_epoch"]
        if len(tr) and len(va):
            assert tr.max() <= va.min() + 1e-9, f"Temporal violation in {cohort}: train vs val"
        if len(va) and len(te):
            assert va.max() <= te.min() + 1e-9, f"Temporal violation in {cohort}: val vs test"

    # Unseen attack holdout mode (Section 14)
    df_unseen, unseen_summary = ZeekLabLoader.assign_temporal_host_splits(
        df, unseen_attack_labels=["aitm_fixture"]
    )
    assert "aitm_fixture" not in set(df_unseen.loc[df_unseen["split"] == "train", "attack_label"])
    assert "aitm_fixture" not in set(df_unseen.loc[df_unseen["split"] == "val", "attack_label"])
    assert set(df_unseen.loc[df_unseen["attack_label"] == "aitm_fixture", "split"]) == {"test"}
    assert unseen_summary["leakage_checks"]["src_host_overlap_train_test"] == 0


def test_integration_with_scope_policy_guard_rules_and_threat_hunting_agent() -> None:
    df = pd.read_parquet(PARQUET_PATH)

    # Representative subset covering AiTM, cert anomaly, SSH brute-force, scan, and benign SSH (group14)
    aitm_sample = df[df["attack_label"] == "aitm_fixture"].head(6)
    ssh_bf_sample = df[df["attack_label"] == "ssh_bruteforce_behavior"].head(6)
    benign_g14 = df[(df["attack_label"] == "benign") & (df["ssh_kex_alg"] == "diffie-hellman-group14-sha256")].head(4)
    subset = pd.concat([aitm_sample, ssh_bf_sample, benign_g14], axis=0).reset_index(drop=True)

    guard = ScopePolicyGuard(schema_path=SCHEMA_ALLOWLIST_PATH)
    df_guarded, audit = guard.validate_dataframe(subset, strip_ground_truth=True, strict=True)
    assert audit.passed is True
    assert "attack_mapping_candidate" in audit.stripped_ground_truth_columns
    assert "attack_mapping_status" in audit.stripped_ground_truth_columns
    assert "attack_mapping_candidate" not in df_guarded.columns
    assert "attack_mapping_status" not in df_guarded.columns

    # Verify RulesBaselineModel does not false-trigger CR-04 on benign group14 flows
    rules = RulesBaselineModel()
    benign_reasons = rules.explain(benign_g14)
    assert all("RULE_CR04_WEAK_SSH_KEX" not in r for r in benign_reasons)

    # Verify RulesBaselineModel triggers CR-02 on untrusted AiTM certs
    aitm_reasons = rules.explain(aitm_sample)
    assert all("RULE_CR02_CERT_TRUST_ANOMALY" in r for r in aitm_reasons)

    # Build decomposed evidence combining RulesBaselineModel + deterministic fusion scores for Week 9 Agent
    rule_res = rules.predict_with_reasons(subset)
    decomposed = []
    for i, row in subset.iterrows():
        s_rule = float(rule_res["scores"][i])
        is_aitm = bool(row["cert_status"] == "untrusted")
        s_clf = 0.88 if is_aitm else (0.82 if row["dst_port"] in {22, 2222} and row["session_rate_5m"] >= 20 else 0.05)
        s_anom = 0.72 if is_aitm else 0.05
        s_seq = 0.75 if is_aitm else 0.05
        s_total = max(s_rule, 0.58 * s_clf + 0.32 * s_seq + 0.10 * s_anom)
        decomposed.append(
            {
                "component_scores": {
                    "rule": s_rule,
                    "classifier": s_clf,
                    "anomaly": s_anom,
                    "sequence": s_seq,
                },
                "weighted_contributions": {
                    "rule": 0.05 * s_rule,
                    "classifier": 0.55 * s_clf,
                    "anomaly": 0.10 * s_anom,
                    "sequence": 0.30 * s_seq,
                },
                "s_total": min(1.0, s_total),
                "threshold": 0.45,
                "reason_codes": rule_res["reason_codes"][i] or ["WITHIN_BENIGN_CALIBRATED_BASELINE"],
            }
        )

    agent = ThreatHuntingAgent()
    results = agent.investigate_dataframe(
        subset,
        environment="production",
        asset_criticality="high",
        decomposed_evidence=decomposed,
        include_low_signal_clusters=True,
    )
    assert len(results) >= 3
    # Ensure integer window_ids were preserved (not collapsed to 0)
    assert all(r.evidence_graph.window_id > 0 for r in results)

    # An untrusted certificate without independent downgrade evidence requires review.
    aitm_win_ids = set(int(w) for w in aitm_sample["window_id"].unique())
    aitm_results = [r for r in results if r.evidence_graph.window_id in aitm_win_ids]
    assert len(aitm_results) >= 1
    for res in aitm_results:
        assert all(m.technique_id != "T1557" for m in res.attack_mappings)
        assert res.policy_recommendation.recommended_tier == "R4"
        assert res.policy_recommendation.human_approval_required is True
        assert res.policy_recommendation.execution_status == "PROPOSED_ONLY_NOT_EXECUTED"
        eg_json = res.evidence_graph.to_json()
        assert "attack_mapping_candidate" not in eg_json
        assert "attack_mapping_status" not in eg_json
        assert "aitm_fixture" not in eg_json
        for node in res.evidence_graph.nodes:
            assert not (GROUND_TRUTH_COLUMNS & set(node.attributes.keys()))
        serialized = json.dumps(res.to_dict(), allow_nan=False)
        assert "attack_mapping_candidate" in res.audit_summary["stripped_ground_truth_columns"]
        assert "attack_mapping_status" in res.audit_summary["stripped_ground_truth_columns"]
        assert "aitm_fixture" not in serialized
        assert not re.search(r"\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b", serialized)


def test_cli_entrypoint_end_to_end(tmp_path: Path) -> None:
    exit_code = zeek_cli_main(["--output-dir", str(tmp_path)])
    assert exit_code == 0
    assert (tmp_path / "zeek_lab_metadata_v1.parquet").is_file()
    assert (tmp_path / "schema.json").is_file()
    assert (tmp_path / "privacy_audit_zeek_lab.json").is_file()
