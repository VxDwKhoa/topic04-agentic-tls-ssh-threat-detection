"""Automated tests for Week 11 Robustness, Generalization, ECH Neutrality & Privacy Compliance."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.agent.policy_guard import ScopePolicyGuard
from src.evaluation import (
    Week11Config,
    Week11RobustnessComplianceRunner,
    evaluate_week11,
    map_zeek_to_nfuq_l34,
)
from src.evaluation.run_week11_robustness_compliance import (
    compute_metrics_safe,
    main as week11_cli_main,
    run_week11_robustness_compliance,
)
from src.features.data_loader import L3_L4_FEATURE_COLUMNS
from src.hunting.schemas import GROUND_TRUTH_COLUMNS
from src.response.schemas import validate_week10_payload

REPO_ROOT = Path(__file__).resolve().parents[1]
ZEEK_DATASET = REPO_ROOT / "data" / "lab_metadata" / "zeek_lab_metadata_v1.parquet"
NFUQ_SAMPLE = REPO_ROOT / "data" / "public_loaders" / "sample_data" / "nfuq_sample_1500.parquet"
CHECKPOINT_ROOT = REPO_ROOT.parent / "Notebook" / "Checkpoint"
WEEK8B_DIR = CHECKPOINT_ROOT / "week8b"
NFUQ_FULL_TEST = REPO_ROOT.parent / "NF-UQ-NIDS-v2" / "test" / "flows_tabular.parquet"
REPORT_JSON = REPO_ROOT / "report" / "week11_robustness_compliance_report.json"
REPORT_MD = REPO_ROOT / "report" / "week11_robustness_compliance_report.md"
WEEK8B_REPORT_JSON = REPO_ROOT / "report" / "week8_ablation_l34_vs_l56_fusion.json"

HAS_WEEK8B_CKPTS = (
    (WEEK8B_DIR / "zeek_calibrated_fusion.joblib").is_file()
    and (WEEK8B_DIR / "week8b_zeek_random_forest" / "Checkpoint" / "week8b" / "zeek_rf_full.joblib").is_file()
)
HAS_NFUQ_CKPTS = (
    (CHECKPOINT_ROOT / "week8" / "week8_calibrated_fusion.joblib").is_file()
    and (CHECKPOINT_ROOT / "week5" / "results" / "Checkpoint" / "week5_rf_binary.joblib").is_file()
)
HAS_FULL_NFUQ = NFUQ_FULL_TEST.is_file()
LOCAL_WEEK8B = REPO_ROOT / "build/experiments/week8b/zeek_calibrated_fusion.joblib"
LOCAL_NFUQ = REPO_ROOT / "build/experiments/nfuq/full/week8/week8_calibrated_fusion.joblib"


def test_week11_cli_fail_fast_when_external_artifacts_missing(tmp_path: Path) -> None:
    missing_dir = tmp_path / "nonexistent_checkpoints"
    cfg = Week11Config(
        checkpoint_root=missing_dir,
        week8b_dir=missing_dir / "week8b",
        nfuq_dataset_dir=NFUQ_SAMPLE,
        report_json_path=tmp_path / "w11.json",
        report_md_path=tmp_path / "w11.md",
        allow_missing=False,
    )
    runner = Week11RobustnessComplianceRunner(cfg)
    with pytest.raises(FileNotFoundError, match="fail-fast mode"):
        runner.validate_required_paths()

    # Passing sample parquet explicitly without --allow-missing must also fail fast
    with pytest.raises(FileNotFoundError):
        week11_cli_main(
            [
                "--checkpoint-root",
                str(missing_dir),
                "--week8b-dir",
                str(missing_dir / "week8b"),
                "--nfuq-dataset",
                str(NFUQ_SAMPLE),
                "--report-json",
                str(tmp_path / "w11_fail.json"),
                "--report-md",
                str(tmp_path / "w11_fail.md"),
            ]
        )


def test_week11_cli_allow_missing_graceful_mode(tmp_path: Path) -> None:
    missing_dir = tmp_path / "nonexistent_checkpoints"
    out_json = tmp_path / "w11_allow.json"
    out_md = tmp_path / "w11_allow.md"
    exit_code = week11_cli_main(
        [
            "--seed",
            "42",
            "--allow-missing",
            "--checkpoint-root",
            str(missing_dir),
            "--week8b-dir",
            str(missing_dir / "week8b"),
            "--nfuq-dataset",
            str(NFUQ_SAMPLE),
            "--report-json",
            str(out_json),
            "--report-md",
            str(out_md),
        ]
    )
    assert exit_code == 0
    assert out_json.is_file()
    assert out_md.is_file()

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["allow_missing_mode"] is True
    assert payload["experiment_1_temporal_generalization"]["zeek_lab"]["status"] == "skipped_missing_artifacts"
    assert payload["experiment_3_ech_and_missingness"]["cr03_ech_neutrality"]["overall_passed"] is True
    assert payload["overall_compliance_summary"]["privacy_and_nol7_audit_passed"] is True


def test_compute_metrics_safe_handles_single_class_buckets() -> None:
    df_benign = pd.DataFrame(
        {
            "label": [0, 0, 0, 0],
            "scenario_id": ["tls_cert_renewal", "tls_cert_renewal", "tls_browser_api", "ssh_admin"],
        }
    )
    scores_benign = np.array([0.1, 0.2, 0.7, 0.1], dtype=np.float64)
    m_benign = compute_metrics_safe(df_benign, scores_benign, threshold=0.5)
    assert m_benign["has_both_classes"] is False
    assert m_benign["single_class_note"] == "single_class_benign_only"
    assert m_benign["ROC-AUC"] is None
    assert m_benign["PR-AUC"] is None
    assert m_benign["F1"] is None
    assert m_benign["FPR"] == 0.25
    assert m_benign["FPR_on_tls_cert_renewal"] == 0.0
    assert m_benign["n_tls_cert_renewal"] == 2

    df_attack = pd.DataFrame({"label": [1, 1, 1]})
    scores_attack = np.array([0.8, 0.9, 0.3], dtype=np.float64)
    m_attack = compute_metrics_safe(df_attack, scores_attack, threshold=0.5)
    assert m_attack["has_both_classes"] is False
    assert m_attack["single_class_note"] == "single_class_attack_only"
    assert m_attack["ROC-AUC"] is None
    assert m_attack["FPR"] is None
    assert round(float(m_attack["Recall"]), 4) == round(2.0 / 3.0, 4)


def test_map_zeek_to_nfuq_l34_zero_gt_zero_l7_and_variants() -> None:
    df = pd.read_parquet(ZEEK_DATASET)
    df_test = df[df["split"] == "test"].head(20).reset_index(drop=True)

    mapped_derived = map_zeek_to_nfuq_l34(df_test, derive_l3l4_extras=True)
    mapped_overlap = map_zeek_to_nfuq_l34(df_test, derive_l3l4_extras=False)

    for mapped in (mapped_derived, mapped_overlap):
        # Strictly zero ground-truth or L5/L6/L7 columns
        assert not any(c.lower() in GROUND_TRUTH_COLUMNS for c in mapped.columns)
        for forbidden in ("tls_version", "cert_status", "ssh_kex_alg", "http_body", "raw_sni"):
            assert forbidden not in mapped.columns
        for feat in L3_L4_FEATURE_COLUMNS:
            assert feat in mapped.columns
        _, audit = ScopePolicyGuard().validate_dataframe(mapped, strip_ground_truth=False, strict=True)
        assert audit.passed

    # Overlap-only leaves 28 NF-UQ-only columns entirely NaN for Train-median imputation
    nan_only_overlap = int(mapped_overlap[list(L3_L4_FEATURE_COLUMNS)].isna().all(axis=0).sum())
    assert nan_only_overlap == 28

    # Derived variant populates dst_to_src_avg_throughput, TCP flags, src_port_class, and ICMP=0 for TCP
    nan_only_derived = int(mapped_derived[list(L3_L4_FEATURE_COLUMNS)].isna().all(axis=0).sum())
    assert nan_only_derived < 28
    assert mapped_derived["dst_to_src_avg_throughput"].notna().all()
    assert mapped_derived["tcp_flags"].notna().all()


def test_experiment3_cr03_ech_neutrality_all_components(tmp_path: Path) -> None:
    df = pd.read_parquet(ZEEK_DATASET)
    df_train = df[df["split"] == "train"].reset_index(drop=True)
    df_test = df[df["split"] == "test"].reset_index(drop=True)

    runner = Week11RobustnessComplianceRunner(
        Week11Config(
            report_json_path=tmp_path / "w11.json",
            report_md_path=tmp_path / "w11.md",
            allow_missing=True,
        )
    )
    cr03 = runner._run_cr03_ech_neutrality_audit(df_train, df_test)
    assert cr03["overall_passed"] is True
    assert cr03["max_delta_fpr_across_components"] == 0.0
    for rinfo in cr03["rules_engines"].values():
        assert rinfo["passed"] is True
        assert rinfo["delta_fpr"] == 0.0
        assert rinfo["identical_reasons"] is True
    assert cr03["scope_policy_guard"]["passed"] is True
    assert cr03["scope_policy_guard"]["ech_observed_in_l5_l6_present"] is True
    assert cr03["threat_hunting_agent_stages_2_4_5"]["passed"] is True
    assert cr03["threat_hunting_agent_stages_2_4_5"]["delta_fpr"] == 0.0
    assert cr03["threat_hunting_agent_stages_2_4_5"]["stage5_attack_mappings_count_ech_true"] == 0
    real_cf = cr03["threat_hunting_agent_stages_2_4_5"]["full_benign_real_scores_counterfactual"]
    if HAS_WEEK8B_CKPTS:
        assert real_cf["status"] == "completed"
        assert real_cf["n_benign_flows"] == 252
        assert real_cf["delta_malicious_clusters"] == 0
        assert real_cf["delta_fpr"] == 0.0
        assert real_cf["identical_severities"] is True
        assert real_cf["identical_tiers"] is True
        assert real_cf["identical_attack_mappings"] is True
        assert real_cf["passed"] is True
    assert cr03["response_planner"]["passed"] is True
    assert cr03["response_planner"]["adv_r2_ech_only_status"] == "DENIED_BY_DEFAULT"
    assert cr03["response_planner"]["adv_r3_ech_only_status"] == "DENIED_BY_DEFAULT"


def test_experiment4_privacy_audit_and_negative_leak_rejection(tmp_path: Path) -> None:
    runner = Week11RobustnessComplianceRunner(
        Week11Config(
            report_json_path=tmp_path / "w11.json",
            report_md_path=tmp_path / "w11.md",
            allow_missing=True,
        )
    )
    audit = runner.run_experiment4_privacy_compliance_audit()
    counts = audit["summary_counts"]
    assert counts["all_gates_passed"] is True
    assert counts["raw_l7_fields"] == 0
    assert counts["raw_ip_leaks"] == 0
    assert counts["secret_leaks"] == 0
    assert counts["os_firewall_commands"] == 0

    # Negative tests: injected L7 column, raw IPv4, raw IPv6, and SSLKEYLOG secret must FAIL audit
    bad_df = pd.DataFrame(
        {
            "src_host_token": ["192.168.10.42"],
            "dst_host_token": ["anon_dst_01"],
            "http_body": ["GET /secret HTTP/1.1"],
        }
    )
    bad_pq = tmp_path / "bad_dataset.parquet"
    bad_df.to_parquet(bad_pq, index=False)
    bad_ds_audit = runner._audit_dataset_file(bad_pq, "bad_dataset")
    assert bad_ds_audit["passed"] is False
    assert bad_ds_audit["raw_l7_fields"] >= 1
    assert bad_ds_audit["raw_ip_leaks"] >= 1

    bad_json = tmp_path / "bad_report.json"
    bad_json.write_text(
        json.dumps(
            {
                "notes": "CLIENT_RANDOM 0123456789abcdef0123456789abcdef",
                "ip_leak": "2001:0db8:85a3::8a2e:0370:7334",
                "sni_plaintext": "internal.corp.local",
            }
        ),
        encoding="utf-8",
    )
    bad_rep_audit = runner._audit_json_artifact(bad_json)
    assert bad_rep_audit["passed"] is False
    assert bad_rep_audit["raw_ip_leaks"] >= 1
    assert bad_rep_audit["secret_leaks"] >= 1
    assert bad_rep_audit["raw_l7_fields"] >= 1


def test_audit_source_directory_negative_and_rglob_detection(tmp_path: Path) -> None:
    runner = Week11RobustnessComplianceRunner(
        Week11Config(
            report_json_path=tmp_path / "w11.json",
            report_md_path=tmp_path / "w11.md",
            allow_missing=True,
        )
    )

    # Clean directory with ONLY strictly-scoped validator/evaluator exemptions must pass
    clean_dir = tmp_path / "src_clean"
    clean_dir.mkdir()
    (clean_dir / "policy_guard.py").write_text(
        (
            "import re\n"
            "IPV6_PATTERN = re.compile(r'2001:db8::1')\n"
            "def process_flow(row):\n"
            "    return {'src_host_token': row.get('src_host_token'), 'tls_version': 'TLSV13'}\n"
        ),
        encoding="utf-8",
    )
    (clean_dir / "evaluator.py").write_text(
        (
            "def _build_adversarial_boundary_scenarios():\n"
            "    def adv_negative_fixture():\n"
            "        return {'target_host_token': '192.168.10.42'}\n"
            "    return [adv_negative_fixture]\n"
        ),
        encoding="utf-8",
    )
    (clean_dir / "transport.py").write_text(
        "genai.Client(http_options={'retry_options': {'attempts': 1}})\n", encoding="utf-8")
    clean_res = runner._audit_source_directory(clean_dir)
    assert clean_res["passed"] is True
    assert clean_res["os_firewall_commands"] == 0
    assert clean_res["raw_ip_leaks"] == 0
    assert clean_res["secret_leaks"] == 0
    assert clean_res["raw_l7_fields"] == 0

    # (a) OS firewall command inside nested subdirectory (rglob check) + nft + importlib
    fw_dir = tmp_path / "src_fw"
    (fw_dir / "nested").mkdir(parents=True)
    (fw_dir / "nested" / "bad_fw.py").write_text(
        "import subprocess\ndef block():\n    subprocess.run(['iptables', '-F'])\n",
        encoding="utf-8",
    )
    fw_res = runner._audit_source_directory(fw_dir)
    assert fw_res["passed"] is False
    assert fw_res["os_firewall_commands"] >= 1
    assert "nested/bad_fw.py" in fw_res["python_files_audited"]

    nft_dir = tmp_path / "src_nft"
    nft_dir.mkdir()
    (nft_dir / "fw.py").write_text(
        "def block(executor):\n    executor.run(['nft', 'flush', 'ruleset'])\n",
        encoding="utf-8",
    )
    nft_res = runner._audit_source_directory(nft_dir)
    assert nft_res["passed"] is False
    assert nft_res["os_firewall_commands"] >= 1

    imp_dir = tmp_path / "src_importlib"
    imp_dir.mkdir()
    (imp_dir / "fw_imp.py").write_text(
        "import importlib\nmod = importlib.import_module('subprocess')\nmod.run(['echo', 'hi'])\n",
        encoding="utf-8",
    )
    imp_res = runner._audit_source_directory(imp_dir)
    assert imp_res["passed"] is False
    assert imp_res["os_firewall_commands"] >= 1

    # (b) Raw IPv4 / IPv6 literal in production code
    ip4_dir = tmp_path / "src_ipv4"
    ip4_dir.mkdir()
    (ip4_dir / "leak_ip4.py").write_text("TARGET = '203.0.113.5'\n", encoding="utf-8")
    ip4_res = runner._audit_source_directory(ip4_dir)
    assert ip4_res["passed"] is False
    assert ip4_res["raw_ip_leaks"] >= 1

    ip6_dir = tmp_path / "src_ipv6"
    ip6_dir.mkdir()
    (ip6_dir / "leak_ip6.py").write_text("TARGET = '2001:db8::1'\n", encoding="utf-8")
    ip6_res = runner._audit_source_directory(ip6_dir)
    assert ip6_res["passed"] is False
    assert ip6_res["raw_ip_leaks"] >= 1

    # (c) Hardcoded secret (PEM private key & sk-live token)
    sec_pem_dir = tmp_path / "src_sec_pem"
    sec_pem_dir.mkdir()
    (sec_pem_dir / "leak_pem.py").write_text(
        "KEY = '-----BEGIN PRIVATE KEY-----'\n",
        encoding="utf-8",
    )
    sec_pem_res = runner._audit_source_directory(sec_pem_dir)
    assert sec_pem_res["passed"] is False
    assert sec_pem_res["secret_leaks"] >= 1

    sec_tok_dir = tmp_path / "src_sec_tok"
    sec_tok_dir.mkdir()
    (sec_tok_dir / "leak_tok.py").write_text(
        "TOKEN = 'sk-live1234567890abcdef'\n",
        encoding="utf-8",
    )
    sec_tok_res = runner._audit_source_directory(sec_tok_dir)
    assert sec_tok_res["passed"] is False
    assert sec_tok_res["secret_leaks"] >= 1

    # (d) Forbidden L7 payload dict key / subscript / .get() / constant / dict(**kwargs) / .pop() / .setdefault()
    l7_dir = tmp_path / "src_l7"
    l7_dir.mkdir()
    (l7_dir / "leak_l7.py").write_text(
        "def bad(row):\n    x = {'http_body': 'secret'}\n    return row.get('ssh_command', x)\n",
        encoding="utf-8",
    )
    l7_res = runner._audit_source_directory(l7_dir)
    assert l7_res["passed"] is False
    assert l7_res["raw_l7_fields"] >= 2

    l7_const_dir = tmp_path / "src_l7_const"
    l7_const_dir.mkdir()
    (l7_const_dir / "const_l7.py").write_text(
        "L7_FIELD = 'http_body'\nSNI_KEY = 'sni_plaintext'\n",
        encoding="utf-8",
    )
    l7_const_res = runner._audit_source_directory(l7_const_dir)
    assert l7_const_res["passed"] is False
    assert l7_const_res["raw_l7_fields"] >= 2

    l7_kw_dir = tmp_path / "src_l7_kw"
    l7_kw_dir.mkdir()
    (l7_kw_dir / "l7_kw.py").write_text(
        "d = dict(http_body='x', ssh_command='id')\n",
        encoding="utf-8",
    )
    (l7_kw_dir / "transport.py").write_text(
        "genai.Client(http_options={'http_body': 'x'})\ngenai.Client(http_options=row)\n", encoding="utf-8")
    l7_kw_res = runner._audit_source_directory(l7_kw_dir)
    assert l7_kw_res["passed"] is False
    assert l7_kw_res["raw_l7_fields"] >= 5

    l7_pop_dir = tmp_path / "src_l7_pop"
    l7_pop_dir.mkdir()
    (l7_pop_dir / "l7_pop.py").write_text(
        "def f(row):\n    return row.pop('http_body', None), row.setdefault('sni_plaintext', '')\n",
        encoding="utf-8",
    )
    l7_pop_res = runner._audit_source_directory(l7_pop_dir)
    assert l7_pop_res["passed"] is False
    assert l7_pop_res["raw_l7_fields"] >= 2

    # (e) Non-exempt function-name / UPPER_CASE constant abuse in production files must FAIL
    abuse_fn_dir = tmp_path / "src_abuse_fn"
    (abuse_fn_dir / "prod").mkdir(parents=True)
    (abuse_fn_dir / "prod" / "workflow.py").write_text(
        (
            "def test_exfil(d):\n"
            "    return {'http_body': '203.0.113.5', 'tok': 'sk-live1234567890abcdef', 'cmd': 'iptables -F'}\n"
            "def adv_helper():\n"
            "    return '2001:db8::1'\n"
        ),
        encoding="utf-8",
    )
    abuse_fn_res = runner._audit_source_directory(abuse_fn_dir)
    assert abuse_fn_res["passed"] is False
    assert abuse_fn_res["os_firewall_commands"] >= 1
    assert abuse_fn_res["raw_l7_fields"] >= 1
    assert abuse_fn_res["raw_ip_leaks"] >= 2
    assert abuse_fn_res["secret_leaks"] >= 1

    abuse_const_dir = tmp_path / "src_abuse_const"
    (abuse_const_dir / "prod").mkdir(parents=True)
    (abuse_const_dir / "prod" / "config.py").write_text(
        (
            "IPV4_C2_HOST = '203.0.113.5'\n"
            "_IPV6_BACKUP = '2001:db8::1'\n"
            "API_PATTERN = 'sk-live1234567890abcdef'\n"
            "CUSTOM_DENYLIST = {'http_body': 'secret'}\n"
        ),
        encoding="utf-8",
    )
    abuse_const_res = runner._audit_source_directory(abuse_const_dir)
    assert abuse_const_res["passed"] is False
    assert abuse_const_res["raw_ip_leaks"] >= 2
    assert abuse_const_res["secret_leaks"] >= 1
    assert abuse_const_res["raw_l7_fields"] >= 1

    # (f) bytes literals & split/partial f-strings must FAIL
    bytes_dir = tmp_path / "src_bytes"
    bytes_dir.mkdir()
    (bytes_dir / "leak_bytes.py").write_text(
        (
            "IP_B = b'203.0.113.5'\n"
            "KEY_B = b'-----BEGIN PRIVATE KEY-----'\n"
            "FW_B = b'iptables -F'\n"
            "L7_B = b'http_body'\n"
        ),
        encoding="utf-8",
    )
    bytes_res = runner._audit_source_directory(bytes_dir)
    assert bytes_res["passed"] is False
    assert bytes_res["raw_ip_leaks"] >= 1
    assert bytes_res["secret_leaks"] >= 1
    assert bytes_res["os_firewall_commands"] >= 1
    assert bytes_res["raw_l7_fields"] >= 1

    fstr_dir = tmp_path / "src_fstr"
    fstr_dir.mkdir()
    (fstr_dir / "leak_fstr.py").write_text(
        (
            "def f(x):\n"
            "    a = f'203.0.113.{x}'\n"
            "    b = f'sk-live{\"1234567890abcdef\"}'\n"
            "    return a, b\n"
        ),
        encoding="utf-8",
    )
    fstr_res = runner._audit_source_directory(fstr_dir)
    assert fstr_res["passed"] is False
    assert fstr_res["raw_ip_leaks"] >= 1
    assert fstr_res["secret_leaks"] >= 1


@pytest.mark.skipif(not (LOCAL_WEEK8B.is_file() or HAS_WEEK8B_CKPTS), reason="Missing Week 8B models")
def test_week11_zeek_temporal_and_missing_feature_fallback(tmp_path: Path) -> None:
    cfg = Week11Config(
        report_json_path=tmp_path / "w11.json",
        report_md_path=tmp_path / "w11.md",
        seed=42,
        allow_missing=True,
    )
    runner = Week11RobustnessComplianceRunner(cfg)
    inv = runner.validate_required_paths()

    exp1 = runner.run_experiment1_temporal_drift(inv)
    zeek_1a = exp1["zeek_lab"]
    assert zeek_1a["status"] == "completed"
    # Compare the live model to its own Week 8B run. The archived metrics
    # are checked separately in test_week11_saved_reports_schema_self_audit_and_determinism.
    w8_rules_test = json.loads(cfg.week8b_report_json.read_text(encoding="utf-8"))[
        "ablation_results"
    ]["full_l3_l4_l5_l6"]["models"]["rules"]["test"]
    w11_rules_test = zeek_1a["test_overall"]["rule"]
    assert w11_rules_test["FPR_on_tls_cert_renewal"] == 0.0
    for key in ("F1", "fp", "FPR"):
        assert w11_rules_test[key] == w8_rules_test[key]
    strat = zeek_1a["stratified_chronological_tertiles"]["buckets"]
    for bname in ("early", "middle", "late"):
        fm = strat[bname]["calibrated_fusion"]
        assert fm["n_pos"] >= 40
        assert fm["n_neg"] == 84
        assert fm["n_tls_cert_renewal"] >= 7
        assert fm["FPR_on_tls_cert_renewal"] == 0.0
    raw = zeek_1a["raw_chronological_tertiles"]["buckets"]
    assert raw["middle"]["calibrated_fusion"]["n_pos"] == 0
    assert raw["middle"]["calibrated_fusion"]["ROC-AUC"] is None
    assert raw["middle"]["calibrated_fusion"]["FPR_on_tls_cert_renewal"] == 0.0

    exp3 = runner.run_experiment3_ech_and_missingness(inv)
    mdeg = exp3["missing_feature_degradation"]
    assert mdeg["status"] == "completed"
    assert "ssh_proto_version" in mdeg["ssh_columns_masked"]
    regimes = mdeg["masking_regimes"]
    for rname in (
        "baseline_full",
        "tls_ech_masked",
        "x509_cert_masked",
        "ssh_algo_masked",
        "random_l5_l6_25pct",
        "random_l5_l6_50pct",
        "random_l5_l6_100pct",
    ):
        assert rname in regimes
        assert regimes[rname]["fusion_test"]["FPR_on_tls_cert_renewal"] == 0.0

    # 100% L5/L6 masking degrades full model; explicit L3/L4-only fallback recovers substantially
    f1_full = regimes["baseline_full"]["fusion_test"]["F1"]
    f1_100 = regimes["random_l5_l6_100pct"]["fusion_test"]["F1"]
    fb = mdeg["explicit_l3_l4_only_fallback"]
    assert f1_100 < f1_full
    assert fb["week8b_report_cross_check_match"] is True
    assert fb["fusion_test"]["F1"] > f1_100
    assert fb["fusion_test"]["ROC-AUC"] > regimes["random_l5_l6_100pct"]["fusion_test"]["ROC-AUC"]


@pytest.mark.skipif(not (LOCAL_NFUQ.is_file() or HAS_NFUQ_CKPTS), reason="Missing NF-UQ models")
def test_week11_cross_dataset_and_nfuq_temporal_sample_or_full(tmp_path: Path) -> None:
    cfg = Week11Config(
        nfuq_max_eval_rows=3000,
        report_json_path=tmp_path / "w11.json",
        report_md_path=tmp_path / "w11.md",
        seed=42,
        allow_missing=True,
    )
    runner = Week11RobustnessComplianceRunner(cfg)
    inv = runner.validate_required_paths()

    exp1 = runner.run_experiment1_temporal_drift(inv)
    nfuq_1b = exp1["nfuq_nids_v2"]
    assert nfuq_1b["status"] == "completed"
    assert set(nfuq_1b["flow_order_id_tertiles"]["buckets"].keys()) == {"early", "middle", "late"}

    exp2 = runner.run_experiment2_cross_dataset(inv)
    assert exp2["status"] == "completed"
    for vname in ("overlap_plus_l3l4_derived", "overlap_only"):
        vdata = exp2["mapping_variants"][vname]
        assert vdata["zero_ground_truth_leakage"] is True
        assert vdata["zero_l7_leakage"] is True
        pre = vdata["pre_recalibration_test"]["calibrated_fusion"]
        post = vdata["post_val_recalibration_f1_opt_test"]["calibrated_fusion"]["test"]
        assert 0.0 <= pre["ROC-AUC"] <= 1.0
        assert pre["ROC-AUC"] == post["ROC-AUC"]
        assert pre["PR-AUC"] == post["PR-AUC"]


def test_week11_saved_reports_schema_self_audit_and_determinism(tmp_path: Path) -> None:
    assert REPORT_JSON.is_file(), f"Missing {REPORT_JSON}"
    assert REPORT_MD.is_file(), f"Missing {REPORT_MD}"

    raw_text = REPORT_JSON.read_text(encoding="utf-8")
    payload = json.loads(raw_text)
    _, audit = validate_week10_payload(payload, strict=True, strip_ground_truth=False)
    assert audit.passed

    assert payload["seed"] == 42
    assert payload["allow_missing_mode"] is False
    summary = payload["overall_compliance_summary"]
    assert summary["cr03_ech_neutrality_passed"] is True
    assert summary["privacy_and_nol7_audit_passed"] is True
    assert summary["week11_self_audit_passed"] is True
    assert summary["raw_l7_fields"] == 0
    assert summary["raw_ip_leaks"] == 0
    assert summary["secret_leaks"] == 0
    assert summary["os_firewall_commands"] == 0

    md_text = REPORT_MD.read_text(encoding="utf-8")
    for heading in ("## Table 1", "## Table 2", "## Table 3", "## Table 4", "## Table 5", "## Table 6"):
        assert heading in md_text
    assert "Sections 16 & 24" in md_text
    assert "-0.0000" not in md_text
    assert "-0.00%" not in md_text
    for src_key in ("src/agent", "src/response"):
        src_audit = payload["experiment_4_privacy_compliance_audit"]["source_code_audits"][src_key]
        assert src_audit["passed"] is True
        assert src_audit["live_runtime_payload_audit"]["passed"] is True

    # Exp 1A standalone `rule` must match Week 8B full_l3_l4_l5_l6 rules exactly
    w8_rules_test = json.loads(WEEK8B_REPORT_JSON.read_text(encoding="utf-8"))[
        "ablation_results"
    ]["full_l3_l4_l5_l6"]["models"]["rules"]["test"]
    w11_rules_test = payload["experiment_1_temporal_generalization"]["zeek_lab"]["test_overall"]["rule"]
    assert w11_rules_test["FPR_on_tls_cert_renewal"] == 0.0
    assert w11_rules_test["F1"] == w8_rules_test["F1"] == 0.591928
    assert w11_rules_test["fp"] == w8_rules_test["fp"] == 36

    # Determinism check (seed=42) when external checkpoints are present
    if HAS_WEEK8B_CKPTS and HAS_NFUQ_CKPTS and HAS_FULL_NFUQ:
        assert evaluate_week11 is run_week11_robustness_compliance
        rerun = run_week11_robustness_compliance(
            Week11Config(
                nfuq_max_eval_rows=3000,
                report_json_path=tmp_path / "w11_det.json",
                report_md_path=tmp_path / "w11_det.md",
                seed=42,
                allow_missing=False,
            ),
            write_reports=True,
        )
        assert (
            rerun["experiment_1_temporal_generalization"]["zeek_lab"]["stratified_chronological_tertiles"]
            == payload["experiment_1_temporal_generalization"]["zeek_lab"]["stratified_chronological_tertiles"]
        )
        assert rerun["experiment_2_cross_dataset"] == payload["experiment_2_cross_dataset"]
        assert rerun["experiment_3_ech_and_missingness"] == payload["experiment_3_ech_and_missingness"]
