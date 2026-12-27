import json

import pandas as pd
import pytest

from data.schemas.privacy_validator import validate_dataframe_privacy
from src.agent.policy_guard import ScopePolicyGuard
from src.evaluation.final_demo import run
from src.evaluation.release_audit import audit, ROOT, NF
from src.models.rules_baseline import RulesBaselineModel
from src.response.demo_end_to_end import EndToEndDemoRunner


@pytest.mark.parametrize("column,invalid", [
    ("src_host_token", "192.0.2.1"),
    ("dst_host_token", "2001:db8::1"),
    ("conn_state", "GET /example HTTP/1.1"),
    ("tls_cipher", "Authorization: example"),
    ("ssh_kex_class", "password=example"),
])
def test_no_l7_checks_entire_column(column, invalid):
    good = "SF" if column == "conn_state" else "test_metadata"
    df = pd.DataFrame({column: [good] * 500 + [invalid]})
    assert not validate_dataframe_privacy(df)["passed_no_l7_audit"]
    assert not ScopePolicyGuard().validate_dataframe(df, strict=False)[1].passed


def test_no_implicit_replay(tmp_path):
    runner = EndToEndDemoRunner(checkpoint_root=tmp_path / "missing", data_path=ROOT / NF)
    with pytest.raises(FileNotFoundError, match="--week9-report"):
        runner._load_investigations(profile="deny_by_default", environment="production",
                                    asset_criticality="medium", max_incidents=1)


def test_release_rejects_extra_fields(tmp_path):
    pd.DataFrame({"unexpected_text": ["unknown"]}).to_parquet(tmp_path / "extra.parquet")
    with pytest.raises(ValueError, match="Schema mismatch"):
        audit(external=tmp_path)


def test_kex_group_numbers_are_distinct():
    df = pd.DataFrame({"ssh_kex_class": ["diffie-hellman-group14-sha256", "diffie-hellman-group1-sha1"]})
    first, second = RulesBaselineModel().explain(df)
    assert "RULE_CR04_WEAK_SSH_KEX" not in first
    assert "RULE_CR04_WEAK_SSH_KEX" in second


def test_offline_demo(tmp_path):
    run(tmp_path)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert len(summary["audit"]) == 7
    assert summary["mapped_with_follow_up"] > 0
    assert summary["grounded"] == summary["mappings"]
    assert summary["metrics"]["strict_time"]["n"] == 2284
    for case in json.loads((tmp_path / "incidents.json").read_text()):
        assert not case["action"]["network_state_mutated"]
        if case["after"]:
            assert case["first_after"] > case["last_before"]
            assert set(case["before"]).isdisjoint(case["after"])
            assert case["observation"]["post_total_flow_count"] == len(case["after"])
