"""Offline sensor integration tests, including Gemini's API boundary."""
import io
import json
from pathlib import Path
from types import SimpleNamespace

import joblib
import pandas as pd
import pytest

from src.agent.llm_interface import GeminiNarrativeAdapter
from src.evaluation.final_demo import FLOW, SESSION, fit
from src.features.zeek_sensor import load_sensor
from src.response.demo_end_to_end import EndToEndDemoRunner, main

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/zeek"


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("trusted") / "release.joblib"
    df = pd.read_parquet(ROOT / "data/lab_metadata/zeek_lab_metadata_v1.parquet")
    _, _, release = fit(*(df[df.split == k] for k in ("train", "val", "test")), FLOW+SESSION, 0.2)
    joblib.dump(release, path)
    return path


def write_tls(path):
    fields = "ts uid id.orig_h id.resp_h id.resp_p proto conn_state orig_pkts resp_pkts server_name"
    values = "1800000000 UniqueABC 192.0.2.3 2001:db8::1 443 tcp SF 4 6 private.invalid"
    (path / "conn.log").write_text("#fields\t" + fields.replace(" ", "\t") + "\n" + values.replace(" ", "\t"))
    (path / "ssl.log").write_text("#fields\tuid\tversion\tcert_chain_fps\testablished\tresumed\n"
                                  "UniqueABC\tTLSv13\tleaf,issuer\tT\tF\n")
    (path / "x509.log").write_text(json.dumps({"fingerprint": "leaf", "certificate.key_length": 2048,
                                               "certificate.not_valid_before": 1700000000,
                                               "certificate.not_valid_after": 1900000000}))


def test_tsv_join_and_privacy(tmp_path):
    write_tls(tmp_path)
    df = load_sensor(tmp_path)
    row = df.iloc[0]
    assert row.security_proto == "tls" and row.cert_key_bits == 2048 and row.cert_chain_len == 2
    assert row.handshake_status == "established" and row.session_resumed == 0
    assert pd.isna(row.cert_status) and pd.isna(row.cert_matches_enrolled)
    assert not any(s in df.to_json() for s in ("UniqueABC", "192.0.2.", "2001:db8", "private.invalid", "leaf"))
    assert "label" not in df and "split" not in df


def test_unlabeled_to_gemini_response_and_followup(monkeypatch, checkpoint, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "offline-test")
    def no_train(*args, **kwargs):
        pytest.fail("Inference requested training or a dataset")
    monkeypatch.setattr(pd, "read_parquet", no_train)
    monkeypatch.setattr("sklearn.ensemble.RandomForestClassifier.fit", no_train)
    calls = []
    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(status="completed", output_text="- Có cảnh báo\n- Cần đánh giá\n- Chờ phê duyệt")
    fake = SimpleNamespace(interactions=SimpleNamespace(create=create))
    adapter = GeminiNarrativeAdapter(model_name="gemini-3.6-flash", client_factory=lambda _: fake)
    runner = EndToEndDemoRunner(zeek_dir=EXAMPLE, zeek_checkpoint=checkpoint, output_stream=io.StringIO(),
                                llm_provider="gemini", narrative_generator=adapter)
    result = runner.run(export_dir=tmp_path, max_incidents=0)
    assert len(calls) == result["incidents_processed"] == 3
    assert result["detection"]["sessions"] == 10
    assert result["detection"]["protocols"] == {"ssh": 9, "tls": 1}
    assert not calls[0]["store"]
    assert all(v not in str(calls) for v in ("192.0.2.", "sample0", "attack_label", "198.51.100."))
    items = result["incident_summaries"]
    assert {i["retest_outcome"] for i in items} == {"ALERTS_PERSIST", "NO_LATER_WINDOW"}
    assert all(i["briefing"]["provider"] == "gemini" and not i["network_state_mutated"] for i in items)
    assert result["os_commands_generated_or_executed"] == 0
    incidents = json.loads((tmp_path / "incidents.json").read_text())["incidents"]
    assert incidents[0]["evidence_graph"] and incidents[0]["verification"]
    assert all(m["technique_id"] != "T1021.004" for i in incidents for m in i["attack_mappings"])
    assert (tmp_path / "scored_sessions.parquet").exists()
    assert "RECORDED_WINDOW_REVIEW" in (tmp_path / "audit_trail.json").read_text()


def test_cli_no_alert(tmp_path, checkpoint):
    write_tls(tmp_path)
    release = joblib.load(checkpoint)
    release["threshold"] = 1.
    joblib.dump(release, tmp_path / "high.joblib")
    assert main(["--zeek-dir", str(tmp_path), "--zeek-checkpoint", str(tmp_path / "high.joblib"),
                 "--export-dir", str(tmp_path)]) == 0
    result = json.loads((tmp_path / "demo_summary.json").read_text())
    assert result["incidents_processed"] == result["detection"]["fusion_alerts"] == 0


def test_bad_sensor_sources(tmp_path):
    with pytest.raises(ValueError, match="Expected one conn"):
        load_sensor(tmp_path)
    line = (EXAMPLE / "conn.jsonl").read_text().splitlines()[0]
    (tmp_path / "conn.log").write_text(line + "\n" + line)
    with pytest.raises(ValueError, match="duplicate conn"):
        load_sensor(tmp_path)
    with pytest.raises(ValueError, match="cannot be combined"):
        EndToEndDemoRunner(zeek_dir=tmp_path, week9_report_path=Path("old.json")).run()
