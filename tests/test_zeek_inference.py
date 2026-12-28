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


def test_pcap_conversion_and_cleanup(tmp_path, checkpoint, monkeypatch):
    from src.features import pcap
    capture = tmp_path / "sample input.pcap"
    capture.write_bytes(b"mock capture")
    monkeypatch.setenv("GEMINI_API_KEY", "offline-test")
    monkeypatch.setattr(pcap.shutil, "which", lambda name: "/opt/zeek/bin/zeek")
    paths = []

    def convert(argv, *, cwd, env, **kw):
        if "tcp.checksum.status" in argv:
            assert "tcp.checksum.partial" in argv
            kw["stdout"].write(b"0\t\n1\t\n0\t\n1\t1\n")
            return
        assert argv == ["/opt/zeek/bin/zeek", "-r", str(capture), str(ROOT / "sensors/local.zeek")]
        assert "GEMINI_API_KEY" not in env and kw["check"]
        paths.append(Path(cwd))
        for sample in EXAMPLE.glob("*.jsonl"):
            (paths[-1] / sample.with_suffix(".log").name).write_bytes(sample.read_bytes())

    monkeypatch.setattr(pcap.subprocess, "run", convert)
    out = tmp_path / "report"
    assert main(["--pcap", str(capture), "--zeek-checkpoint", str(checkpoint),
                 "--max-incidents", "1", "--export-dir", str(out)]) == 0
    report = json.loads((out / "demo_summary.json").read_text())
    assert report["source"] == "pcap_zeek"
    assert report["detection"]["checksum_status"] == "errors_detected"
    assert report["detection"]["tcp_checksums"] == {"good": 1, "bad": 2, "other": 0, "partial": 1}
    assert report["detection"]["protocols"] == {"ssh": 9, "tls": 1}
    assert report["incidents_processed"] == 1
    assert report["incident_summaries"][0]["retest_outcome"] == "ALERTS_PERSIST"
    assert not paths[0].exists() and capture.read_bytes() == b"mock capture"
    assert not list(out.glob("*.log")) and not list(out.glob("*.pcap"))


def test_pcap_errors_and_exclusive_sources(tmp_path, monkeypatch):
    from src.features import pcap
    with pytest.raises(SystemExit) as exc:
        main(["--pcap", "x.pcap", "--zeek-dir", str(EXAMPLE)])
    assert exc.value.code == 2
    capture = tmp_path / "invalid.pcap"
    with pytest.raises(ValueError, match="existing capture"):
        pcap.load_pcap(capture)
    capture.write_bytes(b"invalid")
    monkeypatch.setattr(pcap.shutil, "which", lambda name: None)
    with pytest.raises(ValueError, match="ZEEK_BIN"):
        pcap.load_pcap(capture)
    monkeypatch.setattr(pcap.shutil, "which", lambda name: "/usr/bin/zeek")
    paths = []

    def fail(argv, *, cwd, **kwargs):
        paths.append(Path(cwd))
        (paths[-1] / "conn.log").touch()
        raise pcap.subprocess.CalledProcessError(1, argv)

    monkeypatch.setattr(pcap.subprocess, "run", fail)
    with pytest.raises(ValueError, match="Zeek exited"):
        pcap.load_pcap(capture)
    assert not paths[0].exists()


def test_full_group_statistics_survive_evidence_cap():
    from src.agent.workflow import ThreatHuntingAgent
    from src.hunting.correlator import IncidentCorrelator
    rows = pd.DataFrame([
        dict(src_host_token="host_demo", dst_host_token="host_target", flow_order_id=i,
             session_id=f"s{i}", event_id=f"e{i}", window_id=10, dst_port=100+i,
             s_total=0.8 if i < 55 else 0.2, threshold=0.46, s_classifier=0.8,
             s_rule=0.72, reason_codes=["RULE_L4_HIGH_SESSION_RATE_5M"], session_rate_5m=404.0,
             out_pkts=int(i >= 12), syn_only_observed=i < 12)
        for i in range(60)
    ])
    agent = ThreatHuntingAgent(correlator=IncidentCorrelator(sensor_checksum="errors_detected"))
    incident = agent.investigate_dataframe(rows)[0].to_dict()
    t = incident["triage_summary"]
    b = incident["enrichment"]["behavioral_context"]
    assert (t["total_flow_count"], t["alerted_flow_count"], t["fusion_alert_count"]) == (60, 60, 55)
    assert t["evidence_sample_count"] == len(t["event_ids"]) == 50
    assert b["unique_dst_ports"] == 60 and b["syn_only_flow_count"] == 12
    assert b["no_response_count"] == 12 and b["low_response_flow_ratio"] == 1
    assert not incident["verification"]["verified_malicious"]
    assert "behavioral_l5_l6" not in incident["verification"]["corroborating_channels"]
    mapping = next(m for m in incident["attack_mappings"] if m["technique_id"] == "T1046")
    assert "unique_dst_ports=60" in mapping["observed_signals"]
    assert set(mapping["event_ids"]) <= set(t["event_ids"])
    prompt = GeminiNarrativeAdapter()._build_prompt({"enrichment": incident["enrichment"]})
    assert "peak_sessions_per_minute_rolling_5min" in prompt and "max_session_rate_5m" not in prompt
    assert '"dst_ports"' not in prompt and len(b["dst_ports"]) == 60


def test_syn_history_and_checksum_opt_in(tmp_path, monkeypatch):
    from src.features import pcap
    capture = tmp_path / "mock.pcap"
    capture.write_bytes(b"mock")
    monkeypatch.setattr(pcap.shutil, "which", lambda name: None if name == "tshark" else "/bin/zeek")

    def convert(argv, *, cwd, **kw):
        assert argv[1:3] == ["-C", "-r"]
        row = json.loads((EXAMPLE / "conn.jsonl").read_text().splitlines()[0])
        row.update(history="S", resp_pkts=0, conn_state="S0")
        (Path(cwd) / "conn.log").write_text(json.dumps(row))

    monkeypatch.setattr(pcap.subprocess, "run", convert)
    df = pcap.load_pcap(capture, ignore_checksums=True)
    assert df.attrs["checksum_status"] == "ignored" and df.syn_only_observed.iloc[0]
    assert load_sensor(EXAMPLE).syn_only_observed.isna().all()
    with pytest.raises(SystemExit):
        main(["--zeek-dir", str(EXAMPLE), "--ignore-checksums"])

def test_tshark_without_partial_field(tmp_path, monkeypatch):
    from src.features import pcap
    monkeypatch.setattr(pcap.shutil, "which", lambda name: "/usr/bin/tshark")

    def tshark(argv, **kwargs):
        if "tcp.checksum.partial" in argv:
            raise pcap.subprocess.CalledProcessError(1, argv)
        kwargs["stdout"].write(b"1\n0\n2\n")

    monkeypatch.setattr(pcap.subprocess, "run", tshark)
    counts = pcap.tcp_checksum_counts(tmp_path / "mock.pcap", tmp_path, {})
    assert counts == {"bad": 1, "good": 1, "other": 1}
