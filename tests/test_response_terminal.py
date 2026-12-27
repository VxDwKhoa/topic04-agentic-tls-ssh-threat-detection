import io
from pathlib import Path

from src.response.demo_end_to_end import EndToEndDemoRunner

REPORT = Path(__file__).resolve().parents[1] / "report/week9_incident_evidence_graphs.json"


def test_replay_shows_all_mappings_and_abstentions_offline():
    stream = io.StringIO()
    runner = EndToEndDemoRunner(week9_report_path=REPORT, output_stream=stream)
    runner.run(max_incidents=5)
    output = stream.getvalue()
    assert output.count("[MITRE ATT&CK]") == 5
    assert "TA0007 - Discovery" in output
    assert "T1046 - Network Service Discovery" in output
    assert "evt_nfuq_12595603_12595603" in output
    assert "T1573 - Encrypted Channel" in output and "T1071.001" in output
    assert "Unmapped" in output and "Reason" in output
    assert "[AI ANALYST BRIEFING" not in output


def test_briefing_uses_selected_action_only():
    stream = io.StringIO()

    class Briefing:
        def generate(self, ctx):
            assert "[MITRE ATT&CK]" in stream.getvalue()
            assert ctx["window_id"] == 13
            assert ctx["policy_recommendation"]["proposed_actions"] == ["propose_host_isolation"]
            assert "propose_firewall_block" not in str(ctx)
            return {"narrative": "Test briefing", "provider": "mock"}

    runner = EndToEndDemoRunner(week9_report_path=REPORT, output_stream=stream,
                                llm_provider="gemini", narrative_generator=Briefing())
    runner.run(max_incidents=1)
    output = stream.getvalue()
    assert output.index("[MITRE ATT&CK]") < output.index("[RESPONSE PLAN]") < output.index("[AI ANALYST BRIEFING")
    assert "Test briefing" in output and "DENIED_BY_DEFAULT" in output
