"""Presentation of verified incident evidence, independent of the narrative provider."""
import textwrap

# Enterprise tactics used by the mapper: https://attack.mitre.org/tactics/enterprise/
TACTICS = {
    "Credential Access": "TA0006", "Discovery": "TA0007",
    "Lateral Movement": "TA0008", "Command and Control": "TA0011",
    "Exfiltration": "TA0010", "Impact": "TA0040",
}


def field(label, value):
    prefix = f"  {label:<15}  "
    text = " ".join(str(value).split()) or "-"
    return textwrap.fill(text, width=88, initial_indent=prefix,
                         subsequent_indent=" " * len(prefix), break_on_hyphens=False)


def incident_lines(data, plan, index, count, replay):
    triage = data.get("triage_summary") or {}
    behavior = (data.get("enrichment") or {}).get("behavioral_context") or {}
    yield f"\n[{index}/{count}] INCIDENT  {plan.incident_id}"
    yield field("Host", plan.target_host_token)
    yield field("Environment", f"{plan.environment}  |  Asset criticality: {plan.asset_criticality}")
    yield field("Severity", f"{plan.severity.upper()}  |  Max fusion score: {plan.max_s_total:.3f}")
    verification = data.get("verification") or {}
    if "verified_malicious" in verification:
        yield field("Verification", "Malicious" if verification["verified_malicious"] else "Malicious activity unconfirmed")
    if triage.get("active_reason_codes"):
        yield field("Reason codes", ", ".join(triage["active_reason_codes"]))
    yield field("Window", triage.get("window_id", data.get("window_id", "unknown")))
    yield field("Flows", f"{triage.get('total_flow_count', '?')} total | {plan.alerted_flow_count} agent flagged")
    if triage.get("fusion_alert_count") is not None:
        yield field("Fusion alerts", triage["fusion_alert_count"])
    if triage.get("evidence_sample_count") is not None:
        yield field("Evidence sample", triage["evidence_sample_count"])
    if "syn_only_flow_count" in behavior:
        count = behavior["syn_only_flow_count"]
        yield field("SYN-only", count if count is not None else "N/A (missing TCP history)")
    if "no_response_count" in behavior:
        yield field("No reply", behavior["no_response_count"])
    if "sensor_checksum" in behavior and behavior.get("max_session_rate_5m") is not None:
        yield field("Peak rate", f"{behavior['max_session_rate_5m']:.1f} sessions/min (5 min rolling average)")
    if behavior.get("unique_dst_hosts") is not None:
        yield field("Target hosts", behavior["unique_dst_hosts"])
    if behavior.get("dst_ports"):
        ports = behavior["dst_ports"]
        yield field("Target ports", len(ports) if len(ports) > 12 else ", ".join(map(str, ports)))

    yield "\n[MITRE ATT&CK]"
    yield field("Source", "Saved report (replay)" if replay else "Hunting agent")
    mappings = data.get("attack_mappings") or []
    if not mappings:
        yield field("Technique", "Unmapped")
        yield field("Reason", data.get("unmapped_rationale") or "Insufficient evidence")
    for n, mapping in enumerate(mappings):
        if n:
            yield ""
        tactic = mapping.get("tactic") or "Unknown"
        yield field("Tactic", f"{TACTICS[tactic]} - {tactic}" if tactic in TACTICS else tactic)
        yield field("Technique", f"{mapping.get('technique_id', '?')} - {mapping.get('technique_name', '?')}")
        if mapping.get("confidence") is not None:
            yield field("Confidence", f"{float(mapping['confidence']):.3f}".rstrip("0").rstrip("."))
        yield field("Signals", ", ".join(mapping.get("observed_signals") or []) or "Not recorded")
        ids = mapping.get("supporting_event_ids") or mapping.get("event_ids") or []
        if ids:
            yield field("Evidence", f"{len(ids)} events  |  First ID: {ids[0]}")
        yield field("Rationale", mapping.get("rationale") or "Not recorded")

    yield "\n[RESPONSE PLAN]"
    yield field("Tier", f"{plan.tier} - {plan.tier_name}")
    yield field("Selected", ", ".join(plan.selected_actions) or "None")
    yield field("Policy", plan.policy_status)
    yield field("Human approval", "Required" if plan.human_approval_required else "Not required")
    yield field("Rollback", "Required" if plan.rollback_required else "Not required")
    if plan.auto_expire_minutes is not None:
        yield field("Expiry", f"{plan.auto_expire_minutes} min after simulated execution")
