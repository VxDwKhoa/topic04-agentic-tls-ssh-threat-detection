"""Batch inference against a trusted, previously fitted Zeek release."""
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.agent.workflow import ThreatHuntingAgent
from src.features.zeek_lab_loader import FUSION_ZEEK_FEATURE_COLUMNS
from src.features.zeek_sensor import load_sensor, WINDOW_SECONDS
from src.hunting.correlator import IncidentCorrelator
from src.hunting.evidence_graph import EvidenceGraphBuilder
from src.models.zeek_release import score_sessions
from src.response.schemas import RetestObservation


@dataclass
class ZeekBatch:
    scores: pd.DataFrame
    summary: dict
    incidents: list
    followups: dict


def analyze(source: Path, checkpoint_path: Path, environment, criticality, guard, *, pcap=False, ignore_checksums=False):
    if not checkpoint_path.is_file():
        raise ValueError("Missing Zeek checkpoint. Run python -m src.evaluation.final_demo once.")
    # joblib can execute code. Only load checkpoints produced by the local training run.
    checkpoint = joblib.load(checkpoint_path)
    required = {"model", "rules", "versions", "columns", "encoded", "threshold", "rule_weight"}
    if (not isinstance(checkpoint, dict) or not required <= checkpoint.keys()
            or checkpoint["columns"] != [c for c in FUSION_ZEEK_FEATURE_COLUMNS if c != "cert_spki_token"]
            or list(checkpoint["model"].feature_names_in_) != checkpoint["encoded"]
            or not 0 <= checkpoint["threshold"] <= 1 or not 0 <= checkpoint["rule_weight"] <= 1):
        raise ValueError("Incompatible Zeek release checkpoint")
    if pcap:
        from src.features.pcap import load_pcap
        metadata = load_pcap(source, ignore_checksums=ignore_checksums)
    else:
        metadata = load_sensor(source)
    checksum = metadata.attrs.get("checksum_status", "not_assessed")
    frame, _ = guard.validate_dataframe(metadata, strip_ground_truth=True, strict=True)
    # At batch start there is no prior baseline to support a new-path finding.
    frame.loc[frame.is_new_src_in_context == 1, "new_edge_score"] = np.nan
    scored = score_sessions(frame, checkpoint)
    scored["threshold"] = checkpoint["threshold"]
    scored["prediction"] = (scored.s_total >= scored.threshold).astype(int)
    if not np.isfinite(scored.s_total).all():
        raise ValueError("Non-finite fusion score")
    agent = ThreatHuntingAgent(
        correlator=IncidentCorrelator(sensor_checksum=checksum),
        graph_builder=EvidenceGraphBuilder(default_detector_versions=checkpoint["versions"]))
    groups = scored.groupby(["src_host_token", "window_id"], sort=False)
    # Keep all neighboring flows for context, including those below threshold.
    selected = scored.loc[groups.prediction.transform("max") == 1]
    incidents = agent.investigate_dataframe(
        selected, environment=environment, asset_criticality=criticality,
        include_low_signal_clusters=True,
    ) if not selected.empty else []
    incidents.sort(key=lambda item: -item.triage_summary["max_s_total"])

    followups = {}
    previous = {}
    for (host, window), rows in groups:
        if host in previous:
            followups[host, previous[host]] = RetestObservation(
                window_id=int(window), post_max_s_total=float(rows.s_total.max()),
                post_alerted_flow_count=int(rows.prediction.sum()), post_total_flow_count=len(rows),
                notes="Next recorded window for this source. No causal effect inferred.")
        previous[host] = window
    summary = dict(checksum_status=checksum, tcp_checksums=metadata.attrs.get("tcp_checksums"),
                   sessions=len(scored), protocols=scored.security_proto.value_counts().to_dict(),
                   fusion_alerts=int(scored.prediction.sum()), incidents_detected=len(incidents),
                   versions=checkpoint["versions"], threshold=checkpoint["threshold"],
                   rule_weight=checkpoint["rule_weight"], window_seconds=WINDOW_SECONDS)
    columns = ["session_id", "src_host_token", "window_id", "security_proto", "s_rule",
               "s_classifier", "s_total", "threshold", "prediction", "reason_codes"]
    return ZeekBatch(scored[columns], summary, incidents, followups)
