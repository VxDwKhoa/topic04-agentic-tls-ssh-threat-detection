"""Recompute causal lab metadata and candidate annotations from the supplied manifest."""
import csv
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from itertools import groupby
from statistics import pstdev

SHORT_HORIZONS = (50, 100, 250)
SHORT_COUNTS = tuple(f"prior_connections_{ms}ms" for ms in SHORT_HORIZONS)
COLD_START = ("is_new_src_host", "is_new_src_in_context")
ANNOTATIONS = ("attack_family", "attack_layers", "attack_mapping", "attack_mapping_candidate", "attack_mapping_status")
ROLES = {
    "tls": ("tls_client", "tls_service"),
    "ssh": ("ssh_client", "ssh_server"),
    "tcp": ("health_check_client", "tcp_service"),
}
TAXONOMY = {
    "benign": ("benign", "", ""),
    "tls_policy_violation": ("crypto_policy", "L5/L6", ""),
    "cert_identity_anomaly": ("certificate_identity", "L5/L6", ""),
    "aitm_fixture": ("intermediary_routing", "L5/L6", "T1557"),
    "encrypted_beacon": ("beacon_like_timing", "L3/L4|L5/L6", "T1573"),
    "ssh_bruteforce_behavior": ("ssh_connection_churn", "L3/L4|L5/L6", "T1110"),
    "ssh_crypto_policy_violation": ("crypto_policy", "L5/L6", ""),
    "ssh_new_path": ("ssh_new_administrative_path", "L3/L4|L5/L6", "T1021.004"),
    "scan/dos_context": ("tcp_connection_burst", "L3/L4", ""),
}

TIME_CONTEXT = ("session_rate_5m", "fanout_5m", "previous_gap_in_window_s", "recent_session_gap_std_s",
                *SHORT_COUNTS, "recent_window_gap_std_s")
GRAPH_CONTEXT = ("new_edge_score", *COLD_START)


def timestamp(row):
    ts = datetime.fromisoformat(row["ts_start"].replace("Z", "+00:00"))
    if ts.utcoffset() is None:
        raise ValueError("Expected timezone-aware ts_start")
    return ts.astimezone(timezone.utc)


def seconds(value):
    return format(value, ".9f").rstrip("0").rstrip(".")


def add_context(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["security_proto"], row["src_host_token"])].append((timestamp(row), row))
    for members in groups.values():
        history = deque()
        target_counts = Counter()
        previous_window = {}
        seen_targets = set()
        previous_edge = defaultdict(lambda: deque(maxlen=4))
        for current, peers in groupby(sorted(members, key=lambda item: item[0]), key=lambda item: item[0]):
            peers = [row for _, row in peers]
            now = current.timestamp()
            while history and now-history[0][0] > 300:
                _, expired_target = history.popleft()
                target_counts[expired_target] -= 1
                if not target_counts[expired_target]:
                    del target_counts[expired_target]
            for row in peers:
                target, window = row["dst_host_token"], row["window_id"]
                prior = [t for t in previous_edge[target] if now-t <= 300] + [now]
                gaps = [b-a for a, b in zip(prior, prior[1:])]
                row.update(
                    session_rate_5m=seconds(len(history)/5),
                    fanout_5m=str(len(target_counts)),
                    previous_gap_in_window_s=seconds(now-previous_window[window]) if window in previous_window else "",
                    recent_session_gap_std_s=seconds(pstdev(gaps)) if len(gaps) >= 2 else "",
                    new_edge_score=str(int(target not in seen_targets)) if seen_targets else "",
                )
            for row in peers:
                target = row["dst_host_token"]
                history.append((now, target))
                target_counts[target] += 1
                seen_targets.add(target)
                previous_edge[target].append(now)
                previous_window[row["window_id"]] = now


def times(rows):
    for ts, group in groupby(sorted(rows, key=timestamp), key=timestamp):
        yield ts.timestamp(), list(group)


def by_source(rows, *, isolate_tcp):
    groups = defaultdict(list)
    for row in rows:
        tcp_window = row["window_id"] if isolate_tcp and row["security_proto"] == "tcp" else None
        groups[(row["security_proto"], row["src_host_token"], tcp_window)].append(row)
    return groups


def compute_context(rows):
    # Reuse the existing causal five-minute/edge implementation. Holding TCP
    # windows apart prevents the fixed burst-before-control lab schedule from
    # transferring one fixture's history into another fixture's features.
    tcp_groups = defaultdict(list)
    other = []
    for row in rows:
        if row["security_proto"] == "tcp":
            tcp_groups[row["window_id"]].append(row)
        else:
            other.append(row)
    add_context(other)
    for group in tcp_groups.values():
        add_context(group)

    for members in by_source(rows, isolate_tcp=False).values():
        seen = False
        for _, peers in times(members):
            for row in peers:
                row["is_new_src_host"] = str(int(not seen))
            seen = True

    for members in by_source(rows, isolate_tcp=True).values():
        short = deque()
        seen_targets = set()
        window_stamps = defaultdict(lambda: deque(maxlen=4))
        for now, peers in times(members):
            while short and now-short[0] > SHORT_HORIZONS[-1]/1000:
                short.popleft()
            for row in peers:
                target = row["dst_host_token"]
                row["new_edge_score"] = str(int(target not in seen_targets))
                row["is_new_src_in_context"] = str(int(not seen_targets))
                for ms, name in zip(SHORT_HORIZONS, SHORT_COUNTS):
                    row[name] = str(sum(now-prev <= ms/1000 for prev in short))
                stamps = [*window_stamps[row["window_id"]], now]
                gaps = [b-a for a,b in zip(stamps, stamps[1:])]
                row["recent_window_gap_std_s"] = seconds(pstdev(gaps)) if len(gaps) >= 2 else ""
            short.extend([now]*len(peers))
            for window in {row["window_id"] for row in peers}:
                window_stamps[window].append(now)
            seen_targets.update(row["dst_host_token"] for row in peers)


def annotate(rows):
    for row in rows:
        label = row["attack_label"]
        row["src_role"], row["dst_role"] = ROLES[row["security_proto"]]
        family, layers, candidate = TAXONOMY[label]
        row.update(attack_family=family, attack_layers=layers, attack_mapping="",
                   attack_mapping_candidate=candidate,
                   attack_mapping_status="candidate_only" if candidate else
                   "not_applicable" if label == "benign" else "insufficient_evidence")


def verify_manifest(path):
    with path.open(encoding="utf8", newline="") as stream:
        original = list(csv.DictReader(stream))
    derived = [dict(row) for row in original]
    compute_context(derived)
    annotate(derived)
    for source, rebuilt in zip(original, derived):
        if source != rebuilt:
            inconsistent = [k for k in rebuilt if source.get(k) != rebuilt[k]]
            raise ValueError(f"Manifest derivation mismatch in {inconsistent}")
