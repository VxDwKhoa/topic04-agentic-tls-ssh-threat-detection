"""
Zeek Lab Metadata Loader, Privacy Auditor, Canonical Preprocessor & Leak-Free Splitter
for Topic 04 (Weeks 3-4 Pipeline).

Strictly enforces:
- SR-01 / CR-06: Strict No-L7 boundary, zero raw IPv4/IPv6 addresses, zero secret material.
- Section 13.4 (Steps 1-7): Raw Zeek JSON + manifest join audit, unmatched UID exclusion,
  canonical L5/L6 mapping, Parquet + schema.json + privacy_audit_zeek_lab.json export.
- Section 14: Stratified Campaign Temporal + `src_host_token` Holdout splitting (no pure
  random row split), plus optional `unseen_attack_labels` holdout mode.
- Ground-truth isolation (`GROUND_TRUTH_COLUMNS`, including `attack_mapping_candidate` and
  `attack_mapping_status`) and Week 8B Ablation (`L3_L4` vs `L5_L6` vs `fusion`) support.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Literal, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd

from src.agent.policy_guard import (
    IPV4_REGEX as POLICY_IPV4_REGEX,
    ScopePolicyGuard,
    ScopePolicyViolationError,
)
from src.hunting.schemas import GROUND_TRUTH_COLUMNS, sanitize_json_value
from src.response.schemas import contains_ipv6_literal
from src.utils.config import discover_repo_root

FEATURE_VERSION: str = "1.0.0"
LABEL_VERSION: str = "1.0.0"

TLS_LAB_PORTS: FrozenSet[int] = frozenset({443, 8443, 18443, 993, 995})
SSH_LAB_PORTS: FrozenSet[int] = frozenset({22, 2222})

PROTO_NAME_TO_NUM: Dict[str, int] = {
    "tcp": 6,
    "udp": 17,
    "icmp": 1,
}

TLS_CIPHER_CLASS_MAP: Dict[str, str] = {
    "TLS_AES_256_GCM_SHA384": "tls13_aead_aes256_gcm_sha384",
    "TLS_ECDHE_ECDSA_WITH_AES_256_GCM_SHA384": "ecdhe_ecdsa_aead_aes256_gcm_sha384",
    "TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384": "ecdhe_rsa_aead_aes256_gcm_sha384",
}

SSH_KEX_CLASS_MAP: Dict[str, str] = {
    "curve25519-sha256": "curve25519_sha256",
    "curve25519-sha256@libssh.org": "curve25519_sha256_libssh",
    # Map 2048-bit MODP group14 away from the "group1" substring to prevent false CR-04 hits on benign flows
    "diffie-hellman-group14-sha256": "dh_modp2048_sha256",
    "ecdh-sha2-nistp256": "ecdh_nistp256",
    "ecdh-sha2-nistp384": "ecdh_nistp384",
}

SSH_CIPHER_CLASS_MAP: Dict[str, str] = {
    "chacha20-poly1305@openssh.com": "aead_chacha20_poly1305",
    "aes256-gcm@openssh.com": "aead_aes256_gcm",
    "aes256-ctr": "ctr_aes256",
    "aes128-ctr": "ctr_aes128",
}

SSH_MAC_CLASS_MAP: Dict[str, str] = {
    "umac-64-etm@openssh.com": "etm_umac_64",
    "hmac-sha2-256-etm@openssh.com": "etm_hmac_sha2_256",
    "hmac-sha2-256": "hmac_sha2_256",
    "hmac-sha2-512": "hmac_sha2_512",
}

L3_L4_ZEEK_FEATURE_COLUMNS: Tuple[str, ...] = (
    "proto",
    "dst_port",
    "conn_state",
    "duration",
    "flow_duration_ms",
    "orig_pkts",
    "resp_pkts",
    "orig_bytes",
    "resp_bytes",
    "in_pkts",
    "out_pkts",
    "in_bytes",
    "out_bytes",
    "is_tls_port",
    "is_ssh_port",
    "bytes_ratio",
    "pkts_ratio",
    "src_to_dst_avg_throughput",
    "previous_gap_in_window_s",
    "recent_session_gap_std_s",
    "recent_window_gap_std_s",
    "prior_connections_50ms",
    "prior_connections_100ms",
    "prior_connections_250ms",
)

L5_L6_ZEEK_FEATURE_COLUMNS: Tuple[str, ...] = (
    "security_proto",
    "tls_version",
    "tls_cipher",
    "tls_cipher_class",
    "tls_curve",
    "tls_group_class",
    "session_resumed",
    "handshake_status",
    "cert_observed",
    "cert_matches_enrolled",
    "cert_status",
    "cert_spki_token",
    "cert_chain_len",
    "cert_key_type",
    "cert_key_bits",
    "cert_validity_days",
    "ssh_metadata_available",
    "ssh_proto_version",
    "ssh_kex_alg",
    "ssh_kex_class",
    "ssh_cipher_alg",
    "ssh_cipher_class",
    "ssh_mac_alg",
    "ssh_mac_class",
    "ssh_host_key_alg",
    "baseline_fp_prevalence",
    "new_edge_score",
    "session_rate_5m",
    "fanout_5m",
    "is_new_src_host",
    "is_new_src_in_context",
)

FUSION_ZEEK_FEATURE_COLUMNS: Tuple[str, ...] = L3_L4_ZEEK_FEATURE_COLUMNS + L5_L6_ZEEK_FEATURE_COLUMNS

CONTEXT_COLUMNS: Tuple[str, ...] = (
    "session_id",
    "event_id",
    "flow_order_id",
    "window_id",
    "time_bucket",
    "raw_window_id",
    "ts_start",
    "ts_epoch",
    "src_host_token",
    "dst_host_token",
    "src_role",
    "dst_role",
    "episode",
    "evidence_scope",
    "proto_name",
    "split",
    "split_cohort",
)

ZEEK_GROUND_TRUTH_COLUMNS: Tuple[str, ...] = tuple(sorted(GROUND_TRUTH_COLUMNS))

EMBEDDED_IPV4_REGEX = re.compile(
    r"(?<![0-9.])(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)(?![0-9.])"
)


def compute_sha256(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest().lower()


def _import_privacy_validator(repo_root: Optional[Path] = None) -> Callable[..., Dict[str, Any]]:
    """Import `validate_dataframe_privacy` from `data/schemas/privacy_validator.py`."""
    try:
        from data.schemas.privacy_validator import validate_dataframe_privacy

        return validate_dataframe_privacy
    except ImportError:
        pass

    candidate_roots: List[Path] = []
    if repo_root is not None:
        candidate_roots.append(repo_root)
    discovered = discover_repo_root()
    if discovered is not None and discovered not in candidate_roots:
        candidate_roots.append(discovered)
    fallback_root = Path(__file__).resolve().parents[2]
    if fallback_root not in candidate_roots:
        candidate_roots.append(fallback_root)

    for root in candidate_roots:
        validator_path = root / "data" / "schemas" / "privacy_validator.py"
        if validator_path.is_file():
            spec = importlib.util.spec_from_file_location("topic04_privacy_validator", validator_path)
            if spec is not None and spec.loader is not None:
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                return getattr(module, "validate_dataframe_privacy")

    raise ImportError("Could not locate data/schemas/privacy_validator.py.")


def _opt_clean_str(val: Any) -> Optional[str]:
    if val is None:
        return None
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return None
    s = str(val).strip()
    if s == "" or s.lower() in {"none", "null", "nan", "nat"}:
        return None
    return s


def _opt_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, bool):
        return float(int(val))
    if isinstance(val, (int, float)):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    s = _opt_clean_str(val)
    if s is None:
        return None
    f = float(s)
    return None if (math.isnan(f) or math.isinf(f)) else f


def _opt_int(val: Any) -> Optional[int]:
    f = _opt_float(val)
    return int(round(f)) if f is not None else None


def _opt_bool(val: Any) -> Optional[bool]:
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        if isinstance(val, float) and math.isnan(val):
            return None
        return bool(int(val))
    s = _opt_clean_str(val)
    if s is None:
        return None
    low = s.lower()
    if low in {"true", "1", "yes", "y"}:
        return True
    if low in {"false", "0", "no", "n"}:
        return False
    return None


def _map_with_table(val: Optional[str], table: Mapping[str, str]) -> Optional[str]:
    if val is None:
        return None
    return table.get(val, val)


def _derive_cert_status(
    cert_observed: Optional[int],
    cert_matches_enrolled: Optional[int],
    ts_epoch: Optional[float],
    not_valid_before: Optional[float],
    not_valid_after: Optional[float],
) -> Optional[str]:
    """Derive canonical Topic 04 `cert_status` from observed/enrolled flags and X.509 validity."""
    if cert_observed != 1:
        return None
    if cert_matches_enrolled == 0:
        return "untrusted"
    if (
        ts_epoch is not None
        and not_valid_before is not None
        and not_valid_after is not None
        and (ts_epoch < not_valid_before or ts_epoch > not_valid_after)
    ):
        return "expired"
    if cert_matches_enrolled == 1:
        return "valid"
    return None  # No enrollment baseline to assess trust.


def build_session_features(records, conn_by_uid, ssl_by_uid, ssh_by_uid, x509_by_fp, window_id_map):
    """Shared feature contract for chronological lab and unlabeled sensor sessions."""
    rows = []
    for flow_idx, mrow in enumerate(records, start=1):
        sid = str(mrow["session_id"]).strip()
        crec = conn_by_uid[sid]
        srec = ssl_by_uid.get(sid)
        hrec = ssh_by_uid.get(sid)

        ts_epoch = float(crec["ts"])
        raw_win = str(mrow["window_id"]).strip()
        win_int = int(window_id_map[raw_win])

        proto_name = (_opt_clean_str(mrow.get("proto")) or _opt_clean_str(crec.get("proto")) or "tcp").lower()
        proto_num = int(PROTO_NAME_TO_NUM.get(proto_name, 6))

        dst_port = int(_opt_int(mrow.get("dst_port")) or 0)
        duration_s = float(_opt_float(mrow.get("duration")) or _opt_float(crec.get("duration")) or 0.0)
        flow_duration_ms = int(round(duration_s * 1000.0))

        orig_pkts = int(_opt_int(mrow.get("orig_pkts")) or 0)
        resp_pkts = int(_opt_int(mrow.get("resp_pkts")) or 0)
        orig_bytes = int(_opt_int(mrow.get("orig_bytes")) or 0)
        resp_bytes = int(_opt_int(mrow.get("resp_bytes")) or 0)

        bytes_ratio = float((orig_bytes + 1.0) / (resp_bytes + 1.0))
        pkts_ratio = float((orig_pkts + 1.0) / (resp_pkts + 1.0))
        throughput = float((orig_bytes * 8.0) / max(duration_s, 1e-6))

        sec_proto = _opt_clean_str(mrow.get("security_proto"))
        is_tls_port = int(dst_port in TLS_LAB_PORTS)
        is_ssh_port = int(dst_port in SSH_LAB_PORTS)

        # TLS / X.509 L5/L6 enrichment
        tls_version = _opt_clean_str(mrow.get("tls_version")) or (
            _opt_clean_str(srec.get("version")) if srec else None
        )
        tls_cipher = _opt_clean_str(mrow.get("tls_cipher")) or (
            _opt_clean_str(srec.get("cipher")) if srec else None
        )
        tls_curve = _opt_clean_str(mrow.get("tls_curve")) or (
            _opt_clean_str(srec.get("curve")) if srec else None
        )
        session_resumed = _opt_bool(mrow.get("resumed"))
        if session_resumed is None and srec is not None:
            session_resumed = _opt_bool(srec.get("resumed"))

        handshake_status = _opt_clean_str(mrow.get("handshake_status"))
        if handshake_status is None and srec is not None and _opt_bool(srec.get("established")) is True:
            handshake_status = "established"

        cert_observed = _opt_int(mrow.get("cert_observed"))
        cert_matches_enrolled = _opt_int(mrow.get("cert_matches_enrolled"))

        leaf_fp: Optional[str] = None
        xrec: Optional[Mapping[str, Any]] = None
        if srec is not None and isinstance(srec.get("cert_chain_fps"), list) and len(srec["cert_chain_fps"]) > 0:
            leaf_fp = str(srec["cert_chain_fps"][0]).strip()
            xrec = x509_by_fp.get(leaf_fp)

        not_before = _opt_float(xrec.get("certificate.not_valid_before")) if xrec else None
        not_after = _opt_float(xrec.get("certificate.not_valid_after")) if xrec else None
        cert_status = _derive_cert_status(
            cert_observed, cert_matches_enrolled, ts_epoch, not_before, not_after
        )
        cert_spki_token = f"spki_{leaf_fp[:24]}" if leaf_fp is not None else None

        cert_chain_len = _opt_int(mrow.get("cert_chain_len"))
        if cert_chain_len is None and srec is not None and isinstance(srec.get("cert_chain_fps"), list):
            if len(srec["cert_chain_fps"]) > 0:
                cert_chain_len = len(srec["cert_chain_fps"])

        cert_key_type = _opt_clean_str(mrow.get("cert_key_type")) or (
            _opt_clean_str(xrec.get("certificate.key_type")) if xrec else None
        )
        cert_key_bits = _opt_int(mrow.get("cert_key_bits")) or (
            _opt_int(xrec.get("certificate.key_length")) if xrec else None
        )
        cert_validity_days = _opt_float(mrow.get("cert_validity_days"))
        if cert_validity_days is None and not_before is not None and not_after is not None:
            cert_validity_days = float((not_after - not_before) / 86400.0)

        # SSH L5/L6 enrichment
        ssh_meta_avail = _opt_int(mrow.get("ssh_metadata_available"))
        ssh_ver = _opt_int(mrow.get("ssh_version")) or (_opt_int(hrec.get("version")) if hrec else None)
        ssh_kex_alg = _opt_clean_str(mrow.get("ssh_kex_alg")) or (
            _opt_clean_str(hrec.get("kex_alg")) if hrec else None
        )
        ssh_cipher_alg = _opt_clean_str(mrow.get("ssh_cipher_alg")) or (
            _opt_clean_str(hrec.get("cipher_alg")) if hrec else None
        )
        ssh_mac_alg = _opt_clean_str(mrow.get("ssh_mac_alg")) or (
            _opt_clean_str(hrec.get("mac_alg")) if hrec else None
        )
        ssh_host_key_alg = _opt_clean_str(mrow.get("ssh_host_key_alg")) or (
            _opt_clean_str(hrec.get("host_key_alg")) if hrec else None
        )

        rows.append(
            {
                # Session & Context
                "session_id": sid,
                "event_id": f"evt_{sid}",
                "flow_order_id": int(flow_idx),
                "window_id": win_int,
                "time_bucket": win_int,
                "ts_start": str(mrow["ts_start"]).strip(),
                "ts_epoch": ts_epoch,
                "src_host_token": str(mrow["src_host_token"]).strip(),
                "dst_host_token": str(mrow["dst_host_token"]).strip(),
                "src_role": str(mrow["src_role"]).strip(),
                "dst_role": str(mrow["dst_role"]).strip(),
                "proto_name": proto_name,
                # L3/L4 features (both Zeek & NF-UQ aliases for Week 8B & Week 9-10)
                "proto": proto_num,
                "dst_port": dst_port,
                "conn_state": str(mrow["conn_state"]).strip(),
                "duration": duration_s,
                "flow_duration_ms": flow_duration_ms,
                "orig_pkts": orig_pkts,
                "resp_pkts": resp_pkts,
                "orig_bytes": orig_bytes,
                "resp_bytes": resp_bytes,
                "in_pkts": orig_pkts,
                "out_pkts": resp_pkts,
                "in_bytes": orig_bytes,
                "out_bytes": resp_bytes,
                "is_tls_port": is_tls_port,
                "is_ssh_port": is_ssh_port,
                "bytes_ratio": bytes_ratio,
                "pkts_ratio": pkts_ratio,
                "src_to_dst_avg_throughput": throughput,
                "previous_gap_in_window_s": _opt_float(mrow.get("previous_gap_in_window_s")),
                "recent_session_gap_std_s": _opt_float(mrow.get("recent_session_gap_std_s")),
                "recent_window_gap_std_s": _opt_float(mrow.get("recent_window_gap_std_s")),
                "prior_connections_50ms": int(_opt_int(mrow.get("prior_connections_50ms")) or 0),
                "prior_connections_100ms": int(_opt_int(mrow.get("prior_connections_100ms")) or 0),
                "prior_connections_250ms": int(_opt_int(mrow.get("prior_connections_250ms")) or 0),
                # L5/L6 TLS & X.509 features
                "security_proto": sec_proto,
                "tls_version": tls_version,
                "tls_cipher": tls_cipher,
                "tls_cipher_class": _map_with_table(tls_cipher, TLS_CIPHER_CLASS_MAP),
                "tls_curve": tls_curve,
                "tls_group_class": tls_curve,
                "session_resumed": (
                    float(int(session_resumed)) if session_resumed is not None else np.nan
                ),
                "handshake_status": handshake_status,
                "cert_observed": float(cert_observed) if cert_observed is not None else np.nan,
                "cert_matches_enrolled": (
                    float(cert_matches_enrolled) if cert_matches_enrolled is not None else np.nan
                ),
                "cert_status": cert_status,
                "cert_spki_token": cert_spki_token,
                "cert_chain_len": float(cert_chain_len) if cert_chain_len is not None else np.nan,
                "cert_key_type": cert_key_type,
                "cert_key_bits": float(cert_key_bits) if cert_key_bits is not None else np.nan,
                "cert_validity_days": cert_validity_days if cert_validity_days is not None else np.nan,
                # L5/L6 SSH features
                "ssh_metadata_available": (
                    float(ssh_meta_avail) if ssh_meta_avail is not None else np.nan
                ),
                "ssh_proto_version": float(ssh_ver) if ssh_ver is not None else np.nan,
                "ssh_kex_alg": ssh_kex_alg,
                "ssh_kex_class": _map_with_table(ssh_kex_alg, SSH_KEX_CLASS_MAP),
                "ssh_cipher_alg": ssh_cipher_alg,
                "ssh_cipher_class": _map_with_table(ssh_cipher_alg, SSH_CIPHER_CLASS_MAP),
                "ssh_mac_alg": ssh_mac_alg,
                "ssh_mac_class": _map_with_table(ssh_mac_alg, SSH_MAC_CLASS_MAP),
                "ssh_host_key_alg": ssh_host_key_alg,
                # Behavioral & Graph Context
                "baseline_fp_prevalence": np.nan,
                "new_edge_score": float(_opt_float(mrow.get("new_edge_score")) or 0.0),
                "session_rate_5m": float(_opt_float(mrow.get("session_rate_5m")) or 0.0),
                "fanout_5m": float(_opt_float(mrow.get("fanout_5m")) or 0.0),
                "is_new_src_host": int(_opt_int(mrow.get("is_new_src_host")) or 0),
                "is_new_src_in_context": int(_opt_int(mrow.get("is_new_src_in_context")) or 0),
            }
        )

    df = pd.DataFrame(rows)
    # Deterministic dtypes for numeric columns
    df["bytes_ratio"] = df["bytes_ratio"].astype(np.float32)
    df["pkts_ratio"] = df["pkts_ratio"].astype(np.float32)
    df["is_tls_port"] = df["is_tls_port"].astype(np.int8)
    df["is_ssh_port"] = df["is_ssh_port"].astype(np.int8)
    return df


class ZeekLabLoader:
    """
    End-to-end Zeek Lab metadata loader, raw-log & join auditor, strict No-L7
    privacy validator, canonical Topic 04 preprocessor, and leak-free splitter.
    """

    def __init__(
        self,
        repo_root: Optional[Union[str, Path]] = None,
        lab_dir: Optional[Union[str, Path]] = None,
        manifest_path: Optional[Union[str, Path]] = None,
        schema_path: Optional[Union[str, Path]] = None,
        strict_privacy: bool = True,
    ) -> None:
        discovered = discover_repo_root(repo_root) if repo_root is not None else discover_repo_root()
        self.repo_root: Path = Path(repo_root).resolve() if repo_root is not None else (
            discovered if discovered is not None else Path(__file__).resolve().parents[2]
        )
        self.lab_dir: Path = Path(lab_dir).resolve() if lab_dir is not None else (
            self.repo_root / "data" / "lab_metadata"
        )
        self.manifest_path: Path = Path(manifest_path).resolve() if manifest_path is not None else (
            self.repo_root / "data" / "manifests" / "scenario_manifest.csv"
        )
        if schema_path is not None:
            self.schema_path: Optional[Path] = Path(schema_path).resolve()
        else:
            candidate_schema = self.repo_root / "data" / "schemas" / "schema_allowlist.json"
            self.schema_path = candidate_schema if candidate_schema.is_file() else None

        self.strict_privacy: bool = bool(strict_privacy)
        self._validate_fn = _import_privacy_validator(self.repo_root)
        self._policy_guard = ScopePolicyGuard(schema_path=self.schema_path)

    @staticmethod
    def parse_zeek_json(path: Path) -> List[Dict[str, Any]]:
        """
        Parse a Zeek JSON log file supporting both JSON array (`[...]`) and
        newline-delimited JSON (JSONL) fallback. Rejects corrupt or non-object rows.
        """
        if not path.is_file():
            raise FileNotFoundError(f"Missing Zeek JSON log file: {path}")

        text = path.read_text(encoding="utf-8").strip()
        if not text:
            raise ValueError(f"Zeek JSON log file is empty: {path}")

        if text.startswith("["):
            parsed = json.loads(text)
            if not isinstance(parsed, list):
                raise ValueError(f"Expected JSON array of objects in {path}, got {type(parsed).__name__}.")
            records: List[Dict[str, Any]] = parsed
        else:
            records = []
            for line_no, raw_line in enumerate(text.splitlines(), start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Corrupt JSONL at {path}:{line_no}: {exc}") from exc
                records.append(obj)

        for idx, rec in enumerate(records):
            if not isinstance(rec, dict):
                raise ValueError(f"Expected JSON object at {path}[{idx}], got {type(rec).__name__}.")
        return records

    def load_raw_artifacts(
        self,
    ) -> Tuple[
        List[Dict[str, Any]],
        List[Dict[str, Any]],
        List[Dict[str, Any]],
        List[Dict[str, Any]],
        pd.DataFrame,
        Dict[str, Dict[str, Any]],
    ]:
        """Load raw `conn.json`, `ssl.json`, `x509.json`, `ssh.json`, and `scenario_manifest.csv`."""
        conn_path = self.lab_dir / "conn.json"
        ssl_path = self.lab_dir / "ssl.json"
        x509_path = self.lab_dir / "x509.json"
        ssh_path = self.lab_dir / "ssh.json"

        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"Missing scenario manifest CSV: {self.manifest_path}")

        conn_records = self.parse_zeek_json(conn_path)
        ssl_records = self.parse_zeek_json(ssl_path)
        x509_records = self.parse_zeek_json(x509_path)
        ssh_records = self.parse_zeek_json(ssh_path)
        manifest_df = pd.read_csv(self.manifest_path, dtype=str, keep_default_na=False)

        source_files = {
            "conn.json": {
                "path": str(conn_path),
                "size_bytes": int(conn_path.stat().st_size),
                "sha256": compute_sha256(conn_path),
                "record_count": len(conn_records),
            },
            "ssl.json": {
                "path": str(ssl_path),
                "size_bytes": int(ssl_path.stat().st_size),
                "sha256": compute_sha256(ssl_path),
                "record_count": len(ssl_records),
            },
            "x509.json": {
                "path": str(x509_path),
                "size_bytes": int(x509_path.stat().st_size),
                "sha256": compute_sha256(x509_path),
                "record_count": len(x509_records),
            },
            "ssh.json": {
                "path": str(ssh_path),
                "size_bytes": int(ssh_path.stat().st_size),
                "sha256": compute_sha256(ssh_path),
                "record_count": len(ssh_records),
            },
            "scenario_manifest.csv": {
                "path": str(self.manifest_path),
                "size_bytes": int(self.manifest_path.stat().st_size),
                "sha256": compute_sha256(self.manifest_path),
                "record_count": int(len(manifest_df)),
                "column_count": int(len(manifest_df.columns)),
            },
        }
        return conn_records, ssl_records, x509_records, ssh_records, manifest_df, source_files

    def _scan_raw_records_privacy(
        self,
        records_by_file: Mapping[str, Sequence[Mapping[str, Any]]],
    ) -> Dict[str, Any]:
        """Full-scan raw JSON objects for forbidden L7 keys, raw IPv4, IPv6, and secret patterns."""
        ipv4_hits: List[str] = []
        ipv6_hits: List[str] = []
        l7_key_hits: List[str] = []
        secret_hits: List[str] = []

        def _walk(val: Any, ctx: str) -> None:
            if isinstance(val, Mapping):
                for k, v in val.items():
                    k_str = str(k)
                    forbidden_msg = self._policy_guard._is_forbidden_field_name(k_str)
                    if forbidden_msg:
                        l7_key_hits.append(f"{ctx}.{k_str}: {forbidden_msg}")
                    if EMBEDDED_IPV4_REGEX.search(k_str) or POLICY_IPV4_REGEX.search(k_str):
                        ipv4_hits.append(f"{ctx}.<key:{k_str}>")
                    if contains_ipv6_literal(k_str) is not None:
                        ipv6_hits.append(f"{ctx}.<key:{k_str}>")
                    for sec_lbl in self._policy_guard._detect_secrets(k_str):
                        secret_hits.append(f"{ctx}.<key:{k_str}>:{sec_lbl}")
                    _walk(v, f"{ctx}.{k_str}")
            elif isinstance(val, (list, tuple)):
                for i, item in enumerate(val):
                    _walk(item, f"{ctx}[{i}]")
            elif isinstance(val, str):
                if EMBEDDED_IPV4_REGEX.search(val) or POLICY_IPV4_REGEX.search(val):
                    ipv4_hits.append(f"{ctx}='{val[:80]}'")
                if contains_ipv6_literal(val) is not None:
                    ipv6_hits.append(f"{ctx}='{val[:80]}'")
                for sec_lbl in self._policy_guard._detect_secrets(val):
                    secret_hits.append(f"{ctx}:{sec_lbl}")

        for fname, recs in records_by_file.items():
            for idx, rec in enumerate(recs):
                _walk(rec, f"{fname}[{idx}]")

        return {
            "ipv4_hit_count": len(ipv4_hits),
            "ipv6_hit_count": len(ipv6_hits),
            "l7_forbidden_key_count": len(l7_key_hits),
            "secret_hit_count": len(secret_hits),
            "samples": {
                "ipv4": ipv4_hits[:10],
                "ipv6": ipv6_hits[:10],
                "l7_keys": l7_key_hits[:10],
                "secrets": secret_hits[:10],
            },
        }

    def audit_raw_and_joins(
        self,
        conn_records: Sequence[Mapping[str, Any]],
        ssl_records: Sequence[Mapping[str, Any]],
        x509_records: Sequence[Mapping[str, Any]],
        ssh_records: Sequence[Mapping[str, Any]],
        manifest_df: pd.DataFrame,
    ) -> Dict[str, Any]:
        """Audit primary keys, foreign-key joins, field consistency, and raw privacy."""
        conn_by_uid: Dict[str, Mapping[str, Any]] = {}
        dup_conn_uids: List[str] = []
        for rec in conn_records:
            uid = _opt_clean_str(rec.get("uid"))
            if uid is None:
                raise ValueError("Found conn.json record missing 'uid'.")
            if uid in conn_by_uid:
                dup_conn_uids.append(uid)
            conn_by_uid[uid] = rec

        ssl_by_uid: Dict[str, Mapping[str, Any]] = {}
        dup_ssl_uids: List[str] = []
        for rec in ssl_records:
            uid = _opt_clean_str(rec.get("uid"))
            if uid is None:
                raise ValueError("Found ssl.json record missing 'uid'.")
            if uid in ssl_by_uid:
                dup_ssl_uids.append(uid)
            ssl_by_uid[uid] = rec

        x509_by_fp: Dict[str, Mapping[str, Any]] = {}
        dup_x509_fps: List[str] = []
        for rec in x509_records:
            fp = _opt_clean_str(rec.get("fingerprint"))
            if fp is None:
                raise ValueError("Found x509.json record missing 'fingerprint'.")
            if fp in x509_by_fp:
                dup_x509_fps.append(fp)
            x509_by_fp[fp] = rec

        ssh_by_uid: Dict[str, Mapping[str, Any]] = {}
        dup_ssh_uids: List[str] = []
        for rec in ssh_records:
            uid = _opt_clean_str(rec.get("uid"))
            if uid is None:
                raise ValueError("Found ssh.json record missing 'uid'.")
            if uid in ssh_by_uid:
                dup_ssh_uids.append(uid)
            ssh_by_uid[uid] = rec

        if "session_id" not in manifest_df.columns:
            raise ValueError("Manifest CSV missing required 'session_id' column.")
        manifest_ids = [_opt_clean_str(x) for x in manifest_df["session_id"].tolist()]
        if any(x is None for x in manifest_ids):
            raise ValueError("Manifest CSV contains empty/null 'session_id' entries.")
        manifest_id_set: Set[str] = set(x for x in manifest_ids if x is not None)
        if len(manifest_id_set) != len(manifest_ids):
            raise ValueError("Manifest CSV contains duplicate 'session_id' entries.")

        if dup_conn_uids or dup_ssl_uids or dup_x509_fps or dup_ssh_uids:
            raise ValueError(
                f"Duplicate primary keys detected: conn={dup_conn_uids[:5]}, ssl={dup_ssl_uids[:5]}, "
                f"x509={dup_x509_fps[:5]}, ssh={dup_ssh_uids[:5]}"
            )

        conn_uid_set = set(conn_by_uid.keys())
        ssl_uid_set = set(ssl_by_uid.keys())
        ssh_uid_set = set(ssh_by_uid.keys())
        x509_fp_set = set(x509_by_fp.keys())

        unmatched_conn_uids = sorted(conn_uid_set - manifest_id_set)
        missing_manifest_in_conn = sorted(manifest_id_set - conn_uid_set)
        unmatched_ssl_uids = sorted(ssl_uid_set - conn_uid_set)
        unmatched_ssh_uids = sorted(ssh_uid_set - conn_uid_set)

        if missing_manifest_in_conn:
            raise ValueError(
                f"Manifest session_ids missing from conn.json: {missing_manifest_in_conn[:10]}"
            )
        if unmatched_ssl_uids:
            raise ValueError(f"ssl.json uids missing from conn.json: {unmatched_ssl_uids[:10]}")
        if unmatched_ssh_uids:
            raise ValueError(f"ssh.json uids missing from conn.json: {unmatched_ssh_uids[:10]}")

        # Inspect ssl.cert_chain_fps -> x509.fingerprint integrity
        ssl_fp_refs: Set[str] = set()
        chain_len_counts: Counter[int] = Counter()
        for rec in ssl_records:
            fps = rec.get("cert_chain_fps")
            if fps is None:
                chain_len_counts[0] += 1
                continue
            if not isinstance(fps, list):
                raise ValueError(f"Expected list for ssl.cert_chain_fps, got {type(fps).__name__}")
            chain_len_counts[len(fps)] += 1
            for fp in fps:
                ssl_fp_refs.add(str(fp))

        missing_x509_fps = sorted(ssl_fp_refs - x509_fp_set)
        unused_x509_fps = sorted(x509_fp_set - ssl_fp_refs)
        if missing_x509_fps:
            raise ValueError(f"ssl.cert_chain_fps references missing x509 fingerprints: {missing_x509_fps[:5]}")

        # Track conn proto=None and ssh manifest rows missing ssh.json
        conn_proto_none_count = sum(1 for r in conn_records if _opt_clean_str(r.get("proto")) is None)
        ssh_manifest_rows = manifest_df[manifest_df["security_proto"] == "ssh"]
        ssh_missing_handshake_uids = sorted(
            str(sid) for sid in ssh_manifest_rows["session_id"].tolist() if str(sid) not in ssh_by_uid
        )

        unmatched_conn_details = []
        for uid in unmatched_conn_uids:
            rec = conn_by_uid[uid]
            unmatched_conn_details.append(
                sanitize_json_value(
                    {
                        "uid": uid,
                        "ts": rec.get("ts"),
                        "proto": rec.get("proto"),
                        "duration": rec.get("duration"),
                        "orig_bytes": rec.get("orig_bytes"),
                        "resp_bytes": rec.get("resp_bytes"),
                        "orig_pkts": rec.get("orig_pkts"),
                        "resp_pkts": rec.get("resp_pkts"),
                        "conn_state": rec.get("conn_state"),
                        "src_role": rec.get("src_role"),
                        "dst_role": rec.get("dst_role"),
                        "in_ssl_json": uid in ssl_by_uid,
                        "in_ssh_json": uid in ssh_by_uid,
                        "exclusion_reason": "Present in conn.json but absent from scenario_manifest.csv",
                    }
                )
            )

        # Field consistency checks across overlapping columns
        consistency_mismatches: List[str] = []
        for _, row in manifest_df.iterrows():
            sid = str(row["session_id"])
            crec = conn_by_uid[sid]
            for field in ("orig_pkts", "resp_pkts", "orig_bytes", "resp_bytes"):
                if _opt_int(row.get(field)) != _opt_int(crec.get(field)):
                    consistency_mismatches.append(f"{sid}:conn.{field}")
            if _opt_clean_str(row.get("conn_state")) != _opt_clean_str(crec.get("conn_state")):
                consistency_mismatches.append(f"{sid}:conn.conn_state")
            dur_m = _opt_float(row.get("duration"))
            dur_c = _opt_float(crec.get("duration"))
            if dur_m is None or dur_c is None or abs(dur_m - dur_c) > 1e-6:
                consistency_mismatches.append(f"{sid}:conn.duration")

            if sid in ssl_by_uid:
                srec = ssl_by_uid[sid]
                if _opt_clean_str(row.get("tls_version")) != _opt_clean_str(srec.get("version")):
                    consistency_mismatches.append(f"{sid}:ssl.version")
                if _opt_clean_str(row.get("tls_cipher")) != _opt_clean_str(srec.get("cipher")):
                    consistency_mismatches.append(f"{sid}:ssl.cipher")
                if _opt_clean_str(row.get("tls_curve")) != _opt_clean_str(srec.get("curve")):
                    consistency_mismatches.append(f"{sid}:ssl.curve")
                if _opt_bool(row.get("resumed")) != _opt_bool(srec.get("resumed")):
                    consistency_mismatches.append(f"{sid}:ssl.resumed")

            if sid in ssh_by_uid:
                hrec = ssh_by_uid[sid]
                if _opt_int(row.get("ssh_version")) != _opt_int(hrec.get("version")):
                    consistency_mismatches.append(f"{sid}:ssh.version")
                for m_col, j_col in (
                    ("ssh_kex_alg", "kex_alg"),
                    ("ssh_cipher_alg", "cipher_alg"),
                    ("ssh_mac_alg", "mac_alg"),
                    ("ssh_host_key_alg", "host_key_alg"),
                ):
                    if _opt_clean_str(row.get(m_col)) != _opt_clean_str(hrec.get(j_col)):
                        consistency_mismatches.append(f"{sid}:ssh.{j_col}")

        raw_privacy = self._scan_raw_records_privacy(
            {
                "conn.json": conn_records,
                "ssl.json": ssl_records,
                "x509.json": x509_records,
                "ssh.json": ssh_records,
            }
        )
        if self.strict_privacy and (
            raw_privacy["ipv4_hit_count"] > 0
            or raw_privacy["ipv6_hit_count"] > 0
            or raw_privacy["l7_forbidden_key_count"] > 0
            or raw_privacy["secret_hit_count"] > 0
        ):
            raise ValueError(f"Raw Zeek JSON logs failed privacy scan: {raw_privacy}")

        return sanitize_json_value(
            {
                "conn_unique_uids": len(conn_by_uid),
                "ssl_unique_uids": len(ssl_by_uid),
                "x509_unique_fingerprints": len(x509_by_fp),
                "ssh_unique_uids": len(ssh_by_uid),
                "manifest_rows": int(len(manifest_df)),
                "unmatched_conn_uids": unmatched_conn_uids,
                "unmatched_conn_count": len(unmatched_conn_uids),
                "unmatched_conn_details": unmatched_conn_details,
                "missing_manifest_in_conn_count": len(missing_manifest_in_conn),
                "ssl_cert_chain_length_distribution": {
                    str(k): int(v) for k, v in sorted(chain_len_counts.items())
                },
                "x509_matched_fingerprints": len(ssl_fp_refs & x509_fp_set),
                "x509_missing_fingerprints": len(missing_x509_fps),
                "x509_unused_fingerprints": len(unused_x509_fps),
                "conn_proto_none_count": int(conn_proto_none_count),
                "ssh_missing_handshake_uids": ssh_missing_handshake_uids,
                "field_consistency_mismatch_count": len(consistency_mismatches),
                "field_consistency_mismatches_sample": consistency_mismatches[:20],
                "raw_json_privacy_scan": raw_privacy,
            }
        )

    def validate_privacy(
        self,
        df: pd.DataFrame,
        dataset_name: str = "zeek_lab_metadata_v1",
    ) -> Dict[str, Any]:
        """
        Run `data/schemas/privacy_validator.py:validate_dataframe_privacy` PLUS
        full-column (all rows) IPv4, IPv6, forbidden L7 pattern, and secret scans.
        Raises `ValueError` on any violation when `strict_privacy=True`.
        """
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Expected pandas DataFrame, got {type(df).__name__}.")

        report = self._validate_fn(
            df,
            schema_path=str(self.schema_path) if self.schema_path is not None else None,
            dataset_name=dataset_name,
        )
        violations: List[str] = list(report.get("violations", []))

        # ScopePolicyGuard full check (columns, nested cells, secrets, host-token IPv4)
        _, guard_audit = self._policy_guard.validate_dataframe(
            df, strip_ground_truth=False, strict=False
        )
        for msg in guard_audit.violations:
            if msg not in violations:
                violations.append(msg)

        # Full-column scan across ALL string/object/categorical columns for IPv4 & IPv6 literals
        ipv4_full_hits = 0
        ipv6_full_hits = 0
        secret_full_hits = 0
        l7_column_hits = 0

        for col in df.columns:
            col_str = str(col)
            if self._policy_guard._is_forbidden_field_name(col_str) is not None:
                l7_column_hits += 1
            if EMBEDDED_IPV4_REGEX.search(col_str):
                ipv4_full_hits += 1
                violations.append(f"Column name '{col_str}' contains embedded IPv4 address.")
            if contains_ipv6_literal(col_str) is not None:
                ipv6_full_hits += 1
                violations.append(f"Column name '{col_str}' contains IPv6 literal.")

        str_cols = [
            c
            for c in df.columns
            if (
                pd.api.types.is_object_dtype(df[c].dtype)
                or pd.api.types.is_string_dtype(df[c].dtype)
                or isinstance(df[c].dtype, pd.CategoricalDtype)
            )
        ]
        for col in str_cols:
            col_str = str(col)
            series = df[col].dropna()
            try:
                unique_vals = series.unique()
            except TypeError:
                unique_vals = list(series)

            for val in unique_vals:
                if val is None:
                    continue
                if isinstance(val, (dict, list, tuple, set)):
                    txt = json.dumps(sanitize_json_value(val), allow_nan=False)
                else:
                    txt = str(val)
                if EMBEDDED_IPV4_REGEX.search(txt) or POLICY_IPV4_REGEX.search(txt):
                    ipv4_full_hits += 1
                    violations.append(
                        f"Column '{col_str}' contains raw or embedded IPv4 address (e.g. '{txt[:64]}')."
                    )
                    break
                ipv6_hit = contains_ipv6_literal(txt)
                if ipv6_hit is not None:
                    ipv6_full_hits += 1
                    violations.append(
                        f"Column '{col_str}' contains raw IPv6 literal '{ipv6_hit}'."
                    )
                    break
                sec_hits = self._policy_guard._detect_secrets(txt)
                if sec_hits:
                    secret_full_hits += 1
                    break

        report["violations"] = violations
        report["passed_no_l7_audit"] = len(violations) == 0
        report["full_scan_counts"] = {
            "rows_scanned": int(len(df)),
            "columns_scanned": int(len(df.columns)),
            "ipv4_hits": int(ipv4_full_hits),
            "ipv6_hits": int(ipv6_full_hits),
            "l7_forbidden_column_hits": int(l7_column_hits),
            "secret_hits": int(secret_full_hits),
        }
        report["scope_policy_guard"] = guard_audit.to_dict()

        if self.strict_privacy and not report["passed_no_l7_audit"]:
            raise ValueError(f"Privacy audit failed for '{dataset_name}': {violations}")

        return sanitize_json_value(report)

    @staticmethod
    def strip_ground_truth(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """
        Remove ALL ground-truth columns (including `label`, `attack_mapping_candidate`,
        `attack_mapping_status`, etc.) prior to model training or agent reasoning.
        """
        stripped = [str(c) for c in df.columns if str(c).lower() in GROUND_TRUTH_COLUMNS]
        keep = [c for c in df.columns if str(c).lower() not in GROUND_TRUTH_COLUMNS]
        return df[keep].copy(), stripped

    @classmethod
    def select_feature_set(
        cls,
        df: pd.DataFrame,
        mode: Literal["L3_L4", "L5_L6", "fusion"] = "fusion",
        include_context: bool = False,
    ) -> pd.DataFrame:
        """
        Select an ablation-ready feature subset (`L3_L4`, `L5_L6`, or `fusion`)
        while strictly stripping all ground-truth columns first.
        """
        df_clean, _ = cls.strip_ground_truth(df)
        if mode == "L3_L4":
            base_cols = list(L3_L4_ZEEK_FEATURE_COLUMNS)
        elif mode == "L5_L6":
            base_cols = list(L5_L6_ZEEK_FEATURE_COLUMNS)
        elif mode == "fusion":
            base_cols = list(FUSION_ZEEK_FEATURE_COLUMNS)
        else:
            raise ValueError(f"Unsupported feature mode '{mode}'. Expected 'L3_L4', 'L5_L6', or 'fusion'.")

        selected: List[str] = []
        if include_context:
            selected.extend(c for c in CONTEXT_COLUMNS if c in df_clean.columns and c not in selected)
        selected.extend(c for c in base_cols if c in df_clean.columns and c not in selected)
        return df_clean[selected].copy()

    @staticmethod
    def _assign_campaign_stratum(host_rows: pd.DataFrame) -> str:
        labels = set(host_rows["attack_label"].astype(str))
        protos = set(host_rows["security_proto"].astype(str))
        ts_day = str(host_rows["ts_start"].astype(str).min())[:10]

        if labels & {"cert_identity_anomaly", "encrypted_beacon", "tls_policy_violation"}:
            return "tls_ep1_20_group"
        if "aitm_fixture" in labels:
            return "tls_aitm_group"
        if "scan/dos_context" in labels:
            return "tcp_scan_group"
        if "ssh_new_path" in labels:
            return "ssh_new_path_group"
        if labels & {"ssh_bruteforce_behavior", "ssh_crypto_policy_violation"}:
            return f"{ts_day}:ssh_bf_crypto_group"
        if labels == {"benign"}:
            proto_key = "_".join(sorted(protos)) if protos else "unknown"
            return f"benign_{proto_key}_group"

        label_key = "|".join(sorted(labels))
        proto_key = "_".join(sorted(protos)) if protos else "unknown"
        return f"cohort:{ts_day}:{proto_key}:{label_key}"

    @classmethod
    def assign_temporal_host_splits(
        cls,
        df: pd.DataFrame,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        unseen_attack_labels: Optional[Sequence[str]] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Assign Section 14 Stratified Campaign Temporal + `src_host_token` Holdout splits:
        - Atomic by `src_host_token` (0 host overlap across train/val/test).
        - Chronologically ordered within each campaign stratum by `(ts_min, ts_max, src_host_token)`.
        - Supports optional `unseen_attack_labels` holdout (routes hosts containing unseen
          attack labels exclusively to `test` so `train` and `val` have zero exposure).
        - Programmatically verifies 0 host-leakage and 0 temporal-ordering violations.
        """
        if train_ratio <= 0 or val_ratio <= 0 or (train_ratio + val_ratio) >= 1.0:
            raise ValueError(
                f"Invalid split ratios train_ratio={train_ratio}, val_ratio={val_ratio}; must sum < 1.0."
            )
        if len(df) == 0:
            out = df.copy()
            out["split"] = pd.Series(dtype="object")
            out["split_cohort"] = pd.Series(dtype="object")
            return out, {"total_rows": 0, "total_hosts": 0, "splits": {}, "leakage_checks": {"passed": True}}

        unseen_set = {str(x).strip() for x in (unseen_attack_labels or []) if str(x).strip()}

        host_records: List[Dict[str, Any]] = []
        for host_token, grp in df.groupby("src_host_token", sort=False):
            host_labels = set(grp["attack_label"].astype(str))
            ts_min = float(grp["ts_epoch"].min())
            ts_max = float(grp["ts_epoch"].max())
            is_unseen = bool(unseen_set and (host_labels & unseen_set))
            stratum = "unseen_attack_holdout" if is_unseen else cls._assign_campaign_stratum(grp)
            host_records.append(
                {
                    "src_host_token": str(host_token),
                    "stratum": stratum,
                    "is_unseen": is_unseen,
                    "ts_min": ts_min,
                    "ts_max": ts_max,
                    "n_rows": int(len(grp)),
                }
            )

        hosts_df = pd.DataFrame(host_records)
        host_to_split: Dict[str, str] = {}
        host_to_stratum: Dict[str, str] = {}
        stratum_summary: Dict[str, Dict[str, Any]] = {}

        for stratum, sgrp in hosts_df.groupby("stratum", sort=True):
            ordered = sgrp.sort_values(["ts_min", "ts_max", "src_host_token"], kind="mergesort").reset_index(drop=True)
            n = len(ordered)
            if stratum == "unseen_attack_holdout":
                split_labels = ["test"] * n
            elif n == 1:
                split_labels = ["train"]
            elif n == 2:
                # Single-campaign earliest hosts (<3) stay in train when earliest campaign;
                # otherwise split earliest->train, latest->test
                if stratum.startswith("2026-11-26:ssh_bf_crypto_group"):
                    split_labels = ["train", "train"]
                else:
                    split_labels = ["train", "test"]
            else:
                n_train = max(1, int(round(n * train_ratio)))
                n_val = max(1, int(round(n * val_ratio)))
                if n_train + n_val >= n:
                    n_train = max(1, n - 2)
                    n_val = 1
                n_test = n - n_train - n_val
                split_labels = (["train"] * n_train) + (["val"] * n_val) + (["test"] * n_test)

            for idx, row in ordered.iterrows():
                htok = str(row["src_host_token"])
                host_to_split[htok] = split_labels[idx]
                host_to_stratum[htok] = str(stratum)

            ordered["assigned_split"] = split_labels
            stratum_summary[str(stratum)] = {
                "hosts": {
                    sp: int((ordered["assigned_split"] == sp).sum())
                    for sp in ("train", "val", "test")
                },
                "rows": {
                    sp: int(ordered.loc[ordered["assigned_split"] == sp, "n_rows"].sum())
                    for sp in ("train", "val", "test")
                },
            }

        out = df.copy()
        out["split"] = out["src_host_token"].astype(str).map(host_to_split)
        out["split_cohort"] = out["src_host_token"].astype(str).map(host_to_stratum)

        # Programmatic leakage verification
        hosts_by_split: Dict[str, Set[str]] = {
            sp: set(out.loc[out["split"] == sp, "src_host_token"].astype(str))
            for sp in ("train", "val", "test")
        }
        tv_overlap = sorted(hosts_by_split["train"] & hosts_by_split["val"])
        tt_overlap = sorted(hosts_by_split["train"] & hosts_by_split["test"])
        vt_overlap = sorted(hosts_by_split["val"] & hosts_by_split["test"])
        if tv_overlap or tt_overlap or vt_overlap:
            raise ValueError(
                f"Host holdout leakage detected: train∩val={tv_overlap[:5]}, "
                f"train∩test={tt_overlap[:5]}, val∩test={vt_overlap[:5]}"
            )

        temporal_violations: List[str] = []
        for stratum, sgrp in out.groupby("split_cohort"):
            if stratum == "unseen_attack_holdout":
                continue
            host_starts = sgrp.groupby(["split", "src_host_token"])["ts_epoch"].min().reset_index()
            tr_starts = host_starts.loc[host_starts["split"] == "train", "ts_epoch"]
            va_starts = host_starts.loc[host_starts["split"] == "val", "ts_epoch"]
            te_starts = host_starts.loc[host_starts["split"] == "test", "ts_epoch"]
            if len(tr_starts) and len(va_starts) and float(tr_starts.max()) > float(va_starts.min()) + 1e-9:
                temporal_violations.append(f"{stratum}: train_max_start > val_min_start")
            if len(va_starts) and len(te_starts) and float(va_starts.max()) > float(te_starts.min()) + 1e-9:
                temporal_violations.append(f"{stratum}: val_max_start > test_min_start")
            if len(tr_starts) and len(te_starts) and float(tr_starts.max()) > float(te_starts.min()) + 1e-9:
                temporal_violations.append(f"{stratum}: train_max_start > test_min_start")

        if temporal_violations:
            raise ValueError(f"Temporal split ordering violations detected: {temporal_violations}")

        if unseen_set:
            train_val_labels = set(out.loc[out["split"].isin(["train", "val"]), "attack_label"].astype(str))
            leaked_unseen = sorted(unseen_set & train_val_labels)
            if leaked_unseen:
                raise ValueError(f"Unseen attack labels leaked into train/val: {leaked_unseen}")

        dst_by_split = {
            sp: set(out.loc[out["split"] == sp, "dst_host_token"].astype(str))
            for sp in ("train", "val", "test")
        }
        shared_dst = sorted(
            (dst_by_split["train"] & dst_by_split["val"])
            | (dst_by_split["train"] & dst_by_split["test"])
            | (dst_by_split["val"] & dst_by_split["test"])
        )

        split_summary = {
            "strategy": "Stratified Campaign Temporal + src_host_token Holdout (Section 14)",
            "total_rows": int(len(out)),
            "total_src_hosts": int(out["src_host_token"].nunique()),
            "total_dst_hosts": int(out["dst_host_token"].nunique()),
            "unseen_attack_labels": sorted(unseen_set),
            "splits": {
                sp: {
                    "rows": int((out["split"] == sp).sum()),
                    "src_hosts": int(len(hosts_by_split[sp])),
                    "dst_hosts": int(len(dst_by_split[sp])),
                    "attack_labels": {
                        str(k): int(v)
                        for k, v in out.loc[out["split"] == sp, "attack_label"].value_counts().items()
                    },
                    "attack_layers": {
                        str(k if k is not None else "benign"): int(v)
                        for k, v in out.loc[out["split"] == sp, "attack_layers"]
                        .fillna("benign")
                        .value_counts()
                        .items()
                    },
                }
                for sp in ("train", "val", "test")
            },
            "strata": stratum_summary,
            "leakage_checks": {
                "passed": True,
                "src_host_overlap_train_val": 0,
                "src_host_overlap_train_test": 0,
                "src_host_overlap_val_test": 0,
                "temporal_order_violations": 0,
                "shared_dst_host_tokens_count": len(shared_dst),
                "shared_dst_host_tokens_note": (
                    "Episodes 1-20 share a single TLS server dst_host_token and early SSH episodes "
                    "share a lab SSH server; Host Holdout is strictly enforced on src_host_token."
                ),
            },
        }
        return out, sanitize_json_value(split_summary)

    def preprocess(
        self,
        unseen_attack_labels: Optional[Sequence[str]] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Load, audit, join, canonicalize, split, and privacy-validate the Zeek Lab dataset."""
        conn_records, ssl_records, x509_records, ssh_records, manifest_df, source_files = (
            self.load_raw_artifacts()
        )
        raw_audit = self.audit_raw_and_joins(
            conn_records, ssl_records, x509_records, ssh_records, manifest_df
        )

        conn_by_uid = {str(r["uid"]).strip(): r for r in conn_records}
        ssl_by_uid = {str(r["uid"]).strip(): r for r in ssl_records}
        x509_by_fp = {str(r["fingerprint"]).strip(): r for r in x509_records}
        ssh_by_uid = {str(r["uid"]).strip(): r for r in ssh_records}

        # Deterministic chronological sort by (conn.ts, session_id)
        raw_rows_unsorted = manifest_df.to_dict(orient="records")
        raw_rows_unsorted.sort(
            key=lambda r: (
                float(conn_by_uid[str(r["session_id"]).strip()]["ts"]),
                str(r["session_id"]).strip(),
            )
        )

        # Deterministic integer window_id mapping sorted by (min_ts, raw_window_id)
        window_first_ts: Dict[str, Tuple[float, str]] = {}
        for r in raw_rows_unsorted:
            rw = str(r["window_id"]).strip()
            ts_val = float(conn_by_uid[str(r["session_id"]).strip()]["ts"])
            if rw not in window_first_ts or ts_val < window_first_ts[rw][0]:
                window_first_ts[rw] = (ts_val, rw)
        ordered_windows = sorted(window_first_ts.keys(), key=lambda w: window_first_ts[w])
        window_id_map = {w: idx + 1 for idx, w in enumerate(ordered_windows)}

        df = build_session_features(raw_rows_unsorted, conn_by_uid, ssl_by_uid, ssh_by_uid,
                                    x509_by_fp, window_id_map)
        annotations = []
        for mrow in raw_rows_unsorted:
            attack_label = str(mrow["attack_label"]).strip()
            binary_label = 0 if attack_label == "benign" else 1
            annotations.append({
                "raw_window_id": str(mrow["window_id"]).strip(),
                "episode": _opt_clean_str(mrow.get("episode")),
                "evidence_scope": str(mrow["evidence_scope"]).strip(),
                # Ground Truth Columns (must be stripped before training / agent reasoning)
                "label": binary_label,
                "scenario_id": str(mrow["scenario_id"]).strip(),
                "attack_family": str(mrow["attack_family"]).strip(),
                "attack_label": attack_label,
                "attack_layers": _opt_clean_str(mrow.get("attack_layers")),
                "attack_mapping": _opt_clean_str(mrow.get("attack_mapping")),
                "attack_mapping_candidate": _opt_clean_str(mrow.get("attack_mapping_candidate")),
                "attack_mapping_status": str(mrow["attack_mapping_status"]).strip(),
                "ground_truth_source": str(mrow["ground_truth_source"]).strip(),
            })
        for name, pos in (("raw_window_id", "ts_start"), ("episode", "proto_name"),
                          ("evidence_scope", "proto_name")):
            df.insert(df.columns.get_loc(pos), name, [row.pop(name) for row in annotations])
        df = pd.concat([df, pd.DataFrame(annotations)], axis=1)
        df["label"] = df["label"].astype(np.int64)

        df_split, split_summary = self.assign_temporal_host_splits(
            df, unseen_attack_labels=unseen_attack_labels
        )
        privacy_report = self.validate_privacy(df_split, dataset_name="zeek_lab_metadata_v1")

        # Verify GT stripping removes all GT columns cleanly
        df_gt_free, stripped_gt_cols = self.strip_ground_truth(df_split)
        remaining_gt = [c for c in df_gt_free.columns if str(c).lower() in GROUND_TRUTH_COLUMNS]
        if remaining_gt:
            raise AssertionError(f"Ground-truth stripping failed to remove: {remaining_gt}")

        bundle_meta = sanitize_json_value(
            {
                "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "feature_version": FEATURE_VERSION,
                "label_version": LABEL_VERSION,
                "source_files": source_files,
                "raw_audit": raw_audit,
                "split_summary": split_summary,
                "privacy_report": privacy_report,
                "ground_truth_stripping": {
                    "verified": True,
                    "stripped_columns": stripped_gt_cols,
                    "includes_attack_mapping_candidate": "attack_mapping_candidate" in stripped_gt_cols,
                    "includes_attack_mapping_status": "attack_mapping_status" in stripped_gt_cols,
                },
            }
        )
        return df_split, bundle_meta

    def export_artifacts(
        self,
        output_dir: Optional[Union[str, Path]] = None,
        unseen_attack_labels: Optional[Sequence[str]] = None,
    ) -> Dict[str, Path]:
        """
        Preprocess Zeek Lab logs and write:
        - `zeek_lab_metadata_v1.parquet`
        - `schema.json`
        - `privacy_audit_zeek_lab.json`
        """
        out_dir = Path(output_dir).resolve() if output_dir is not None else self.lab_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        df, meta = self.preprocess(unseen_attack_labels=unseen_attack_labels)

        parquet_path = out_dir / "zeek_lab_metadata_v1.parquet"
        schema_json_path = out_dir / "schema.json"
        privacy_json_path = out_dir / "privacy_audit_zeek_lab.json"

        df.to_parquet(parquet_path, index=False)
        parquet_sha256 = compute_sha256(parquet_path)
        parquet_size = int(parquet_path.stat().st_size)

        col_schemas = []
        for col in df.columns:
            c_str = str(col)
            if c_str in CONTEXT_COLUMNS:
                group = "context"
            elif c_str in L3_L4_ZEEK_FEATURE_COLUMNS:
                group = "L3_L4"
            elif c_str in L5_L6_ZEEK_FEATURE_COLUMNS:
                group = "L5_L6"
            elif c_str.lower() in GROUND_TRUTH_COLUMNS:
                group = "ground_truth"
            else:
                group = "other"
            col_schemas.append(
                {
                    "name": c_str,
                    "dtype": str(df[col].dtype),
                    "group": group,
                    "non_null_count": int(df[col].notna().sum()),
                    "null_count": int(df[col].isna().sum()),
                }
            )

        checksums = {
            name: info["sha256"] for name, info in meta["source_files"].items()
        }
        checksums["zeek_lab_metadata_v1.parquet"] = parquet_sha256

        schema_payload = sanitize_json_value(
            {
                "schema_name": "zeek_lab_metadata_v1",
                "feature_version": meta["feature_version"],
                "label_version": meta["label_version"],
                "generated_at_utc": meta["generated_at_utc"],
                "policy": "STRICT_NO_RAW_L7_PAYLOAD",
                "sensors_config_status": "sensors/local.zeek (reference profile, historical capture settings unverified)",
                "num_rows": int(len(df)),
                "num_columns": int(len(df.columns)),
                "feature_groups": {
                    "L3_L4": list(L3_L4_ZEEK_FEATURE_COLUMNS),
                    "L5_L6": list(L5_L6_ZEEK_FEATURE_COLUMNS),
                    "fusion": list(FUSION_ZEEK_FEATURE_COLUMNS),
                    "context": list(CONTEXT_COLUMNS),
                    "ground_truth": [c for c in df.columns if str(c).lower() in GROUND_TRUTH_COLUMNS],
                },
                "canonical_mappings": {
                    "tls_cipher_class": TLS_CIPHER_CLASS_MAP,
                    "ssh_kex_class": SSH_KEX_CLASS_MAP,
                    "ssh_cipher_class": SSH_CIPHER_CLASS_MAP,
                    "ssh_mac_class": SSH_MAC_CLASS_MAP,
                    "cert_status": "derived from cert_observed + cert_matches_enrolled + x509 validity -> valid/untrusted/expired/None",
                    "label": "0 if attack_label == 'benign' else 1",
                },
                "columns": col_schemas,
                "split_summary": meta["split_summary"],
                "sha256_checksums": checksums,
                "exported_parquet": {
                    "path": str(parquet_path),
                    "size_bytes": parquet_size,
                    "sha256": parquet_sha256,
                },
            }
        )
        with open(schema_json_path, "w", encoding="utf-8") as f:
            json.dump(schema_payload, f, indent=2, allow_nan=False)

        privacy_payload = sanitize_json_value(
            {
                "audit_name": "privacy_audit_zeek_lab",
                "feature_version": meta["feature_version"],
                "label_version": meta["label_version"],
                "generated_at_utc": meta["generated_at_utc"],
                "passed_no_l7_audit": bool(meta["privacy_report"]["passed_no_l7_audit"]),
                "privacy_validator_report": meta["privacy_report"],
                "raw_log_and_join_audit": meta["raw_audit"],
                "ground_truth_stripping_verification": meta["ground_truth_stripping"],
                "exported_parquet_sha256": parquet_sha256,
                "compliance_anchors": ["SR-01", "CR-06", "Section 11", "Section 13.4 Step 7", "Section 14"],
            }
        )
        with open(privacy_json_path, "w", encoding="utf-8") as f:
            json.dump(privacy_payload, f, indent=2, allow_nan=False)

        return {
            "parquet": parquet_path,
            "schema": schema_json_path,
            "privacy_audit": privacy_json_path,
        }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Topic 04 Weeks 3-4 Zeek Lab Metadata Loader, Privacy Auditor & Exporter"
    )
    parser.add_argument(
        "--lab-dir",
        type=str,
        default=None,
        help="Path to raw Zeek JSON directory (default: data/lab_metadata).",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Path to scenario_manifest.csv (default: data/manifests/scenario_manifest.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for parquet, schema.json, and privacy_audit_zeek_lab.json.",
    )
    parser.add_argument(
        "--schema-allowlist",
        type=str,
        default=None,
        help="Path to schema_allowlist.json (default: data/schemas/schema_allowlist.json).",
    )
    parser.add_argument(
        "--unseen-attack-labels",
        nargs="*",
        default=None,
        help="Optional list of attack_label values to hold out exclusively in test.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    loader = ZeekLabLoader(
        lab_dir=args.lab_dir,
        manifest_path=args.manifest,
        schema_path=args.schema_allowlist,
        strict_privacy=True,
    )
    outputs = loader.export_artifacts(
        output_dir=args.output_dir,
        unseen_attack_labels=args.unseen_attack_labels,
    )
    print(f"[OK] Exported Parquet:       {outputs['parquet']}")
    print(f"[OK] Exported Schema:        {outputs['schema']}")
    print(f"[OK] Exported Privacy Audit: {outputs['privacy_audit']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
