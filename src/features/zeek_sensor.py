"""Read one Zeek batch. Only selected metadata leaves the sensor boundary."""
from datetime import datetime, timezone
import hmac
from ipaddress import ip_address
import json
import math
from pathlib import Path
import re
import secrets

from data.schemas.privacy_validator import validate_dataframe_privacy
from src.features.lab_context import compute_context
from src.features.zeek_lab_loader import build_session_features

FIELDS = {
    "conn": "uid ts id.orig_h id.resp_h id.resp_p proto duration orig_bytes resp_bytes orig_pkts resp_pkts conn_state history",
    "ssl": "uid version cipher curve established resumed cert_chain_fps",
    "ssh": "uid version kex_alg cipher_alg mac_alg host_key_alg",
    "x509": "fingerprint certificate.key_type certificate.key_length certificate.not_valid_before certificate.not_valid_after",
}
WINDOW_SECONDS = 300


def read_log(directory, kind):
    paths = [directory / f"{kind}.{ext}" for ext in ("log", "jsonl", "json")]
    found = [p for p in paths if p.is_file()]
    if not found and kind != "conn":
        return
    if len(found) != 1:
        raise ValueError(f"Expected one {kind}.log, .jsonl or .json file")
    names = None
    with found[0].open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                if line.startswith("#fields\t"):
                    names = line.rstrip("\r\n").split("\t")[1:]
                    if len(set(names)) != len(names):
                        raise ValueError
                    continue
                if line.startswith("#"):
                    continue
                if names is None:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError
                else:
                    row = dict(zip(names, line.rstrip("\r\n").split("\t"), strict=True))
                yield {k: row[k] for k in FIELDS[kind].split() if row.get(k) not in (None, "-", "(empty)", "")}
            except (TypeError, ValueError):
                raise ValueError(f"Invalid {kind} record at line {line_no}. Use JSON Lines or Zeek TSV.") from None


def number(value, integer=False):
    n = float(value)
    if isinstance(value, bool) or not math.isfinite(n) or n < 0 or (integer and not n.is_integer()):
        raise ValueError
    return int(n) if integer else n


def load_sensor(directory: Path):
    key = secrets.token_bytes(32)

    def token(value):
        return hmac.digest(key, value.encode(), "sha256").hex()[:32]

    def index(kind):
        rows = {}
        for i, row in enumerate(read_log(directory, kind), 1):
            try:
                uid = row.pop("fingerprint" if kind == "x509" else "uid")
                if not isinstance(uid, str) or not uid:
                    raise ValueError
                sid = token(kind[:1] + uid) if kind == "x509" else "s_" + token("uid:" + uid)
                if kind == "conn":
                    if row["proto"] != "tcp":
                        continue
                    row["ts"] = number(row["ts"])
                    row["ts_start"] = datetime.fromtimestamp(row["ts"], timezone.utc).isoformat()
                    row["dst_port"] = number(row.pop("id.resp_p"), True)
                    if row["dst_port"] > 65535 or not row.get("conn_state"):
                        raise ValueError
                    for direction, field in (("src", "id.orig_h"), ("dst", "id.resp_h")):
                        row[direction + "_host_token"] = "h_" + token(str(ip_address(row.pop(field))))
                    row["duration"] = number(row.get("duration", 0))
                    for name in ("orig_pkts", "resp_pkts", "orig_bytes", "resp_bytes"):
                        row[name] = number(row.get(name, 0), True)
                if kind == "ssl":
                    chain = row.get("cert_chain_fps", [])
                    if isinstance(chain, str):
                        chain = chain.split(",")
                    if not isinstance(chain, list) or not all(isinstance(fp, str) and fp for fp in chain):
                        raise ValueError
                    row["cert_chain_fps"] = [token("x" + fp) for fp in chain]
                    for name in ("established", "resumed"):
                        if name in row:
                            row[name] = {"true": True, "false": False, "t": True, "f": False}[str(row[name]).lower()]
                if kind == "x509":
                    for name in ("certificate.not_valid_before", "certificate.not_valid_after", "certificate.key_length"):
                        if name in row:
                            row[name] = number(row[name])
                if kind != "conn":
                    for name, value in row.items():
                        if name != "cert_chain_fps" and not re.fullmatch(r"[a-zA-Z0-9_@.+:-]{1,128}", str(value)):
                            raise ValueError
                if sid in rows and (kind != "x509" or rows[sid] != row):
                    raise ValueError
                rows[sid] = row
            except (KeyError, ValueError, TypeError, OverflowError, OSError):
                raise ValueError(f"Invalid or duplicate {kind} record #{i}. Check sensor fields.") from None
        return rows

    conn, ssl, ssh, certs = map(index, FIELDS)
    if not conn:
        raise ValueError("No TCP sessions found in conn.log")
    records = []
    for sid, row in sorted(conn.items(), key=lambda pair: pair[1]["ts"]):
        if sid in ssl and sid in ssh:
            raise ValueError("Ambiguous SSH and TLS metadata for one UID")
        tls = ssl.get(sid, {})
        protocol = "tls" if sid in ssl else "ssh" if sid in ssh else "tcp"
        window = int(row["ts"] // WINDOW_SECONDS)
        records.append(dict(row, session_id=sid, window_id=window, security_proto=protocol,
                            src_role="client", dst_role="server",
                            cert_observed=int(bool(tls.get("cert_chain_fps"))) if tls else None,
                            ssh_metadata_available=1 if sid in ssh else None))
    compute_context(records)
    windows = {str(r["window_id"]): r["window_id"] for r in records}
    frame = build_session_features(records, conn, ssl, ssh, certs, windows)
    # A Zeek history of S (possibly repeated) records only originator SYNs.
    # Do not substitute a zero flag mask when the sensor did not log history.
    frame["syn_only_observed"] = [
        bool(re.fullmatch("S+", str(r["history"]))) and r["resp_pkts"] == 0
        if r.get("history") else None for r in records
    ]
    schema = Path(__file__).resolve().parents[2] / "data/schemas/schema_allowlist.json"
    if validate_dataframe_privacy(frame, schema)["violations"]:
        raise ValueError("Sensor metadata failed privacy validation")
    return frame
