"""
Privacy & L7-Exclusion Validator for Topic 04 (NT219 / NT2205)
Adheres to:
- Section 1 (Boundary): No HTTP path/body/headers, SSH command/session content, decrypted payload.
- Section 7 (SR-01): Detection must operate without raw/decrypted application payload.
- Section 9 (CR-06): No decryption keys, session secrets or application plaintext enter the model/LLM context.
- Section 13.4 (Step 7): Run the L7-exclusion validator before any model training.
- Section 14: Recommended Dataset Schema & Split Rules.
"""

import json
import os
import re
from typing import Dict, List, Any
import pandas as pd


FORBIDDEN_COLUMN_PATTERNS = [
    r"^(?:http_|ssh_(?:user|password|content)|credentials?|file_content|session_secret|sni$|san$)",
    r"^http_body",
    r"^http_uri",
    r"^http_request",
    r"^http_headers",
    r"^http_cookie",
    r"^http_authorization",
    r"^http_user_agent",
    r"^ssh_command",
    r"^ssh_terminal",
    r"^ssh_keystroke",
    r"^ssh_auth_password",
    r"^decrypted_",
    r"^tls_session_key",
    r"^private_key",
    r"^raw_pcap",
    r"^payload",
    r"^l7_proto$",
    r"^dns_query_",
    r"^dns_ttl_",
    r"^ftp_command_",
    r"^ipv4_src_addr$",
    r"^ipv4_dst_addr$",
    r"^raw_sni$",
    r"^raw_san$"
]

IPV4_REGEX = re.compile(r"^(?:[0-9]{1,3}\.){3}[0-9]{1,3}$")


UNSAFE_VALUE = re.compile(
    r"(?:^|\s)(?:GET|HEAD|POST|PUT|PATCH|DELETE|OPTIONS|CONNECT)\s+\S+\s+HTTP/"
    r"|HTTP/\d(?:\.\d)?\s+\d{3}|(?:^|[\r\n])(?:host|authorization|cookie|set-cookie|user-agent):"
    r"|-----BEGIN [^-\n]*PRIVATE KEY|(?:CLIENT_RANDOM|[A-Z_]+TRAFFIC_SECRET_\d)\s+"
    r"|(?:password|passwd|api[_-]?key|session_secret)\s*[:=]|Bearer\s+\S+"
    r"|github_pat_[A-Za-z0-9_]+|ghp_[A-Za-z0-9]+|https?://",
    re.I,
)
CONN_STATES = frozenset("S0 S1 SF REJ S2 S3 RSTO RSTR RSTOS0 RSTRH SH SHR OTH".split())


def prohibited_value(value, column):
    if isinstance(value, (bytes, bytearray, memoryview, dict)):
        return True
    if isinstance(value, (tuple, list, set)) or getattr(value, "ndim", 0):
        return any(prohibited_value(x, column) for x in value)
    text = str(value).strip()
    if column in ("src_host_token", "dst_host_token"):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", text):
            return True
        # A valid pseudonym has no address delimiters and no bare numeric literal.
        if text.isdecimal():
            return True
    if column == "conn_state" and text not in CONN_STATES:
        return True
    return bool(UNSAFE_VALUE.search(text))


def load_schema_allowlist(schema_path: str) -> Dict[str, Any]:
    with open(schema_path, "r", encoding="utf-8") as f:
        return json.load(f)


def validate_dataframe_privacy(df: pd.DataFrame, schema_path: str = None, dataset_name: str = "dataset") -> Dict[str, Any]:
    """
    Validates that a DataFrame contains zero forbidden L7 columns, zero raw IPv4 strings in host tokens,
    and complies with Topic 04 strict No-L7 boundary.
    """
    columns = list(df.columns)
    violations: List[str] = []

    # 1. Check against forbidden patterns and explicit denylist
    denylist = set()
    if schema_path and os.path.exists(schema_path):
        schema = load_schema_allowlist(schema_path)
        denylist = set(c.lower() for c in schema.get("denylist_strict_no_L7", []))

    for col in columns:
        col_lower = col.lower()
        if col_lower in denylist:
            violations.append(f"Column '{col}' is explicitly listed in denylist_strict_no_L7.")
        for pat in FORBIDDEN_COLUMN_PATTERNS:
            if re.search(pat, col_lower):
                violations.append(f"Column '{col}' matches forbidden L7/raw-identity pattern '{pat}'.")

    # Check every distinct value, including categorical columns and nested arrays.
    if not df.columns.is_unique:
        violations.append("Duplicate column names.")
    for col, series in df.items():
        if pd.api.types.is_numeric_dtype(series) and col not in ("src_host_token", "dst_host_token", "conn_state"):
            continue
        try:
            values = series.dropna().unique()
        except TypeError:
            values = series.dropna()
        if any(prohibited_value(value, col) for value in values):
            violations.append(f"Column '{col}' contains prohibited data or invalid metadata.")

    passed = len(violations) == 0
    return {
        "dataset_name": dataset_name,
        "passed_no_l7_audit": passed,
        "num_rows_checked": int(len(df)),
        "num_columns_checked": len(columns),
        "columns": columns,
        "violations": violations,
        "compliance_anchors": ["SR-01", "CR-06", "Section 13.4 Step 7", "Section 14"]
    }
