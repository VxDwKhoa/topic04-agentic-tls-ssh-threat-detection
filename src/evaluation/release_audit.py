"""Audit the exact files used in a release before any model fitting."""
import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from data.schemas.privacy_validator import validate_dataframe_privacy
from src.agent.policy_guard import ScopePolicyGuard

ROOT = Path(__file__).resolve().parents[2]
LAB = "data/lab_metadata/zeek_lab_metadata_v1.parquet"
NF = "data/public_loaders/sample_data/nfuq_sample_1500.parquet"


def batches(path):
    if path.suffix == ".parquet":
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32768):
            yield batch.to_pandas()
    elif path.suffix == ".csv":
        yield from pd.read_csv(path, chunksize=32768)
    else:
        yield pd.DataFrame(json.loads(path.read_text(encoding="utf8")))


def audit(root=ROOT, external=None):
    fields = json.loads((root / "data/schemas/release_fields.json").read_text())
    files = {name: (root / name, cols) for name, cols in fields.items()}
    if external is not None:
        paths = sorted(external.rglob("*.parquet"))
        if not paths:
            raise ValueError("No external Parquet files found")
        for path in paths:
            files["external/" + path.relative_to(external).as_posix()] = (path, fields[NF])
        for split in ("train", "val", "test"):
            for suffix in ("flows_tabular.parquet", "by_label/*/flows.parquet", "sequences_temporal/*/sequences.parquet"):
                if not any((external / split).glob(suffix)):
                    raise ValueError(f"Schema mismatch or missing split {split}/{suffix}")
    guard = ScopePolicyGuard()
    results = {}
    for name, (path, allowed) in files.items():
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1048576), b""):
                digest.update(chunk)
        count = 0
        for frame in batches(path):
            expected = set(allowed)
            if name.endswith("/unseen_attack_holdout.parquet"):
                expected.discard("time_bucket")
            if set(frame) != expected:
                raise ValueError(f"Schema mismatch in {name}")
            result = validate_dataframe_privacy(frame, root / "data/schemas/schema_allowlist.json", name)
            if result["violations"]:
                raise ValueError(result["violations"])
            guard.validate_dataframe(frame, strict=True)
            count += len(frame)
        if count == 0:
            raise ValueError(f"Empty dataset {name}")
        results[name] = dict(rows=count, sha256=digest.hexdigest(), violations=0)
    if external is not None:
        for split in ("train", "val", "test"):
            prefix = f"external/{split}/"
            total = results[prefix + "flows_tabular.parquet"]["rows"]
            for folder in ("by_label", "sequences_temporal"):
                if sum(v["rows"] for k, v in results.items() if k.startswith(prefix + folder + "/")) != total:
                    raise ValueError(f"Incomplete partition {split}/{folder}")
    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--external", type=Path)
    print(json.dumps(audit(external=parser.parse_args().external), indent=2))
