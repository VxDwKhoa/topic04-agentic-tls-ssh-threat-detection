"""Rebuild the recorded lab and generate a seeded offline metadata replay fixture."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data.schemas.privacy_validator import validate_dataframe_privacy
from src.evaluation.release_audit import audit, LAB, ROOT
from src.features.zeek_lab_loader import ZeekLabLoader
from src.features.lab_context import verify_manifest


def generate(output: Path, seed: int):
    audit()
    verify_manifest(ROOT / "data/manifests/scenario_manifest.csv")
    if output.resolve().is_relative_to((ROOT / "data").resolve()):
        raise ValueError("Keep replay fixtures separate from input datasets")
    paths = ZeekLabLoader(repo_root=ROOT, strict_privacy=True).export_artifacts(output_dir=output)
    rebuilt = pd.read_parquet(paths["parquet"])
    pd.testing.assert_frame_equal(rebuilt, pd.read_parquet(ROOT / LAB), check_dtype=False)
    train = rebuilt[rebuilt.split == "train"]
    rng = np.random.default_rng(seed)
    # Sample complete source histories. Keep timing and session relationships intact.
    selected = {rng.choice(group.src_host_token.unique()) for _, group in train.groupby("attack_label")}
    replay = train[train.src_host_token.isin(selected)].sort_values("ts_epoch").copy()

    def token(value):
        return hashlib.sha256(f"fixture-{seed}-{value}".encode()).hexdigest()[:32]

    for col in ("src_host_token", "dst_host_token"):
        replay[col] = "h_" + replay[col].map(token)
    replay["session_id"] = "sim_" + replay.session_id.map(token)
    replay["event_id"] = "event_" + replay.session_id
    manifest = replay[["session_id", "window_id", "ts_start", "scenario_id", "attack_label"]].copy()
    metadata, _ = ZeekLabLoader.strip_ground_truth(replay)
    metadata = metadata.drop(columns=["episode", "split", "split_cohort", "evidence_scope", "raw_window_id"],
                             errors="ignore")
    for frame in (metadata, manifest):
        result = validate_dataframe_privacy(frame, ROOT / "data/schemas/schema_allowlist.json")
        if result["violations"]:
            raise ValueError(result["violations"])
    metadata.to_parquet(output / "fixture.parquet", index=False)
    manifest.to_csv(output / "fixture_manifest.csv", index=False)
    print(json.dumps({"reproduced": len(rebuilt), "seed": seed, "replayed": len(metadata),
                      "scenarios": sorted(manifest.attack_label.unique())}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("build/regenerated"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(args.output, args.seed)
