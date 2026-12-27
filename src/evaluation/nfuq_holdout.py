"""Fixed-FPR anomaly evaluation on the freshly exported public subset."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score

from src.evaluation.release_audit import audit, ROOT
from src.features.data_loader import L3_L4_FEATURE_COLUMNS

FAMILIES = {"ransomware", "shellcode", "worms"}


def run(directory: Path):
    checks = audit(external=directory)
    splits = {}
    for split in ("train", "val", "test"):
        df = pd.read_parquet(directory / split / "flows_tabular.parquet")
        if not np.isfinite(df[list(L3_L4_FEATURE_COLUMNS)].to_numpy()).all():
            raise ValueError("Non-finite features")
        if split != "test" and set(df.attack_family.str.casefold()) & FAMILIES:
            raise ValueError("Held-out family in fitting or calibration data")
        splits[split] = df
    ids = pd.concat([d.session_id for d in splits.values()])
    if not ids.is_unique:
        raise ValueError("Repeated session in NF-UQ splits")
    train, val, test = splits.values()
    columns = list(L3_L4_FEATURE_COLUMNS)
    def features(frame):
        return np.log1p(frame[columns].to_numpy(dtype=np.float64).clip(min=0))
    model = IsolationForest(n_estimators=100, random_state=42)
    model.fit(features(train.loc[train.label == 0]))
    def scores(frame):
        return -model.score_samples(features(frame))
    threshold = float(np.quantile(scores(val.loc[val.label == 0]), .95, method="higher"))
    neg = scores(test.loc[test.label == 0])
    results = {}
    for family in sorted(FAMILIES):
        part = test.loc[test.attack_family.str.casefold() == family]
        pos = scores(part)
        ap = average_precision_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos])
        results[family] = dict(count=len(pos), recall=float((pos >= threshold).mean()), ap=float(ap))
    out = dict(n=len(ids), splits={s: len(d) for s, d in splits.items()}, seed=42,
               training_benign=int((train.label == 0).sum()), threshold=threshold,
               benign_test=len(neg), fpr=float((neg >= threshold).mean()), unseen=results)
    target = ROOT / "build/final"
    target.mkdir(parents=True, exist_ok=True)
    (target / "nfuq.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")
    (target / "privacy.json").write_text(json.dumps(checks, indent=2)+"\n")
    print(out)


if __name__ == "__main__":
    run(ROOT / "build/nfuq")
