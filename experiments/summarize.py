"""Build small, machine-readable results from a complete local run, without loading pickles."""
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build/experiments"
NF = BUILD / "nfuq/full"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(name, data):
    path = BUILD / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path.relative_to(ROOT))


def split_info(frame):
    return {"rows": len(frame), "positive": int(frame.label.sum()),
            "sources": int(frame.src_host_token.nunique())}


def fingerprint(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def splits():
    lab_file = ROOT / "data/lab_metadata/zeek_lab_metadata_v1.parquet"
    lab = pd.read_parquet(lab_file, columns=["src_host_token", "label", "split"])
    zeek = {name: split_info(frame) for name, frame in lab.groupby("split")}
    zeek["sha256"] = fingerprint(lab_file)
    nfuq = {}
    for name in ("train", "val", "test"):
        path = ROOT / "build/nfuq" / name / "flows_tabular.parquet"
        frame = pd.read_parquet(path, columns=["src_host_token", "label", "attack_family"])
        nfuq[name] = {**split_info(frame), "sha256": fingerprint(path)}
        family = frame.attack_family.str.strip().str.casefold()
        unseen = family[family.isin(["shellcode", "ransomware", "worms"])]
        if name != "test" and len(unseen):
            raise ValueError(f"Held-out families present in {name}")
        if name == "test":
            nfuq["held_out_within_test"] = unseen.value_counts().to_dict()
    return {"zeek": zeek, "nfuq": nfuq}


def stable(metrics):
    return {key: value for key, value in metrics.items()
            if "latency" not in key and "overhead" not in key and key != "events_per_sec"}


def summarize():
    counts = splits()
    rf = read(NF / "week5_rf_binary_metadata.json")
    mc = read(NF / "week5_rf_multiclass_metadata.json")
    iso = read(NF / "week6_isolation_forest_metadata.json")
    lstm = read(NF / "week7_lstm_temporal_metadata.json")
    fusion = read(NF / "week8/week8_calibrated_fusion_metadata.json")
    lab = read(BUILD / "week8b/week8_ablation_l34_vs_l56_fusion.json")
    demo = read(ROOT / "build/final/summary.json")
    if len({run["seed"] for run in (rf, mc, iso, lstm, fusion, lab, demo)}) != 1:
        raise ValueError("Inconsistent experiment seeds")
    test_n = counts["nfuq"]["test"]["rows"]
    for metrics in (rf["metrics"], iso["test_metrics"], fusion["test_metrics"]):
        if sum(map(sum, metrics["confusion_matrix"])) != test_n:
            raise ValueError("NF-UQ test split size mismatch")
    if iso["unseen_holdout_metrics"]["n_unseen_attacks"] != sum(counts["nfuq"]["held_out_within_test"].values()):
        raise ValueError("NF-UQ holdout size mismatch")
    for name in ("train", "val", "test"):
        if lab["dataset"][name + "_rows"] != counts["zeek"][name]["rows"]:
            raise ValueError("Zeek split size mismatch")
    if demo["audit"]["data/lab_metadata/zeek_lab_metadata_v1.parquet"]["sha256"] != counts["zeek"]["sha256"]:
        raise ValueError("Zeek input changed since release training")

    ablations = {}
    for group, result in lab["ablation_results"].items():
        ablations[group] = {
            model: {key: entry["test"][key] for key in ("threshold", "F1", "PR-AUC", "FPR", "Recall", "FPR_on_tls_cert_renewal")}
            for model, entry in result["models"].items()
        }
        ablations[group]["calibrated_fusion"]["weights"] = result["models"]["calibrated_fusion"]["weights"]
    save("splits/datasets.json", counts)
    save("ablations/zeek.json", {"week8b": ablations, "release": demo["metrics"]})
    save("logs/experiment_summary.json", {
        "seed": rf["seed"], "environment": rf["versions"],
        "nfuq": {
            "rules": stable(rf["rules_comparison"]),
            "random_forest_binary": stable(rf["metrics"]),
            "random_forest_multiclass": {key: mc["metrics"][key] for key in
                                         ("macro_f1", "micro_f1", "n_known_samples", "n_unseen_excluded_from_mc")},
            "isolation_forest": stable(iso["test_metrics"]),
            "isolation_forest_holdout_with_benign": stable(iso["unseen_holdout_metrics"]),
            "lstm_sequences": stable(lstm["metrics"]),
            "lstm_positive_only_holdout": stable(lstm["unseen_metrics"]) if lstm["unseen_metrics"] else None,
            "fusion": stable(fusion["test_metrics"]),
            "fusion_holdout_with_benign": stable(fusion["unseen_holdout_metrics"]),
        },
        "zeek_week8b": ablations["full_l3_l4_l5_l6"]["calibrated_fusion"],
        "zeek_demo": {k: demo["metrics"][k] for k in ("release", "strict_time")},
    })


if __name__ == "__main__":
    summarize()
