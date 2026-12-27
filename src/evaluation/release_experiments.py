"""Additional measurements on the fixed Zeek split. No external model downloads."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.evaluation.final_demo import FLOW, SESSION, fit, matrix, metrics
from src.evaluation.release_audit import ROOT, LAB, audit
from src.response.evaluator import run_week10_evaluation


def measure_alerts(scored):
    keys = ["src_host_token", "window_id"]
    alerts = scored[scored.s_total >= scored.threshold]
    grouped = alerts.groupby(keys)
    detected = grouped.ts_epoch.min()
    first_positive = scored[scored.label == 1].groupby(keys).ts_epoch.min()
    delays = (detected - first_positive).dropna()
    return {
        "flows": len(scored), "alerted_flows": len(alerts), "alert_groups": len(grouped),
        "alerts_per_1000": 1000 * len(alerts) / len(scored),
        "groups_per_1000": 1000 * len(grouped) / len(scored),
        "precision_flow": float(alerts.label.mean()),
        "precision_group": float(grouped.label.max().mean()),
        "detected_positive_windows": len(delays), "positive_windows": len(first_positive),
        "median_delay_seconds": float(delays[delays >= 0].median()),
        "alerts_before_first_positive": int((delays < 0).sum()),
        "daily": {str(day): {"flows": len(rows), "alerts": int((rows.s_total >= rows.threshold).sum())}
                  for day, rows in scored.groupby(scored.ts_start.str[:10])},
    }


def run(output=Path("build/final")):
    audit()
    output.mkdir(exist_ok=True, parents=True)
    df = pd.read_parquet(ROOT / LAB)
    train, val, test = [df[df.split == s] for s in ("train", "val", "test")]
    scored, baseline, model = fit(train, val, test, FLOW+SESSION, .2)
    threshold = model["threshold"]
    report = {"host_holdout": baseline, "grouping": measure_alerts(scored)}
    graph = ["new_edge_score", "is_new_src_host", "is_new_src_in_context"]
    for name, cols in (("graph_only", graph), ("without_graph", [c for c in FLOW+SESSION if c not in graph])):
        predictions, result, _ = fit(train, val, test, cols)
        ssh = predictions[predictions.attack_label == "ssh_new_path"]
        result["ssh_path_recall"] = float((ssh.s_total >= ssh.threshold).mean())
        report[name] = result
    importance = sorted(zip(model["encoded"], model["model"].feature_importances_), key=lambda x: -x[1])
    report["top_rf_impurity_importance"] = dict(importance[:10])

    # Simulate missing handshake observations at inference, keeping the train encoder fixed.
    masked = test.copy()
    for col in ["tls_version", "tls_cipher", "tls_cipher_class", "tls_curve", "tls_group_class"]:
        masked[col] = None
    start = perf_counter()
    encoded = matrix(masked, model["columns"]).reindex(columns=model["encoded"], fill_value=0)
    mid = perf_counter()
    probability = model["model"].predict_proba(encoded)[:, 1]
    rule, _ = model["rules"].score_with_reasons(masked)
    end = perf_counter()
    report["timing_ms_per_flow_in_batch"] = dict(encoding=1000*(mid-start)/len(test),
                                                  rf_and_rules=1000*(end-mid)/len(test))
    report["tls_mask"] = metrics(test.label, .8*probability + .2*rule, threshold)
    # KEX holdout is a negotiated algorithm proxy, not a software or JA4 identity.
    kex = "diffie-hellman-group14-sha256"
    keep = df.ssh_kex_alg.fillna("") != kex
    subset = test[~keep.loc[test.index]]
    _, proxy, _ = fit(train[keep.loc[train.index]], val[keep.loc[val.index]], subset, FLOW+SESSION, .2)
    report["unseen_kex"] = {"held_out": kex, "context": proxy,
                            "flag_all_unfamiliar": metrics(subset.label, np.ones(len(subset)), .5)}
    # Leave one attack label out of *both* supervised training and threshold selection.
    report["leave_one_out"] = {}
    for label in sorted(test.loc[test.label == 1, "attack_label"].unique()):
        part = test[(test.label == 0) | (test.attack_label == label)]
        _, result, _ = fit(train[train.attack_label != label], val[val.attack_label != label],
                           part, FLOW+SESSION, .2)
        result["recall"] = result["tp"]/(result["tp"]+result["fn"])
        report["leave_one_out"][label] = result
    policy = run_week10_evaluation(output / "response.json")
    report["response"] = policy["summary_metrics"]
    (output / "experiments.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    run()
