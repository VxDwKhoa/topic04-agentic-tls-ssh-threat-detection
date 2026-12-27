"""Offline release run. Train only on validated metadata and replay later observations."""
import argparse
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, f1_score

from src.agent.workflow import ThreatHuntingAgent
from src.evaluation.release_audit import audit, LAB, ROOT
from src.features.zeek_lab_loader import L3_L4_ZEEK_FEATURE_COLUMNS, L5_L6_ZEEK_FEATURE_COLUMNS
from src.hunting.evidence_graph import EvidenceGraphBuilder
from src.models.run_week8b_zeek_fusion_ablation import ZeekRulesBaseline
from src.response.demo_end_to_end import EndToEndDemoRunner
from src.response.schemas import RetestObservation

SEED = 42
FLOW = list(L3_L4_ZEEK_FEATURE_COLUMNS)
SESSION = [c for c in L5_L6_ZEEK_FEATURE_COLUMNS if c != "cert_spki_token"]
VERSIONS = {"rule": "ZeekRulesBaseline-v2", "classifier": "release-rf-v1", "fusion": "release-v1"}


def matrix(df, columns):
    x = df[columns].copy()
    for c in columns:
        if not pd.api.types.is_numeric_dtype(x[c]):
            x[c] = x[c].astype("string").fillna("unknown")
    return pd.get_dummies(x, dtype=float).fillna(-1).astype(float)


def metrics(y, score, threshold):
    pred = score >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist()
    return dict(n=len(y), threshold=float(threshold), tn=tn, fp=fp, fn=fn, tp=tp,
                macro_f1=float(f1_score(y, pred, average="macro")), f1=float(f1_score(y, pred)),
                average_precision=float(average_precision_score(y, score)),
                brier=float(brier_score_loss(y, score)), fpr=fp/(fp+tn), fp_per_1000=1000*fp/len(y))


def fit(train, val, test, columns, rule_weight=0.0):
    x = matrix(train, columns)
    rf = RandomForestClassifier(n_estimators=128, min_samples_leaf=2, random_state=SEED)
    rf.fit(x, train.label)
    rules = ZeekRulesBaseline().fit(train)

    def score(df):
        features = matrix(df, columns).reindex(columns=x.columns, fill_value=0)
        prob = rf.predict_proba(features)[:, 1]
        rule, codes = rules.score_with_reasons(df)
        total = rule_weight*rule + (1-rule_weight)*prob
        return df.assign(s_total=total, s_rule=rule, s_classifier=prob, reason_codes=codes,
                         w_rule=rule_weight*rule, w_classifier=(1-rule_weight)*prob)

    validation = score(val)
    threshold = max(np.arange(1, 100)/100, key=lambda t: (
        f1_score(val.label, validation.s_total >= t), t))
    scored = score(test).assign(threshold=threshold)
    return scored, metrics(test.label, scored.s_total, threshold), dict(
        model=rf, rules=rules, columns=columns, encoded=list(x.columns),
        threshold=float(threshold), rule_weight=rule_weight, versions=VERSIONS)


def investigate(scored):
    runner = EndToEndDemoRunner()
    agent = ThreatHuntingAgent(graph_builder=EvidenceGraphBuilder(default_detector_versions=VERSIONS))
    sessions = scored.sort_values("ts_epoch")
    outcomes = []
    for (host, window), current in sessions.groupby(["src_host_token", "window_id"], sort=False):
        if not (current.s_total >= current.threshold).any():
            continue
        future = sessions[(sessions.src_host_token == host) & (sessions.ts_epoch > current.ts_epoch.max())
                          & (sessions.window_id != window)]
        post = future if future.empty else future[future.window_id == future.window_id.iloc[0]]
        clean = current.drop(columns=["split", "split_cohort", "episode", "evidence_scope", "raw_window_id"])
        for incident in agent.investigate_dataframe(clean, environment="production", asset_criticality="high"):
            plan = runner.planner.plan_from_investigation(incident)
            gate = runner.gate.evaluate(plan)
            action = runner.simulator.execute_plan(plan, gate)
            if action.network_state_mutated:
                raise ValueError("Proposal-only run changed simulator network state")
            if post.empty:
                outcomes.append(dict(before=current.session_id.tolist(), after=[],
                                     investigation=incident.to_dict(), plan=plan.to_dict(), gate=gate.to_dict(),
                                     action=action.to_dict(), retest=None))
                continue
            observation = RetestObservation(
                window_id=int(post.window_id.iloc[0]), post_max_s_total=float(post.s_total.max()),
                post_alerted_flow_count=int((post.s_total >= post.threshold).sum()),
                post_total_flow_count=len(post), notes="Later recorded window. No causal effect inferred.")
            result = runner.verifier.verify(action, observation, runner.simulator)
            follow_up = "alerts_persist" if observation.post_alerted_flow_count else "no_alert_in_next_window"
            outcomes.append(dict(before=current.session_id.tolist(), after=post.session_id.tolist(),
                                 last_before=float(current.ts_epoch.max()), first_after=float(post.ts_epoch.min()),
                                 investigation=incident.to_dict(), plan=plan.to_dict(), gate=gate.to_dict(),
                                 action=action.to_dict(), observation=observation.to_dict(), follow_up=follow_up, retest=result.to_dict()))
    if not any(o["after"] for o in outcomes):
        raise ValueError("No alert with a later window on the same source")
    return outcomes


def run(output):
    checks = audit()
    df = pd.read_parquet(ROOT / LAB)
    train, val, test = [df[df.split == s] for s in ("train", "val", "test")]
    if df.session_id.duplicated().any() or df.groupby("src_host_token").split.nunique().max() != 1:
        raise ValueError("Split integrity failure")
    scores = {}
    for name, features in [("flow", FLOW), ("session_context", SESSION), ("combined", FLOW+SESSION)]:
        _, scores[name], _ = fit(train, val, test, features)
    scored, scores["release"], checkpoint = fit(train, val, test, FLOW+SESSION, 0.2)
    day = df.ts_start.str[:10]
    days = sorted(day.unique())
    if len(days) != 3:
        raise ValueError("Expected three collection days for chronological evaluation")
    _, scores["strict_time"], _ = fit(*(df[day == d] for d in days), FLOW+SESSION, 0.2)
    # E4. Fixed nominal 5% FPR on benign validation. No attack enters fitting.
    benign = train[train.label == 0]
    x = matrix(benign, FLOW+SESSION)
    iso = IsolationForest(random_state=SEED).fit(x)
    def anomaly(part):
        return -iso.score_samples(matrix(part, FLOW+SESSION).reindex(columns=x.columns, fill_value=0))
    cutoff = np.quantile(anomaly(val[val.label == 0]), .95, method="higher")
    unseen = {}
    for family in sorted(test.loc[test.label == 1, "attack_label"].unique()):
        part = test[(test.label == 0) | (test.attack_label == family)]
        stat = metrics(part.label, anomaly(part), cutoff)
        stat.pop("brier")  # anomaly scores are not probabilities
        stat["recall"] = stat["tp"] / (stat["tp"] + stat["fn"])
        unseen[family] = stat
    outcomes = investigate(scored)
    # Join labels after the entire inference and response path has completed.
    truth = test.set_index("session_id")
    mappings = [m for o in outcomes for m in o["investigation"]["attack_mappings"]]
    grounded = sum(bool(m["session_ids"]) and set(m["session_ids"]) <= set(o["before"])
                   and bool(m["observed_signals"]) for o in outcomes for m in o["investigation"]["attack_mappings"])
    aligned = sum(m["technique_id"] in set(truth.loc[m["session_ids"], "attack_mapping_candidate"])
                  for m in mappings)
    output.mkdir(exist_ok=True, parents=True)
    joblib.dump(checkpoint, output / "release.joblib", compress=3)
    summary = dict(seed=SEED, python=platform.python_version(), sklearn=sklearn.__version__,
                   versions=VERSIONS, audit=checks, metrics=scores, unseen=unseen,
                   incidents=len(outcomes), retested=sum(bool(o["after"]) for o in outcomes),
                   mappings=len(mappings), grounded=grounded, candidate_matches=aligned, mapped=sum(bool(o["investigation"]["attack_mappings"]) for o in outcomes))
    summary["follow_up"] = {key: sum(o.get("follow_up") == key for o in outcomes)
                            for key in ("alerts_persist", "no_alert_in_next_window")}
    summary["mapped_with_follow_up"] = sum(bool(o["after"] and o["investigation"]["attack_mappings"]) for o in outcomes)
    for name, content in (("summary", summary), ("incidents", outcomes)):
        (output / (name+".json")).write_text(json.dumps(content, indent=2, allow_nan=False)+"\n")
    print(json.dumps(scores["release"]), "follow-ups", summary["retested"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("build/final"))
    run(parser.parse_args().output)
