"""Feature encoding and scoring shared between release evaluation and inference."""
import pandas as pd


def matrix(df, columns):
    x = df[columns].copy()
    for c in columns:
        if not pd.api.types.is_numeric_dtype(x[c]):
            x[c] = x[c].astype("string").fillna("unknown")
    return pd.get_dummies(x, dtype=float).fillna(-1).astype(float)


def score_sessions(df, checkpoint):
    features = matrix(df, checkpoint["columns"]).reindex(columns=checkpoint["encoded"], fill_value=0)
    prob = checkpoint["model"].predict_proba(features)[:, 1]
    rule, codes = checkpoint["rules"].score_with_reasons(df)
    weight = checkpoint["rule_weight"]
    return df.assign(s_total=weight*rule + (1-weight)*prob, s_rule=rule, s_classifier=prob,
                     reason_codes=codes, w_rule=weight*rule, w_classifier=(1-weight)*prob)
