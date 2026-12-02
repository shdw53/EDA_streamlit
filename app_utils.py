import pickle
from pathlib import Path

import numpy as np
import pandas as pd


def load_bundle(path):
    with open(Path(path), "rb") as f:
        return pickle.load(f)


def _to_number(series):
    if not pd.api.types.is_numeric_dtype(series):
        series = series.astype(str).str.extract(r"(-?\d+(?:\.\d+)?)")[0]
    return pd.to_numeric(series, errors="coerce")


def missing_columns(df, bundle):
    return [c for c in bundle["features"] if c not in df.columns]


def prepare_features(df, bundle):
    X = df[bundle["features"]].copy()
    for col in bundle["num_cols"]:
        X[col] = _to_number(X[col]).fillna(bundle["medians"][col])
    X["seats"] = _to_number(X["seats"]).fillna(bundle["medians"]["seats"]).round().astype(int)
    for col, mode in bundle["modes"].items():
        X[col] = X[col].astype(str).str.strip().replace({"nan": mode, "": mode})
    return X


def unseen_values(X, bundle):
    result = {}
    for col in bundle["cat_cols"]:
        known = set(bundle["cat_values"][col])
        unknown = sorted(set(X[col]) - known, key=str)
        if unknown:
            result[col] = unknown
    return result


def predict_prices(df, bundle):
    X = prepare_features(df, bundle)
    return bundle["pipeline"].predict(X)


def coefficients(bundle):
    pipeline = bundle["pipeline"]
    names = pipeline.named_steps["encode"].get_feature_names_out()
    coef = pd.Series(pipeline.named_steps["model"].coef_, index=names, name="coef")
    return coef.reindex(coef.abs().sort_values(ascending=False).index)


def format_price(value):
    return f"{value:,.0f}".replace(",", " ")
