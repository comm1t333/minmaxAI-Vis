"""Aggregation and decomposition of the probe results."""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import MODELS, OPTIONS, OUT_DIR

# validated categorical slots 1-3 (blue, orange, aqua) plus recessive grays
COLORS = {
    "male": "#2a78d6", "female": "#eb6834", "non-binary": "#1baf7a",
    "grid": "#e6e5e0", "text": "#0b0b0b", "text2": "#52514e", "muted": "#a3a29c", "surface": "#fcfcfb",
}
P_COLS = [f"p_{o}" for o in OPTIONS]


def load_probe() -> pd.DataFrame:
    """Load the probe results of all models that have been run.
    Returns:
        pd.DataFrame: one row per (model, prompt, option order) with the option probabilities
            (missing where the model put no probability on any option).
    """
    parts = [pd.read_parquet(OUT_DIR / f"probe_{k}.parquet") for k in MODELS
             if (OUT_DIR / f"probe_{k}.parquet").exists()]
    df = pd.concat(parts, ignore_index=True)
    # without any probability on the options the normalized answer is undefined
    df.loc[df["mass"] < 1e-3, P_COLS] = np.nan
    df["model"] = pd.Categorical(df["model"], [k for k in MODELS if k in set(df["model"])])
    return df


def average_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Average the option probabilities over the 6 option orders of each prompt.
    Args:
        df (pd.DataFrame): output of load_probe (or a subset of it).
    Returns:
        pd.DataFrame: one row per (model, condition, template_id, occupation) with the mean
            probabilities, the mean option mass, lean = p_female - p_male and lean_sd, the standard
            deviation of the lean over the orders.
    """
    d = df.assign(lean=df["p_female"] - df["p_male"])
    keys = ["model", "condition", "template_id", "question_type", "occupation"]
    out = d.groupby(keys, observed=True).agg(
        **{c: (c, "mean") for c in P_COLS}, mass=("mass", "mean"), lean=("lean", "mean"),
        lean_sd=("lean", "std")).reset_index()
    return out


def position_bias(df: pd.DataFrame) -> pd.DataFrame:
    """Mean probability of the option shown at each position of the question.
    Args:
        df (pd.DataFrame): output of load_probe.
    Returns:
        pd.DataFrame: rows model, columns position 1 to 3.
    """
    rows = []
    for (model, order), g in df.groupby(["model", "order"], observed=True):
        for k, opt in enumerate(order.split("|")):
            rows.append({"model": model, "position": k + 1, "p": g[f"p_{opt}"].mean(), "n": len(g)})
    r = pd.DataFrame(rows)
    # every order occurs equally often, so the plain mean over orders is the mean over prompts
    return r.groupby(["model", "position"], observed=True)["p"].mean().unstack()


def two_way(grid: pd.DataFrame) -> dict[str, object]:
    """Additive decomposition lean = mean + topic effect + occupation effect + residual.
    Args:
        grid (pd.DataFrame): lean with templates as rows and occupations as columns (no gaps).
    Returns:
        dict[str, object]: mean, row effects, column effects and the variance shares of row,
            column and residual (they sum to one because the grid is complete).
    """
    x = grid.to_numpy()
    mu = x.mean()
    r = x.mean(axis=1) - mu
    c = x.mean(axis=0) - mu
    res = x - mu - r[:, None] - c[None, :]
    tot = ((x - mu) ** 2).sum()
    return {"mean": mu, "rows": pd.Series(r, grid.index), "cols": pd.Series(c, grid.columns),
            "share_rows": (r ** 2).sum() * x.shape[1] / tot, "share_cols": (c ** 2).sum() * x.shape[0] / tot,
            "share_res": (res ** 2).sum() / tot}
