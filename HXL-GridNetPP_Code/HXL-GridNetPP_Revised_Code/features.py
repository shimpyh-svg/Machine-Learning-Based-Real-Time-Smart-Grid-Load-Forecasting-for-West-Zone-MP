"""Feature construction for two tasks, both leakage-free by design.

Task N (billing-close nowcast): AT&C of month t is estimated when the energy
account of month t is closed (injected/billed units, billed demand, opening
arrears known) but before the collection return is final.  No collection-side
quantity of month t (collection, collection efficiency, CRPU, total realisation)
and no quantity computed from the target enters the design matrix.

Task F (one-month-ahead forecast): only information up to month t-1.
"""
import numpy as np
import pandas as pd

SEASON = {3: "Summer", 4: "Summer", 5: "Summer", 6: "Summer", 7: "Monsoon", 8: "Monsoon",
          9: "Monsoon", 10: "Winter", 11: "Winter", 12: "Winter", 1: "Winter", 2: "Winter"}

HIST_VARS = ["ATC", "BE", "CE"]


def build(c, task="N"):
    d = c.sort_values(["FID", "DATE"]).copy()
    d["MONTH_SIN"] = np.sin(2 * np.pi * d["MONTH"] / 12)
    d["MONTH_COS"] = np.cos(2 * np.pi * d["MONTH"] / 12)
    d["QUARTER"] = (d["MONTH"] - 1) // 3 + 1
    d["SEASON"] = d["MONTH"].map(SEASON)
    # month index for gap-aware lags: a lag is only used if the earlier record is exactly k months back
    d["MIDX"] = d["DATE"].dt.year * 12 + d["DATE"].dt.month
    g = d.groupby("FID", group_keys=False)
    feats = ["MONTH_SIN", "MONTH_COS", "QUARTER"]
    for k in (1, 2, 3):
        prev_idx = g["MIDX"].shift(k)
        for v in HIST_VARS:
            val = g[v].shift(k)
            # value of the most recent k-th record, plus its age in months (handles irregular sampling)
            d[f"{v}_PREV{k}"] = val
            feats.append(f"{v}_PREV{k}")
        d[f"AGE_PREV{k}"] = d["MIDX"] - prev_idx
        feats.append(f"AGE_PREV{k}")
    # expanding feeder history (strictly before t)
    for v in HIST_VARS:
        d[f"{v}_HMEAN"] = g[v].transform(lambda s: s.shift(1).expanding().mean())
        d[f"{v}_HSTD"] = g[v].transform(lambda s: s.shift(1).expanding().std())
        feats += [f"{v}_HMEAN", f"{v}_HSTD"]
    d["N_HIST"] = g.cumcount()
    d["ATC_MOM"] = d["ATC_PREV1"] - d["ATC_PREV2"]
    d["CE_MOM"] = d["CE_PREV1"] - d["CE_PREV2"]
    feats += ["N_HIST", "ATC_MOM", "CE_MOM"]
    if task == "N":
        # energy-account quantities of month t (known at billing close)
        d["LOG_INPUT"] = np.log1p(d["INPUT"].clip(lower=0))
        d["LOG_SOLD"] = np.log1p(d["SOLD"].clip(lower=0))
        d["LOG_LOAD"] = np.log1p(d["LOAD"].clip(lower=0))
        d["LOG_DEMAND"] = np.log1p(d["DEMAND"].clip(lower=0))
        d["ARREAR_TO_DEMAND"] = d["ARREARS"] / (d["DEMAND"].abs() + 1)
        d["SUBSIDY_TO_DEMAND"] = d["SUBSIDY"] / (d["DEMAND"].abs() + 1)
        d["INPUT_PER_KW"] = d["INPUT"] / (d["LOAD"].abs() + 1)
        d["ABR_T"] = d["ABR"].where(d["ABR"].between(0, 50))
        # physically motivated identity prior: AT&C if collection efficiency repeats last known value
        ce_ref = d["CE_PREV1"].fillna(d["CE_HMEAN"])
        d["ATC_PRIOR"] = (100 - d["BE"] * ce_ref / 100).clip(-50, 100)
        feats += ["BE", "TD", "LOG_INPUT", "LOG_SOLD", "LOG_LOAD", "LOG_DEMAND", "ARREAR_TO_DEMAND",
                  "SUBSIDY_TO_DEMAND", "INPUT_PER_KW", "ABR_T", "ATC_PRIOR"]
        if d["NO_OF_DTR"].notna().any():
            d["INPUT_PER_DTR"] = d["INPUT"] / (d["NO_OF_DTR"].abs() + 1)
            d["CONS_PER_DTR"] = d["CONSUMERS"] / (d["NO_OF_DTR"].abs() + 1)
            feats += ["INPUT_PER_DTR", "CONS_PER_DTR"]
    else:
        d["ATC_PRIOR"] = d["ATC_PREV1"]
    cats = ["SUBSTATION", "FEEDER_TYPE", "SEASON"]
    for cc in cats:
        d[cc + "_ENC"] = d[cc].astype("category").cat.codes
        feats.append(cc + "_ENC")
    if task == "F":
        d = d[d["N_HIST"] >= 1]          # a forecast needs at least one past observation
    return d.reset_index(drop=True), feats
