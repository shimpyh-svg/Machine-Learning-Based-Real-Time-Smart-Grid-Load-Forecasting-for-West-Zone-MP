"""Harmonisation + admissibility filter for the Indore and Mhow feeder returns.

Every accepted record satisfies the accounting constraints of feeder loss
reporting:  injected units > 0, 0 < BE <= 100, 0 <= AT&C <= 100 and a
collection efficiency (reported or implied by the AT&C identity) in [0, 200].
"""
import re, os
import numpy as np
import pandas as pd

MONTHS = {m: i + 1 for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"])}

INDORE_FILE = os.environ.get("INDORE_FILE", "Dataset-Indore/Indore_2023_2024_2025_Combined.xlsx")
MHOW_FILE = os.environ.get("MHOW_FILE", "Dataset-Mhow/JAN 2023 APRIL 2025 MHOW DATASET.xlsx")


def _num(s):
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False)
                         .str.replace("%", "", regex=False).str.strip(), errors="coerce")


def _month(s):
    return s.astype(str).str.strip().str.upper().str[:3].map(MONTHS)


def _key(s):
    return s.astype(str).str.upper().str.replace(r"[^A-Z0-9]+", " ", regex=True).str.strip()


def load_indore():
    d = pd.read_excel(INDORE_FILE)
    o = pd.DataFrame({
        "MONTH": _month(d["Month"]), "YEAR": _num(d["Year"]),
        "ZONE": d["Division"], "SUBSTATION": d["Substation_33_11kV"], "FEEDER": d["Feeder_11kV"],
        "FEEDER_TYPE": d["Feeder_Type"], "NO_OF_DTR": _num(d["No_of_DTR"]),
        "CONSUMERS": _num(d["Total_Consumers"]), "INPUT": _num(d["Input_Units"]),
        "SOLD": _num(d["Sold_Units"]), "BE_REP": _num(d["Billing_Eff"]), "LOAD": _num(d["Load"]),
        "DEMAND": _num(d["Demand"]), "ARREARS": _num(d["Arrears"]), "COLLECTION": _num(d["Collection"]),
        "SUBSIDY": _num(d["Subsidy"]), "CE_REP": _num(d["Coll_Eff"]), "ATC_REP": _num(d["ATC_Loss"]),
        "ABR": _num(d["ABR"]), "SOURCE": d["Source_File"]})
    # Period column is the more reliable date where Month/Year are blank
    per = pd.to_datetime(d["Period"], format="%b %Y", errors="coerce")
    o["MONTH"] = o["MONTH"].fillna(per.dt.month)
    o["YEAR"] = o["YEAR"].fillna(per.dt.year)
    o["SITE"] = "Indore"
    return o


def load_mhow():
    d = pd.read_excel(MHOW_FILE)
    d.columns = [str(c).strip() for c in d.columns]
    o = pd.DataFrame({
        "MONTH": _month(d["Month"]), "YEAR": _num(d["Year"]),
        "ZONE": d["Division"], "SUBSTATION": d["33/11 KV S/S"], "FEEDER": d["11 KV Feeder"],
        "FEEDER_TYPE": d["Feeder Type"], "NO_OF_DTR": np.nan, "CONSUMERS": np.nan,
        "INPUT": _num(d["Input Units"]), "SOLD": _num(d["Sold Units"]), "BE_REP": _num(d["Billing Eff %"]),
        "LOAD": _num(d["Load KW"]), "DEMAND": _num(d["Demand (Lakh)"]), "ARREARS": _num(d["Arrears (Lakh)"]),
        "COLLECTION": _num(d["Collection (Lakh)"]), "SUBSIDY": _num(d["Subsidy (Lakh)"]),
        "CE_REP": _num(d["Coll. Eff %"]), "ATC_REP": _num(d["AT&C Loss %"]), "ABR": _num(d["ABR"]),
        "SOURCE": "MHOW"})
    o["SITE"] = "Mhow"
    return o


def admissibility_filter(o, tol=2.0):
    """Content-based validation. Returns (clean frame, audit dict)."""
    a = {"raw_rows": len(o)}
    o = o.copy()
    o = o[o["MONTH"].notna() & o["YEAR"].between(2023, 2025)]
    o = o[o["FEEDER"].notna() & (o["FEEDER"].astype(str).str.strip() != "")]
    a["with_date_and_feeder"] = len(o)
    a["missing_target"] = int(o["ATC_REP"].isna().sum())
    a["atc_negative"] = int((o["ATC_REP"] < 0).sum())
    a["atc_above_100"] = int((o["ATC_REP"] > 100).sum())
    a["sold_gt_input"] = int((o["SOLD"] > o["INPUT"]).sum())
    a["input_nonpositive"] = int((o["INPUT"] <= 0).sum())
    a["ce_equals_100_minus_atc"] = int((abs(o["CE_REP"] - (100 - o["ATC_REP"])) < 0.01).sum())

    be_calc = 100 * o["SOLD"] / o["INPUT"].where(o["INPUT"] > 0)
    # row-consistency check against column shifts: units-derived BE must agree with the reported BE
    consistent = o["BE_REP"].isna() | ((be_calc - o["BE_REP"]).abs() <= tol)
    a["be_inconsistent_shifted"] = int((~consistent & be_calc.notna()).sum())
    be = be_calc
    atc = o["ATC_REP"]
    ce = o["CE_REP"].where(o["CE_REP"].between(0, 200))
    ident = (100 - be * o["CE_REP"] / 100 - atc).abs()
    mode = np.where(o["CE_REP"].isna(), "ce_absent",
                    np.where(ident <= tol, "identity_exact", "identity_approx"))
    ok = (be.between(0.01, 100) & consistent & atc.between(0, 100)
          & (o["CE_REP"].isna() | o["CE_REP"].between(0, 200)))
    o["BE"] = be
    o["TD"] = 100 - be
    o["CE"] = ce
    o["ATC"] = atc
    o["PARSE_MODE"] = mode
    o = o[ok].copy()
    o["DATE"] = pd.to_datetime(dict(year=o["YEAR"].astype(int), month=o["MONTH"].astype(int), day=1))
    for c in ["ZONE", "SUBSTATION", "FEEDER"]:
        o[c] = _key(o[c])
    o["FEEDER_TYPE"] = o["FEEDER_TYPE"].astype(str).str.upper().str.strip().replace({"NAN": "UNKNOWN", "—": "UNKNOWN"})
    o["FID"] = o["ZONE"] + "|" + o["SUBSTATION"] + "|" + o["FEEDER"]
    before = len(o)
    o = o.sort_values(["FID", "DATE"]).drop_duplicates(["FID", "DATE"], keep="first")
    a["duplicates_removed"] = before - len(o)
    a["accepted"] = len(o)
    for m in ["identity_exact", "identity_approx", "ce_absent"]:
        a["accepted_" + m] = int((o["PARSE_MODE"] == m).sum())
    return o.reset_index(drop=True), a


if __name__ == "__main__":
    for f in (load_indore, load_mhow):
        c, a = admissibility_filter(f())
        print(f.__name__, a)
        print(c.groupby(c.DATE.dt.year).size().to_dict(), "feeders", c.FID.nunique(),
              "subst", c.SUBSTATION.nunique(), "zones", c.ZONE.nunique())
        print(c[["ATC", "BE", "CE", "TD"]].describe().round(2).to_string())
        print(c.groupby("DATE").size().to_string())
