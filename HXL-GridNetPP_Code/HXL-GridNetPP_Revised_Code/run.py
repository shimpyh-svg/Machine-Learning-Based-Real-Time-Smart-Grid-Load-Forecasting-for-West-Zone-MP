"""HXL-GridNet++ (revised, leakage-free) — full experiment on Indore and Mhow.

Protocol (identical on both sites)
  * admissibility filter (clean.py) and leakage-free features (features.py)
  * temporal hold-out: train  < 2025-01-01, test  2025-01 .. 2025-04
  * inside training: base block < 2024-09-01, validation block 2024-09 .. 2024-12
  * every selection decision (hyper-parameters, ensemble weights, meta-learner,
    variant choice, conformal quantile) uses training/validation data only
"""
import json, sys, os, warnings, itertools
import numpy as np, pandas as pd
from scipy.optimize import nnls
from scipy.stats import wilcoxon
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV, LinearRegression
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.model_selection import ParameterSampler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, confusion_matrix, f1_score, accuracy_score
from xgboost import XGBRegressor
import shap

from clean import load_indore, load_mhow, admissibility_filter
from features import build, SEASON

warnings.filterwarnings("ignore")
RS = 42
OUT = os.environ.get("RESULTS_DIR", "Results")
TEST_START, VAL_START = pd.Timestamp("2025-01-01"), pd.Timestamp("2024-09-01")


def met(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return dict(MAE=mean_absolute_error(y, p), RMSE=float(np.sqrt(mean_squared_error(y, p))), R2=r2_score(y, p))


def winsor_fit(X, feats, lo=0.01, hi=0.99):
    """per-feature clipping bounds learned on training rows only (categorical codes untouched)"""
    cont = [f for f in feats if not f.endswith("_ENC") and f not in ("ATC_PREV1", "ATC_HMEAN")]
    return {f: (X[f].quantile(lo), X[f].quantile(hi)) for f in cont}


def winsor_apply(d, bounds):
    d = d.copy()
    for f, (a, b) in bounds.items():
        d[f] = d[f].clip(a, b)
    return d


def ridge():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         RidgeCV(alphas=[0.01, 0.1, 1, 5, 10, 25, 50, 100]))


def imp(m):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), m)


def time_folds(dates, k=3):
    """expanding-window folds over calendar months (never over row order)"""
    months = np.sort(dates.dt.to_period("M").unique())
    cut = np.array_split(months[len(months) // 4:], k)
    per = dates.dt.to_period("M").values
    return [(np.where(per < c[0])[0], np.where(np.isin(per, c))[0]) for c in cut]


def tune(make, space, n, X, y, dates):
    folds = time_folds(dates)
    best, bp = np.inf, None
    for p in ParameterSampler(space, n_iter=n, random_state=RS):
        s = []
        for tr, va in folds:
            m = make(p).fit(X.iloc[tr], y.iloc[tr])
            s.append(np.sqrt(mean_squared_error(y.iloc[va], m.predict(X.iloc[va]))))
        if np.mean(s) < best:
            best, bp = np.mean(s), p
    return bp, best


XGB_SPACE = dict(n_estimators=[300, 500, 700], learning_rate=[0.02, 0.03, 0.05], max_depth=[2, 3, 4, 5],
                 min_child_weight=[1, 3, 5, 8], subsample=[0.7, 0.8, 0.9], colsample_bytree=[0.6, 0.8, 1.0],
                 reg_alpha=[0, 0.3, 1.0], reg_lambda=[1, 3, 8], gamma=[0, 0.1])
ET_SPACE = dict(n_estimators=[300, 500], max_depth=[None, 8, 12, 16], min_samples_split=[2, 5, 8],
                min_samples_leaf=[1, 2, 4, 8], max_features=["sqrt", 0.5, 0.8, 1.0])


def mk_xgb(p):
    return XGBRegressor(objective="reg:squarederror", tree_method="hist", random_state=RS, n_jobs=2, **p)


def mk_et(p):
    return imp(ExtraTreesRegressor(random_state=RS, n_jobs=2, **p))


def fit_components(Xa, ya, px, pe):
    return {"Ridge": ridge().fit(Xa, ya), "XGBoost": mk_xgb(px).fit(Xa, ya), "ExtraTrees": mk_et(pe).fit(Xa, ya)}


def predict(models, X):
    return {k: m.predict(X) for k, m in models.items()}


def inv_w(preds, y, names):
    r = np.array([np.sqrt(mean_squared_error(y, preds[n])) for n in names])
    w = (1 / (r + 1e-8)); return w / w.sum()


def nnls_meta(preds, y, names, lam=1e3):
    """non-negative, sum-to-one (convex) combination without intercept:
    the simplex constraint is imposed through a heavily weighted augmentation row."""
    Z = np.column_stack([preds[n] for n in names])
    Za = np.vstack([Z, lam * np.ones(len(names))])
    ya = np.concatenate([np.asarray(y, float), [lam]])
    coef, _ = nnls(Za, ya)
    return coef / coef.sum(), 0.0


def oof_predictions(X, y, dates, px, pe, names, k=4):
    """pooled out-of-fold predictions over expanding monthly folds of the training partition"""
    P = {n: [] for n in names}; Y = []; I = []
    for tr, va in time_folds(dates, k):
        pr = predict(fit_components(X.iloc[tr], y.iloc[tr], px, pe), X.iloc[va])
        for n in names:
            P[n].append(pr[n])
        Y.append(y.iloc[va].values); I.append(va)
    return {n: np.concatenate(P[n]) for n in names}, np.concatenate(Y), np.concatenate(I)


def run_site(site, raw, task="N", n_xgb=20, n_et=10, full=True):
    clean, audit = admissibility_filter(raw)
    d, feats = build(clean, task)
    tr, te = d[d.DATE < TEST_START], d[d.DATE >= TEST_START]
    wb = winsor_fit(tr, feats)
    tr, te = winsor_apply(tr, wb), winsor_apply(te, wb)
    b, v = tr[tr.DATE < VAL_START], tr[tr.DATE >= VAL_START]
    Xtr, ytr, Xte, yte = tr[feats], tr.ATC, te[feats], te.ATC
    res = dict(site=site, task=task, audit=audit, n_train=len(tr), n_base=len(b), n_val=len(v), n_test=len(te),
               n_feat=len(feats), feats=feats, feeders=int(clean.FID.nunique()),
               substations=int(clean.SUBSTATION.nunique()), zones=int(clean.ZONE.nunique()),
               by_year=clean.groupby(clean.DATE.dt.year).size().to_dict(),
               atc_mean=float(clean.ATC.mean()), atc_std=float(clean.ATC.std()), td_mean=float(clean.TD.mean()),
               be_mean=float(clean.BE.mean()), ce_mean=float(clean.CE.mean()))
    # 1. hyper-parameters: expanding monthly folds on the training partition only
    px, sx = tune(mk_xgb, XGB_SPACE, n_xgb, Xtr, ytr, tr.DATE)
    pe, se = tune(mk_et, ET_SPACE, n_et, Xtr, ytr, tr.DATE)
    res["xgb_params"], res["et_params"] = px, pe
    names = ["Ridge", "XGBoost", "ExtraTrees"]
    # 2. combination learned on pooled out-of-fold predictions (training partition only)
    pv, yv, iv = oof_predictions(Xtr, ytr, tr.DATE, px, pe, names)
    vATC = pd.Series(yv)
    w = inv_w(pv, vATC, names)
    phi, phi0 = nnls_meta(pv, vATC, names)
    yA_v = sum(w[i] * pv[n] for i, n in enumerate(names))
    yB_v = sum(phi[i] * pv[n] for i, n in enumerate(names)) + phi0
    rA, rB = met(vATC, yA_v)["RMSE"], met(vATC, yB_v)["RMSE"]
    variant = "B" if rB < 0.99 * rA else "A"      # learned weights accepted only if >1 % better
    res["n_oof"] = int(len(yv))
    res.update(weights=dict(zip(names, w.round(4).tolist())), meta=dict(zip(names, phi.round(4).tolist())),
               val_rmse=dict(A=rA, B=rB, **{n: met(vATC, pv[n])["RMSE"] for n in names}), variant=variant)
    # 3. refit components on the full training partition and apply the frozen combination
    mf = fit_components(Xtr, ytr, px, pe)
    pt = predict(mf, Xte)
    yA = np.clip(sum(w[i] * pt[n] for i, n in enumerate(names)), 0, 100)
    yB = np.clip(sum(phi[i] * pt[n] for i, n in enumerate(names)) + phi0, 0, 100)
    yhat = yB if variant == "B" else yA
    # 4. baselines (same features, same partition)
    pers = te.ATC_PREV1.fillna(te.ATC_HMEAN).fillna(ytr.mean()).values
    base = {"Persistence (last observed AT&C)": pers}
    if task == "N":
        base["Identity prior (BE(t), last CE)"] = np.clip(te.ATC_PRIOR.fillna(pd.Series(pers, index=te.index)).values, 0, 100)
    for nm, m in {"Linear regression": imp(LinearRegression()),
                  "Random forest": imp(RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=RS, n_jobs=2)),
                  "Gradient boosting": imp(GradientBoostingRegressor(random_state=RS)),
                  "Support vector regression": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), SVR(C=10, epsilon=1.0))}.items():
        base[nm] = m.fit(Xtr, ytr).predict(Xte)
    rows = {**base, "HXL component: Ridge": pt["Ridge"], "HXL component: XGBoost": pt["XGBoost"],
            "HXL component: ExtraTrees": pt["ExtraTrees"], "HXL-GridNet++ variant A (inverse-RMSE)": yA,
            "HXL-GridNet++ variant B (convex meta-learner)": yB, "HXL-GridNet++ (selected on validation)": yhat}
    bench = pd.DataFrame([{**{"Model": k}, **met(yte, p)} for k, p in rows.items()])
    bench["Skill vs persistence (%)"] = 100 * (1 - bench.RMSE / bench.RMSE.iloc[0])
    res["bench"] = bench.round(4).to_dict("records")
    # significance: proposed vs each baseline, absolute errors, one-sided Wilcoxon
    e0 = np.abs(yte.values - yhat)
    res["wilcoxon"] = {k: float(wilcoxon(e0, np.abs(yte.values - p), alternative="less").pvalue) for k, p in base.items()}
    # 5. ablation (each subset: inverse-RMSE weights from the validation block)
    abl = []
    for r in range(1, 4):
        for sub in itertools.combinations(names, r):
            ws = inv_w(pv, vATC, list(sub))
            p = np.clip(sum(ws[i] * pt[n] for i, n in enumerate(sub)), 0, 100)
            abl.append({"Configuration": " + ".join(sub), **met(yte, p)})
    abl.append({"Configuration": "Full, convex NNLS meta-learner (variant B)", **met(yte, np.clip(yB, 0, 100))})
    res["ablation"] = pd.DataFrame(abl).round(4).to_dict("records")
    # feature-block ablation for the selected configuration
    blocks = {"without energy-account block (month t)": [f for f in feats if f in
              ["BE", "TD", "LOG_INPUT", "LOG_SOLD", "LOG_LOAD", "LOG_DEMAND", "ARREAR_TO_DEMAND", "SUBSIDY_TO_DEMAND",
               "INPUT_PER_KW", "ABR_T", "ATC_PRIOR", "INPUT_PER_DTR", "CONS_PER_DTR"]],
              "without feeder-history block": [f for f in feats if "PREV" in f or "HMEAN" in f or "HSTD" in f or f in ["N_HIST", "ATC_MOM", "CE_MOM", "ATC_PRIOR"]],
              "without calendar and categorical block": [f for f in feats if f.startswith("MONTH") or f.endswith("_ENC") or f == "QUARTER"]}
    fab = []
    for nm, drop in blocks.items():
        keep = [f for f in feats if f not in drop]
        if len(drop) == 0 or len(keep) == 0:
            continue
        pvv, yvv, _ = oof_predictions(Xtr[keep], ytr, tr.DATE, px, pe, names); ww = inv_w(pvv, pd.Series(yvv), names)
        mff = fit_components(Xtr[keep], ytr, px, pe); ptt = predict(mff, Xte[keep])
        fab.append({"Configuration": nm, "n_feat": len(keep), **met(yte, np.clip(sum(ww[i] * ptt[n] for i, n in enumerate(names)), 0, 100))})
    res["feature_ablation"] = pd.DataFrame(fab).round(4).to_dict("records")
    # 6. uncertainty: original band (1.96 sd + disagreement) vs split-conformal on the validation block
    dis_v = np.std(np.column_stack([pv[n] for n in names]), axis=1)
    dis_t = np.std(np.column_stack([pt[n] for n in names]), axis=1)
    yv_sel = np.clip(yB_v if variant == "B" else yA_v, 0, 100)
    ev = yv - yv_sel
    cov = []
    for lvl in (0.80, 0.90, 0.95):
        z = {0.80: 1.2816, 0.90: 1.6449, 0.95: 1.96}[lvl]
        u_orig = z * ev.std() + dis_t
        s_v = np.abs(ev) / (1 + dis_v / dis_v.mean())
        q = np.quantile(s_v, min(1, np.ceil((len(ev) + 1) * lvl) / len(ev)))
        u_conf = q * (1 + dis_t / dis_v.mean())
        cov.append({"Nominal": lvl, "Residual+disagreement coverage": float(np.mean(np.abs(yte - yhat) <= u_orig)),
                    "Residual+disagreement width": float(np.mean(2 * u_orig)),
                    "Conformal coverage": float(np.mean(np.abs(yte - yhat) <= u_conf)), "Conformal width": float(np.mean(2 * u_conf))})
    res["coverage"] = cov
    # 7. risk layer: thresholds 30/50; compared with the persistence-based classifier
    cls = lambda a: np.where(a >= 50, 2, np.where(a >= 30, 1, 0))
    cy, cp, cb = cls(yte.values), cls(yhat), cls(pers)
    res["risk"] = dict(cm=confusion_matrix(cy, cp, labels=[0, 1, 2]).tolist(), acc=accuracy_score(cy, cp),
                       macro_f1=f1_score(cy, cp, average="macro"), high_recall=float(np.mean(cp[cy == 2] == 2)) if (cy == 2).any() else None,
                       pers_acc=accuracy_score(cy, cb), pers_macro_f1=f1_score(cy, cb, average="macro"),
                       pers_high_recall=float(np.mean(cb[cy == 2] == 2)) if (cy == 2).any() else None,
                       class_counts=np.bincount(cy, minlength=3).tolist())
    # 8. SHAP over the tree components (test partition)
    if full:
        sx_ = shap.TreeExplainer(mf["XGBoost"]).shap_values(Xte)
        et = mf["ExtraTrees"]; Xi = et[:-1].transform(Xte)
        se_ = shap.TreeExplainer(et[-1]).shap_values(Xi[:400], check_additivity=False)[:, :len(feats)]
        phi_ = 0.5 * (np.abs(sx_).mean(0) + np.abs(se_).mean(0))
        res["shap"] = dict(sorted(zip(feats, phi_.round(4).tolist()), key=lambda t: -t[1]))
    pd.DataFrame({"DATE": te.DATE.values, "FID": te.FID.values, "y": yte.values, "yhat": yhat, "pers": pers,
                  **{n: pt[n] for n in names}}).to_csv(f"{OUT}/pred_{site}_{task}.csv", index=False)
    # monthly aggregates for corpus figure
    res["monthly"] = clean.groupby(clean.DATE.dt.strftime("%Y-%m")).ATC.agg(["count", "mean", lambda s: s.quantile(.25), lambda s: s.quantile(.75)]).round(3).reset_index().values.tolist()
    return res, d, feats, (px, pe)


def rolling_seasonal(site, d, feats, px, pe, first="2024-03"):
    """rolling-origin one-step evaluation: each month is predicted by models trained on all earlier months.
    Ensemble weights for each origin come from the last four training months (validation block)."""
    names = ["Ridge", "XGBoost", "ExtraTrees"]
    months = sorted(d.DATE.dt.strftime("%Y-%m").unique())
    out = []
    for mth in [m for m in months if m >= first]:
        t0 = pd.Timestamp(mth + "-01")
        tr, te = d[d.DATE < t0], d[d.DATE == t0]
        if len(te) < 5 or len(tr) < 200:
            continue
        wb = winsor_fit(tr, feats); tr, te = winsor_apply(tr, wb), winsor_apply(te, wb)
        vs = t0 - pd.DateOffset(months=4)
        b, v = tr[tr.DATE < vs], tr[tr.DATE >= vs]
        if len(v) < 30 or len(b) < 150:
            continue
        pv = predict(fit_components(b[feats], b.ATC, px, pe), v[feats]); w = inv_w(pv, v.ATC, names)
        pt = predict(fit_components(tr[feats], tr.ATC, px, pe), te[feats])
        p = np.clip(sum(w[i] * pt[n] for i, n in enumerate(names)), 0, 100)
        pers = te.ATC_PREV1.fillna(te.ATC_HMEAN).fillna(tr.ATC.mean()).values
        out.append(pd.DataFrame({"month": mth, "season": SEASON[t0.month], "y": te.ATC.values, "p": p, "pers": pers}))
    o = pd.concat(out)
    o.to_csv(f"{OUT}/rolling_{site}.csv", index=False)
    rows = []
    for s, g in o.groupby("season"):
        rows.append({"Season": s, "n": len(g), "months": g.month.nunique(), **met(g.y, g.p),
                     "Persistence RMSE": met(g.y, g.pers)["RMSE"]})
    return rows


if __name__ == "__main__":
    import os; os.makedirs(OUT, exist_ok=True)
    allres = {}
    for site, loader in (("Indore", load_indore), ("Mhow", load_mhow)):
        raw = loader()
        r, d, feats, (px, pe) = run_site(site, raw, "N")
        print(site, "N done", r["variant"], flush=True)
        r["seasonal_rolling"] = rolling_seasonal(site, d, feats, px, pe)
        print(site, "rolling done", flush=True)
        rf, *_ = run_site(site, raw, "F", n_xgb=12, n_et=6, full=False)
        allres[site] = {"N": r, "F": rf}
        json.dump(allres, open(f"{OUT}/results.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        b = pd.DataFrame(r["bench"]); print(b.to_string()); print(pd.DataFrame(rf["bench"])[["Model", "MAE", "RMSE", "R2"]].to_string())
