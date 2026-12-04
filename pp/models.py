"""Step 4: baseline models and a preliminary pressure penalty.

Task A - rating estimator (regression). Predicts a player's rating from a window of
         their normal-time moves. No clock, time or opponent-rating features.
         Models: mean baseline, linear regression, random forest, XGBoost.
Task B - pressure penalty. The selected estimator scores both halves of every test-set
         pressure pair (k moves before pressure vs. the first k moves under pressure).
         penalty = estimate(under pressure) - estimate(before pressure), in rating points.
Task C - mistake classifier. Predicts whether a move loses >= 100 cp from clock,
         rating, phase and position features. Models: majority baseline, logistic
         regression, XGBoost. Explained with SHAP values (XGBoost's built-in TreeSHAP).
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score,
                             roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from . import common as C
from .eda import BLUE, RED, INK2, WIDE_BANDS, plt, save
from .features import FEATURES

SEED = 42


def reg_metrics(y, p):
    return dict(MAE=round(mean_absolute_error(y, p), 1),
                RMSE=round(float(np.sqrt(mean_squared_error(y, p))), 1),
                R2=round(r2_score(y, p), 3))


def bootstrap_ci(x, n=2000, seed=SEED):
    x = np.asarray(x)
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


# ---------------------------------------------------------------- task A
def rating_models(w, max_train=400_000):
    tr, va, te = (w[w.split == s] for s in ("train", "val", "test"))
    if len(tr) > max_train:
        tr = tr.sample(max_train, random_state=SEED)
    Xtr, ytr = tr[FEATURES].to_numpy(np.float32), tr.player_elo.to_numpy(np.float32)
    Xva, yva = va[FEATURES].to_numpy(np.float32), va.player_elo.to_numpy(np.float32)
    Xte, yte = te[FEATURES].to_numpy(np.float32), te.player_elo.to_numpy(np.float32)
    models = {
        "Mean baseline": DummyRegressor(strategy="mean"),
        "Linear regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=20,
                                               max_features=0.5, n_jobs=-1, random_state=SEED),
        "XGBoost": XGBRegressor(n_estimators=2000, learning_rate=0.05, max_depth=6,
                                subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
                                early_stopping_rounds=50, eval_metric="mae",
                                n_jobs=-1, random_state=SEED),
    }
    res, fitted = {}, {}
    for name, mdl in models.items():
        if name == "XGBoost":
            mdl.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        else:
            mdl.fit(Xtr, ytr)
        res[name] = dict(val=reg_metrics(yva, mdl.predict(Xva)),
                         test=reg_metrics(yte, mdl.predict(Xte)))
        fitted[name] = mdl
        print(f"  [rating] {name:18s} val {res[name]['val']}  test {res[name]['test']}")
    best = min((n for n in res if n != "Mean baseline"), key=lambda n: res[n]["val"]["MAE"])
    sizes = dict(train=len(tr), val=len(va), test=len(te))
    return res, fitted, best, sizes


# ---------------------------------------------------------------- task B
def response_slope(w, model):
    """Slope of estimated rating on true rating, on validation windows.

    A noisy estimator shrinks toward the average, so a true skill drop of D points
    shows up as only about slope * D. Dividing by the slope gives a
    disattenuated (measurement-error corrected) penalty.
    """
    va = w[w.split == "val"]
    pred = model.predict(va[FEATURES].to_numpy(np.float32))
    return float(np.polyfit(va.player_elo.to_numpy(np.float64), pred, 1)[0])


def pressure_penalty(pairs, model, out, split="test", slope=1.0):
    p = pairs[pairs.split == split].copy()
    if p.empty:
        return {"n_pairs": 0}, p
    Xpre = p[["pre_" + f for f in FEATURES]].to_numpy(np.float32)
    Xpres = p[["pres_" + f for f in FEATURES]].to_numpy(np.float32)
    p["est_pre"] = model.predict(Xpre)
    p["est_pres"] = model.predict(Xpres)
    p["penalty"] = p.est_pres - p.est_pre
    p["cp_change"] = p.pres_cp_mean - p.pre_cp_mean

    def summ(d):
        lo, hi = bootstrap_ci(d.penalty)
        return dict(n=int(len(d)), mean=round(float(d.penalty.mean()), 1),
                    mean_corrected=round(float(d.penalty.mean()) / slope, 1),
                    median=round(float(d.penalty.median()), 1),
                    ci95=[round(lo, 1), round(hi, 1)],
                    mean_cp_before=round(float(d.pre_cp_mean.mean()), 1),
                    mean_cp_under=round(float(d.pres_cp_mean.mean()), 1))

    summary = {"n_pairs": int(len(p)), "response_slope": round(slope, 3),
               "overall": summ(p), "by_band": {}, "by_tc": {}}
    for lo, hi in WIDE_BANDS:
        d = p[(p.player_elo >= lo) & (p.player_elo < hi)]
        if len(d) >= 5:
            summary["by_band"][f"{lo}-{hi - 1}"] = summ(d)
    for tc in ("blitz", "rapid"):
        d = p[p.tc_cat == tc]
        if len(d) >= 5:
            summary["by_tc"][tc] = summ(d)

    # figure: penalty by rating band with 95% CIs
    bb = summary["by_band"]
    if bb:
        labels = list(bb)
        means = [bb[k]["mean"] for k in labels]
        err = np.array([[bb[k]["mean"] - bb[k]["ci95"][0], bb[k]["ci95"][1] - bb[k]["mean"]]
                        for k in labels]).T
        fig, ax = plt.subplots(figsize=(7, 3.8))
        ax.bar(labels, means, 0.55, color=RED)
        ax.errorbar(labels, means, yerr=err, fmt="none", ecolor=INK2, capsize=4, linewidth=1)
        ax.axhline(0, color=INK2, linewidth=1)
        for i, v in enumerate(means):
            ax.text(i - 0.15, v / 2, f"{v:+.0f}", ha="center", va="center", color="white",
                    fontsize=9, fontweight="bold")
        ax.set_xticks(range(len(labels)), [f"{k}\n(n={bb[k]['n']:,})" for k in labels])
        ax.set(title="Preliminary pressure penalty by rating band",
               xlabel="Player rating band", ylabel="Change in estimated rating\n(under pressure - before)")
        save(fig, out, "fig7_pressure_penalty_by_band.png")
    return summary, p


# ---------------------------------------------------------------- task C
CLF_FEATURES = ["frac_remaining", "clk_before", "time_spent", "player_elo", "elo_diff",
                "tc_rapid", "base", "inc", "ply", "n_legal", "abs_eval_before",
                "eval_before", "material_balance", "npm_total", "in_check",
                "phase_middlegame", "phase_endgame"]


def mistake_classifier(data_dir, out, max_rows=2_000_000):
    m = pd.read_parquet(os.path.join(data_dir, "moves"))
    m = m[m.ply >= C.OPENING_PLIES]
    m["elo_diff"] = m.player_elo.astype(np.float32) - m.opp_elo
    m["tc_rapid"] = (m.tc_cat == "rapid").astype(np.float32)
    m["abs_eval_before"] = m.eval_before.abs()
    m["phase_middlegame"] = (m.phase == "middlegame").astype(np.float32)
    m["phase_endgame"] = (m.phase == "endgame").astype(np.float32)
    m["in_check"] = m.in_check.astype(np.float32)
    m["split"] = m.player.map({p: C.split_of(p) for p in m.player.unique()})
    parts = {}
    for s in ("train", "val", "test"):
        d = m[m.split == s]
        cap = max_rows if s == "train" else max_rows // 4
        if len(d) > cap:
            d = d.sample(cap, random_state=SEED)
        parts[s] = (d[CLF_FEATURES].to_numpy(np.float32), d.is_mistake.to_numpy(np.int8), d)
    (Xtr, ytr, _), (Xva, yva, _), (Xte, yte, dte) = parts["train"], parts["val"], parts["test"]
    pos = ytr.mean()
    models = {
        "Majority baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": make_pipeline(StandardScaler(),
                                             LogisticRegression(max_iter=2000, class_weight="balanced")),
        "XGBoost": XGBClassifier(n_estimators=2000, learning_rate=0.05, max_depth=6,
                                 subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
                                 scale_pos_weight=(1 - pos) / max(pos, 1e-6),
                                 early_stopping_rounds=50, eval_metric="auc",
                                 n_jobs=-1, random_state=SEED),
    }
    res, cms = {}, {}
    for name, mdl in models.items():
        if name == "XGBoost":
            mdl.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        else:
            mdl.fit(Xtr, ytr)
        pva = mdl.predict_proba(Xva)[:, 1]
        pte = mdl.predict_proba(Xte)[:, 1]
        # decision threshold chosen on validation to maximize F1
        if name == "Majority baseline":
            thr = 0.5
        else:
            grid = np.linspace(0.05, 0.95, 91)
            thr = float(grid[np.argmax([f1_score(yva, pva >= t, zero_division=0) for t in grid])])
        yhat = (pte >= thr).astype(int)
        res[name] = dict(threshold=round(thr, 2),
                         accuracy=round(accuracy_score(yte, yhat), 3),
                         precision=round(precision_score(yte, yhat, zero_division=0), 3),
                         recall=round(recall_score(yte, yhat, zero_division=0), 3),
                         F1=round(f1_score(yte, yhat, zero_division=0), 3),
                         AUC=round(roc_auc_score(yte, pte), 3) if name != "Majority baseline" else 0.5)
        cms[name] = confusion_matrix(yte, yhat).tolist()
        print(f"  [mistake] {name:20s} {res[name]}")

    # SHAP (TreeSHAP via XGBoost's pred_contribs) on a test sample
    xgb = models["XGBoost"]
    import xgboost as xgbm
    n = min(20_000, len(Xte))
    contrib = xgb.get_booster().predict(xgbm.DMatrix(Xte[:n], feature_names=CLF_FEATURES),
                                        pred_contribs=True)[:, :-1]
    shap_imp = pd.Series(np.abs(contrib).mean(0), index=CLF_FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.barh(shap_imp.index, shap_imp.values, 0.6, color=BLUE)
    ax.set(title="What drives mistakes? (mean |SHAP|, XGBoost)",
           xlabel="Mean absolute contribution to log-odds of a mistake")
    ax.grid(axis="y", visible=False)
    save(fig, out, "fig8_mistake_shap.png")
    # dependence of SHAP on clock remaining
    fi = CLF_FEATURES.index("frac_remaining")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.scatter(Xte[:n, fi] * 100, contrib[:, fi], s=4, alpha=0.25, color=BLUE, linewidths=0)
    ax.axvline(C.PRESSURE_FRAC * 100, color=INK2, linestyle="--", linewidth=1)
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set(title="Effect of clock remaining on mistake risk (SHAP)", xlim=(0, 105),
           xlabel="Clock remaining before the move (% of starting time)",
           ylabel="SHAP value (log-odds)")
    save(fig, out, "fig9_shap_clock_dependence.png")
    cm = np.array(cms["XGBoost"])
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(cm, cmap="Blues")
    ax.grid(False)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center",
                color="white" if v > cm.max() / 2 else "#0b0b0b")
    ax.set_xticks([0, 1], ["Not mistake", "Mistake"])
    ax.set_yticks([0, 1], ["Not mistake", "Mistake"])
    ax.set(title="XGBoost confusion matrix (test)", xlabel="Predicted", ylabel="Actual")
    save(fig, out, "fig10_confusion_matrix.png")
    sizes = {s: int(len(parts[s][1])) for s in parts}
    return res, cms, shap_imp.sort_values(ascending=False).round(4).to_dict(), sizes, float(pos)


# ---------------------------------------------------------------- orchestration
def run(data_dir):
    out = os.path.join(data_dir, "figures")
    os.makedirs(out, exist_ok=True)
    w = pd.read_parquet(os.path.join(data_dir, "windows.parquet"))
    pairs = pd.read_parquet(os.path.join(data_dir, "pairs.parquet"))
    print("Task A: rating estimator")
    rres, fitted, best, rsizes = rating_models(w)
    print(f"  selected by validation MAE: {best}")
    # model comparison figure
    names = list(rres)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    vals = [rres[n]["test"]["MAE"] for n in names]
    ax.barh(names[::-1], vals[::-1], 0.55, color=[RED if n == best else BLUE for n in names[::-1]])
    for i, v in enumerate(vals[::-1]):
        ax.text(v, i, f"  {v:.0f}", va="center", color=INK2, fontsize=9)
    ax.set(title="Rating estimator error on held-out players", xlabel="Test MAE (rating points)")
    ax.grid(axis="y", visible=False)
    save(fig, out, "fig11_rating_model_mae.png")
    if best == "XGBoost":
        imp = pd.Series(fitted[best].feature_importances_, index=FEATURES).sort_values(ascending=False)
        rating_importance = imp.head(10).round(4).to_dict()
    else:
        rating_importance = {}

    print("Task B: pressure penalty")
    slope = response_slope(w, fitted[best])
    print(f"  estimator response slope on validation: {slope:.3f}")
    pen, pdf = pressure_penalty(pairs, fitted[best], out, slope=slope)
    pdf.to_parquet(os.path.join(data_dir, "penalty_test_pairs.parquet"), index=False)
    print(f"  {pen.get('overall')}")

    print("Task C: mistake classifier")
    cres, cms, shap_imp, csizes, pos = mistake_classifier(data_dir, out)

    metrics = dict(rating_models=rres, rating_selected=best, rating_rows=rsizes,
                   rating_top_features=rating_importance, pressure_penalty=pen,
                   mistake_models=cres, mistake_confusion=cms, mistake_rows=csizes,
                   mistake_positive_rate=round(pos, 4), mistake_shap=shap_imp)
    with open(os.path.join(data_dir, "results.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    write_summary(data_dir, metrics)
    return metrics


def write_summary(data_dir, r):
    L = ["# Baseline results", "",
         "## A. Rating estimator (regression, held-out players)", "",
         f"Rows (windows): train {r['rating_rows']['train']:,} / val {r['rating_rows']['val']:,} "
         f"/ test {r['rating_rows']['test']:,}. Selected by validation MAE: **{r['rating_selected']}**.", "",
         "| Model | Val MAE | Test MAE | Test RMSE | Test R² |", "|---|---|---|---|---|"]
    for n, v in r["rating_models"].items():
        L.append(f"| {n} | {v['val']['MAE']} | {v['test']['MAE']} | {v['test']['RMSE']} | {v['test']['R2']} |")
    if r["rating_top_features"]:
        L += ["", "Top XGBoost features: " + ", ".join(f"`{k}`" for k in list(r["rating_top_features"])[:6])]
    pen = r["pressure_penalty"]
    L += ["", "## B. Preliminary pressure penalty (test players)", ""]
    if pen.get("n_pairs"):
        o = pen["overall"]
        L += [f"Pairs: **{o['n']:,}**. Mean penalty **{o['mean']:+.0f}** rating points "
              f"(95% CI {o['ci95'][0]:+.0f} to {o['ci95'][1]:+.0f}; median {o['median']:+.0f}). "
              f"Mean centipawn loss {o['mean_cp_before']} before pressure vs {o['mean_cp_under']} under pressure.", "",
              f"The estimator's response slope on validation is {pen['response_slope']}: a true drop of "
              f"100 points moves its estimate by about {100 * pen['response_slope']:.0f}. Dividing by the slope "
              f"gives a corrected penalty of **{o['mean_corrected']:+.0f}** points (assumes a linear response).", "",
              "| Group | Pairs | Mean penalty | 95% CI | Corrected |", "|---|---|---|---|---|"]
        for grp in ("by_band", "by_tc"):
            for k, v in pen[grp].items():
                L.append(f"| {k} | {v['n']:,} | {v['mean']:+.0f} | {v['ci95'][0]:+.0f} to {v['ci95'][1]:+.0f} | {v['mean_corrected']:+.0f} |")
    else:
        L.append("No test-set pressure pairs.")
    L += ["", "## C. Mistake classifier (per move, test players)", "",
          f"Positive rate (moves losing >= {C.MISTAKE_CP} cp, after move 10): {r['mistake_positive_rate']:.1%}. "
          "Thresholds chosen on validation to maximize F1.", "",
          "| Model | Accuracy | Precision | Recall | F1 | AUC |", "|---|---|---|---|---|---|"]
    for n, v in r["mistake_models"].items():
        L.append(f"| {n} | {v['accuracy']} | {v['precision']} | {v['recall']} | {v['F1']} | {v['AUC']} |")
    L += ["", "Top SHAP features: " + ", ".join(f"`{k}`" for k in list(r["mistake_shap"])[:6]), ""]
    with open(os.path.join(data_dir, "results_summary.md"), "w") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    run(ap.parse_args().data)
