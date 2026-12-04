"""Step 6: final experiments (the Oct 28 - Nov 24 plan).

Runs on the data that run_pipeline.py already saved (moves/, windows.parquet,
scan_stats.json). Nothing is downloaded again.

  E1  Rating estimator v2: drop the time-control shortcut and a redundant feature,
      balance blitz/rapid within each rating band, tune XGBoost, add LightGBM and an MLP,
      and select the final model on validation MAE.
  E2  Calibration: binned calibration curve, and a known-difference check that the
      slope correction (delta / b) recovers true rating gaps between real players.
  E3  Final pressure penalty with a player-level (cluster) bootstrap, a placebo test on
      two adjacent normal-time windows, a difference-in-differences estimate,
      a position-adjusted estimate, alternative pressure thresholds, and a reweighting
      for which games carry engine evaluations.
  E4  When pressure starts to hurt: adjusted odds of a mistake by clock remaining,
      controlling for phase, move number, rating, time control and position, plus a
      breakpoint fit, in % of starting time and in seconds.
  E5  Mistake classifier robustness: clock ablation and the win-probability label.

Outputs: final_results.json, final_summary.md, figures/fig14-fig20.
"""
import argparse
import warnings
warnings.filterwarnings("ignore")
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from . import common as C
from .eda import BLUE, RED, INK2, WIDE_BANDS, plt, save
from .features import FEATURES, aggregate, load_moves
from .models import CLF_FEATURES, SEED, reg_metrics

# E1: the time-control indicator is a sample-composition shortcut (r = -0.18 with rating),
# and cp_max duplicates cp_std (Spearman 0.99).
FEATURES_V2 = [f for f in FEATURES if f not in ("tc_rapid", "cp_max")]
LIGHT = "#f0efec"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ================================================================== E1: rating estimator v2
def balance_weights(df):
    """Weights that give blitz and rapid equal total weight inside every rating band,
    so rating is no longer predictable from the time-control mix of the sample."""
    cnt = df.groupby(["band", "tc_cat"], observed=True).size()
    n_tc = df.groupby("band", observed=True).tc_cat.nunique()
    target = df.groupby("band", observed=True).size() / n_tc
    key = pd.MultiIndex.from_arrays([df.band, df.tc_cat.astype(str)])
    cnt.index = pd.MultiIndex.from_arrays([cnt.index.get_level_values(0), cnt.index.get_level_values(1).astype(str)])
    w = pd.Series(target.reindex(df.band).to_numpy() / cnt.reindex(key).to_numpy(), index=df.index)
    return (w / w.mean()).to_numpy(np.float32)


def tune_xgb(Xtr, ytr, wtr, Xva, yva, n_trials=8, sub=150_000):
    rng = np.random.default_rng(SEED)
    if len(Xtr) > sub:
        i = rng.choice(len(Xtr), sub, replace=False)
        Xs, ys, ws = Xtr[i], ytr[i], wtr[i]
    else:
        Xs, ys, ws = Xtr, ytr, wtr
    space = dict(max_depth=[4, 5, 6, 7, 8], min_child_weight=[5, 20, 50, 100],
                 subsample=[0.6, 0.8, 1.0], colsample_bytree=[0.5, 0.7, 0.9],
                 reg_lambda=[0.5, 1, 5, 10], gamma=[0, 1, 5])
    trials = []
    for t in range(n_trials):
        p = {k: v[rng.integers(len(v))] for k, v in space.items()}
        m = XGBRegressor(n_estimators=1500, learning_rate=0.1, tree_method="hist",
                         early_stopping_rounds=40, eval_metric="mae", n_jobs=-1,
                         random_state=SEED, **p)
        m.fit(Xs, ys, sample_weight=ws, eval_set=[(Xva, yva)], verbose=False)
        mae = mean_absolute_error(yva, m.predict(Xva))
        trials.append(dict(params={k: (float(v) if isinstance(v, (np.floating, float)) else int(v))
                                   for k, v in p.items()},
                           val_MAE=round(mae, 1), rounds=int(m.best_iteration + 1)))
        log(f"  tune {t + 1}/{n_trials}: val MAE {mae:.1f}  {trials[-1]['params']}")
    best = min(trials, key=lambda d: d["val_MAE"])
    return best, trials


def rating_models_v2(w, max_train=400_000):
    tr, va, te = (w[w.split == s] for s in ("train", "val", "test"))
    if len(tr) > max_train:
        tr = tr.sample(max_train, random_state=SEED)
    wtr = balance_weights(tr)
    X = {s: d[FEATURES_V2].to_numpy(np.float32) for s, d in (("tr", tr), ("va", va), ("te", te))}
    y = {s: d.player_elo.to_numpy(np.float32) for s, d in (("tr", tr), ("va", va), ("te", te))}

    log("E1: tuning XGBoost (random search on a 150k subsample)")
    best_p, trials = tune_xgb(X["tr"], y["tr"], wtr, X["va"], y["va"])
    import lightgbm as lgb
    models = {
        "Mean baseline": DummyRegressor(strategy="mean"),
        "Linear regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=20, max_features=0.5,
                                               n_jobs=-1, random_state=SEED),
        "XGBoost (tuned)": XGBRegressor(n_estimators=4000, learning_rate=0.03, tree_method="hist",
                                        early_stopping_rounds=80, eval_metric="mae", n_jobs=-1,
                                        random_state=SEED, **best_p["params"]),
        "LightGBM": lgb.LGBMRegressor(n_estimators=4000, learning_rate=0.03, num_leaves=63,
                                      min_child_samples=50, subsample=0.8, subsample_freq=1,
                                      colsample_bytree=0.8, objective="l1", random_state=SEED,
                                      n_jobs=-1, verbose=-1),
        "MLP (64-32)": make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(64, 32), alpha=1e-3, batch_size=512, learning_rate_init=1e-3,
            max_iter=60, early_stopping=True, validation_fraction=0.1, n_iter_no_change=6,
            random_state=SEED)),
    }
    res, fitted = {}, {}
    ymu, ysd = float(y["tr"].mean()), float(y["tr"].std())
    for name, mdl in models.items():
        t0 = time.time()
        if name.startswith("XGBoost"):
            mdl.fit(X["tr"], y["tr"], sample_weight=wtr, eval_set=[(X["va"], y["va"])], verbose=False)
        elif name == "LightGBM":
            mdl.fit(X["tr"], y["tr"], sample_weight=wtr, eval_set=[(X["va"], y["va"])],
                    callbacks=[lgb.early_stopping(80, verbose=False)])
        elif name.startswith("MLP"):
            # MLP trains on a standardized target; sample weights are not supported, so it
            # is trained on a band x time-control balanced resample instead.
            p = wtr / wtr.sum()
            i = np.random.default_rng(SEED).choice(len(X["tr"]), len(X["tr"]), replace=True, p=p)
            mdl.fit(X["tr"][i], (y["tr"][i] - ymu) / ysd)
        elif name == "Linear regression":
            mdl.fit(X["tr"], y["tr"], linearregression__sample_weight=wtr)
        else:
            mdl.fit(X["tr"], y["tr"], sample_weight=wtr)
        if name.startswith("MLP"):
            pred = lambda Z, m=mdl: m.predict(Z) * ysd + ymu
        else:
            pred = mdl.predict
        res[name] = dict(val=reg_metrics(y["va"], pred(X["va"])), test=reg_metrics(y["te"], pred(X["te"])),
                         train_seconds=round(time.time() - t0, 1))
        fitted[name] = pred
        log(f"  [rating v2] {name:18s} val {res[name]['val']}  test {res[name]['test']}")
    best = min((n for n in res if n != "Mean baseline"), key=lambda n: res[n]["val"]["MAE"])
    imp = {}
    if best.startswith("XGBoost") or best == "LightGBM":
        fi = models[best].feature_importances_
        imp = pd.Series(fi / fi.sum(), index=FEATURES_V2).sort_values(ascending=False).head(8).round(4).to_dict()
    return dict(models=res, selected=best, tuning=dict(best=best_p, trials=trials),
                top_features=imp, features=FEATURES_V2,
                rows=dict(train=len(tr), val=len(va), test=len(te))), fitted[best], va, te


# ================================================================== E2: calibration
def calibration(model, va, te, out):
    pv = model(va[FEATURES_V2].to_numpy(np.float32))
    yv = va.player_elo.to_numpy(np.float64)
    b, a = np.polyfit(yv, pv, 1)
    bins = np.arange(C.RATING_MIN, C.RATING_MAX + 1, 100)
    idx = np.digitize(yv, bins) - 1
    cal = pd.DataFrame({"true": yv, "pred": pv, "bin": idx}).groupby("bin").agg(
        true=("true", "mean"), pred=("pred", "mean"), n=("pred", "size"))
    cal = cal[cal.n >= 50]
    # linearity: max deviation of binned means from the fitted line
    dev = float(np.max(np.abs(cal.pred - (a + b * cal.true))))

    # known-difference check: pairs of test windows from different players (same time
    # control); does (estimate gap)/b recover the true rating gap on average?
    rng = np.random.default_rng(SEED)
    pt = model(te[FEATURES_V2].to_numpy(np.float32))
    yt = te.player_elo.to_numpy(np.float64)
    tcs = te.tc_cat.to_numpy()
    rows = []
    for tc in np.unique(tcs):
        ii = np.flatnonzero(tcs == tc)
        n = min(200_000, len(ii) * 2)
        i1, i2 = rng.choice(ii, n), rng.choice(ii, n)
        keep = te.player.to_numpy()[i1] != te.player.to_numpy()[i2]
        rows.append(np.c_[yt[i1] - yt[i2], pt[i1] - pt[i2]][keep])
    kd = np.vstack(rows)
    D, E = kd[:, 0], kd[:, 1]
    b_pairs = float(np.polyfit(D, E, 1)[0])
    gb = pd.cut(D, [-1700, -600, -300, -150, -50, 50, 150, 300, 600, 1700])
    kdt = pd.DataFrame({"D": D, "E": E, "Ecorr": E / b, "g": gb}).groupby("g", observed=True).agg(
        true_gap=("D", "mean"), est_gap=("E", "mean"), corrected=("Ecorr", "mean"), n=("D", "size"))
    kdt["corr_error"] = kdt.corrected - kdt.true_gap

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    ax.plot([C.RATING_MIN, C.RATING_MAX], [C.RATING_MIN, C.RATING_MAX], color=INK2, lw=1, ls="--", label="Perfect")
    ax.plot(cal.true, cal.pred, color=BLUE, lw=2, marker="o", ms=4, label="Binned estimates")
    xs = np.array([C.RATING_MIN, C.RATING_MAX])
    ax.plot(xs, a + b * xs, color=RED, lw=1.5, label=f"Linear fit, slope {b:.2f}")
    ax.set(xlabel="True rating", ylabel="Mean estimated rating", title="Calibration (validation)")
    ax.legend(loc="upper left")
    ax = axes[1]
    ax.plot(kdt.true_gap, kdt.true_gap, color=INK2, lw=1, ls="--", label="Perfect")
    ax.plot(kdt.true_gap, kdt.est_gap, color=BLUE, lw=2, marker="o", ms=4, label="Raw estimate gap")
    ax.plot(kdt.true_gap, kdt.corrected, color=RED, lw=2, marker="s", ms=4, label="Corrected (gap / b)")
    ax.set(xlabel="True rating gap between two players", ylabel="Estimated gap",
           title="Known-difference check (test)")
    ax.legend(loc="upper left")
    save(fig, out, "fig14_calibration.png")
    return dict(slope_b=round(float(b), 3), intercept=round(float(a), 1),
                max_bin_deviation=round(dev, 1), known_diff_slope=round(b_pairs, 3),
                known_diff_pairs=int(len(D)),
                known_diff_table=[dict(true_gap=round(r.true_gap), est_gap=round(r.est_gap),
                                       corrected=round(r.corrected), error=round(r.corr_error), n=int(r.n))
                                  for r in kdt.itertuples()]), float(b)


# ================================================================== E3: penalty
def build_triplets(m, frac):
    """For each player-game whose clock drops below `frac` of base time: three windows of
    k moves each: `early` and `pre` (adjacent normal-time windows after the opening) and
    `pres` (the first k moves under pressure). Also returns the plain pair windows (no
    placebo requirement), matching features.build when frac = 0.10."""
    n = len(m)
    keys = (m.game_id.astype(str) + "|" + m.color.astype(str)).to_numpy()
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    ends = np.r_[starts[1:], n]
    press = (m.frac_remaining.to_numpy() < frac)
    ply = m.ply.to_numpy()
    wid_pair = np.full(n, -1, np.int64)
    wid_trip = np.full(n, -1, np.int64)
    pairs, trips = [], []
    wp = wt = 0
    for s, e in zip(starts, ends):
        p = press[s:e]
        if not p.any():
            continue
        idx = np.arange(s, e)
        onset = int(np.argmax(p))
        pres = idx[p]
        pre = idx[:onset][(~p[:onset]) & (ply[s:s + onset] >= C.OPENING_PLIES)]
        k = min(len(pres), len(pre), C.WIN_MAX)
        if k >= C.WIN_MIN:
            wid_pair[pre[-k:]] = wp
            wid_pair[pres[:k]] = wp + 1
            pairs.append((wp, wp + 1))
            wp += 2
        k3 = min(len(pres), len(pre) // 2, C.WIN_MAX)
        if k3 >= C.WIN_MIN:
            wid_trip[pre[-2 * k3:-k3]] = wt
            wid_trip[pre[-k3:]] = wt + 1
            wid_trip[pres[:k3]] = wt + 2
            trips.append((wt, wt + 1, wt + 2))
            wt += 3

    def assemble(wid, groups, names):
        if not groups:
            return pd.DataFrame()
        agg = aggregate(m, wid).set_index("win")
        g = pd.DataFrame(groups, columns=names)
        parts = [agg.loc[g[c]].reset_index(drop=True).add_prefix(c.replace("win", "")) for c in names]
        df = pd.concat(parts, axis=1)
        first = names[0].replace("win", "")
        for c in ["game_id", "color", "player", "player_elo", "opp_elo", "tc_cat", "band", "split"]:
            df[c] = df[first + c]
        return df

    return (assemble(wid_pair, pairs, ["pre_win", "pres_win"]),
            assemble(wid_trip, trips, ["early_win", "pre_win", "pres_win"]))


def score(df, model, prefix):
    return model(df[[prefix + f for f in FEATURES_V2]].to_numpy(np.float32))


def cluster_boot(values, clusters, n_boot=2000, seed=SEED, stat=np.mean):
    """Bootstrap CI resampling players (clusters), not individual pairs."""
    v = np.asarray(values, float)
    cl = pd.factorize(np.asarray(clusters))[0]
    k = cl.max() + 1
    sums = np.bincount(cl, weights=v, minlength=k)
    cnts = np.bincount(cl, minlength=k).astype(float)
    rng = np.random.default_rng(seed)
    reps = np.empty(n_boot)
    for b in range(n_boot):
        draw = np.bincount(rng.integers(0, k, k), minlength=k)
        reps[b] = (draw * sums).sum() / (draw * cnts).sum()
    return float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5)), reps


def summarize(delta, players, slope):
    lo, hi, _ = cluster_boot(delta, players)
    return dict(n=int(len(delta)), players=int(pd.Series(players).nunique()),
                mean=round(float(np.mean(delta)), 1), ci95=[round(lo, 1), round(hi, 1)],
                corrected=round(float(np.mean(delta)) / slope, 1))


def band_of_wide(r):
    for lo, hi in WIDE_BANDS:
        if lo <= r < hi:
            return f"{lo}-{hi - 1}"
    return None


def penalty_final(m, model, slope, data_dir, out):
    res = {}
    log("E3: building pressure pairs and placebo triplets (10% threshold)")
    pairs, trips = build_triplets(m, C.PRESSURE_FRAC)
    tp = pairs[pairs.split == "test"].copy()
    tp["delta"] = score(tp, model, "pres_") - score(tp, model, "pre_")
    tp["wband"] = tp.player_elo.map(band_of_wide)
    res["main"] = summarize(tp.delta, tp.player, slope)
    res["by_band"] = {b: summarize(d.delta, d.player, slope)
                      for b, d in sorted(tp.groupby("wband"), key=lambda kv: int(kv[0].split("-")[0]))}
    res["by_tc"] = {t: summarize(d.delta, d.player, slope) for t, d in tp.groupby("tc_cat", observed=True)}

    # difference between the highest and lowest bands (player bootstrap)
    hi_d = tp[tp.wband == "2000-2399"]
    lo_d = tp[tp.wband == "800-1199"]
    if len(hi_d) and len(lo_d):
        _, _, rh = cluster_boot(hi_d.delta, hi_d.player, seed=1)
        _, _, rl = cluster_boot(lo_d.delta, lo_d.player, seed=2)
        diff = rh - rl
        res["band_gap_2000_vs_800"] = dict(mean=round(float(hi_d.delta.mean() - lo_d.delta.mean()), 1),
                                           ci95=[round(float(np.percentile(diff, 2.5)), 1),
                                                 round(float(np.percentile(diff, 97.5)), 1)])
    b_d, r_d = tp[tp.tc_cat == "blitz"], tp[tp.tc_cat == "rapid"]
    if len(b_d) and len(r_d):
        _, _, rb = cluster_boot(b_d.delta, b_d.player, seed=3)
        _, _, rr = cluster_boot(r_d.delta, r_d.player, seed=4)
        diff = rb - rr
        res["tc_gap_blitz_vs_rapid"] = dict(mean=round(float(b_d.delta.mean() - r_d.delta.mean()), 1),
                                            ci95=[round(float(np.percentile(diff, 2.5)), 1),
                                                  round(float(np.percentile(diff, 97.5)), 1)])

    # position-adjusted penalty: regress delta on the change in position type between the
    # two windows; the intercept is the penalty at "no change in position type".
    cov = ["phase_endgame", "abs_eval_mean", "legal_mean", "npm_mean", "critical_frac"]
    Z = np.column_stack([tp["pres_" + c] - tp["pre_" + c] for c in cov])
    Zs = (Z - Z.mean(0)) / np.where(Z.std(0) > 0, Z.std(0), 1)
    A = np.c_[np.ones(len(tp)), Zs]
    raw_beta = np.linalg.lstsq(A, tp.delta.to_numpy(), rcond=None)[0]
    # intercept at zero (not mean) change -> shift by mean change
    A0 = np.c_[np.ones(len(tp)), Z]
    beta0 = np.linalg.lstsq(A0, tp.delta.to_numpy(), rcond=None)[0]
    rng = np.random.default_rng(SEED)
    plist = tp.player.to_numpy()
    uniq = pd.unique(plist)
    byp = pd.Series(np.arange(len(tp))).groupby(plist).apply(np.array)
    reps = []
    for _ in range(500):
        sel = np.concatenate(byp.loc[rng.choice(uniq, len(uniq))].to_numpy())
        reps.append(np.linalg.lstsq(A0[sel], tp.delta.to_numpy()[sel], rcond=None)[0][0])
    res["position_adjusted"] = dict(mean=round(float(beta0[0]), 1),
                                    ci95=[round(float(np.percentile(reps, 2.5)), 1),
                                          round(float(np.percentile(reps, 97.5)), 1)],
                                    corrected=round(float(beta0[0]) / slope, 1),
                                    covariates=cov,
                                    mean_change={c: round(float(Z[:, i].mean()), 3) for i, c in enumerate(cov)})

    # placebo + difference-in-differences on the same games
    tt = trips[trips.split == "test"].copy()
    if len(tt):
        s_e, s_p, s_u = score(tt, model, "early_"), score(tt, model, "pre_"), score(tt, model, "pres_")
        tt["placebo"] = s_p - s_e
        tt["pressure"] = s_u - s_p
        tt["did"] = tt.pressure - tt.placebo
        res["placebo"] = dict(placebo=summarize(tt.placebo, tt.player, slope),
                              pressure_same_games=summarize(tt.pressure, tt.player, slope),
                              did=summarize(tt.did, tt.player, slope))

    # alternative thresholds
    res["thresholds"] = {}
    for f in (0.05, 0.15, 0.20):
        log(f"E3: pairs at the {f:.0%} threshold")
        pf, _ = build_triplets(m, f)
        pf = pf[pf.split == "test"]
        if len(pf):
            d = score(pf, model, "pres_") - score(pf, model, "pre_")
            res["thresholds"][f"{int(f * 100)}%"] = summarize(d, pf.player, slope)
    res["thresholds"]["10%"] = res["main"]

    # selection reweighting: weight pairs by 1 / (share of eligible games with evals)
    sp = os.path.join(data_dir, "scan_stats.json")
    if os.path.exists(sp):
        st = json.load(open(sp))["per_band"]
        share = {int(k.split("-")[0]): v["analyzed"] / max(v["eligible"], 1) for k, v in st.items()}
        wts = tp.player_elo.map(lambda r: 1.0 / max(share.get(C.band_of(r), np.nan), 1e-6)).to_numpy()
        wm = float(np.sum(wts * tp.delta) / np.sum(wts))
        res["reweighted"] = dict(mean=round(wm, 1), corrected=round(wm / slope, 1),
                                 analyzed_share_by_band={str(k): round(v, 4) for k, v in share.items()})

    # player-disjointness audit
    w = pd.read_parquet(os.path.join(data_dir, "windows.parquet"), columns=["player", "split"])
    multi = int((w.groupby("player").split.nunique() > 1).sum())
    res["audit"] = dict(players_in_more_than_one_split=multi, windows_checked=int(len(w)),
                        test_pairs_with_train_player=int(tp.player.isin(set(w.player[w.split == "train"])).sum()))

    # figures
    labels = list(res["by_band"])
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    x = np.arange(len(labels))
    means = [res["by_band"][k]["mean"] for k in labels]
    err = np.array([[res["by_band"][k]["mean"] - res["by_band"][k]["ci95"][0],
                     res["by_band"][k]["ci95"][1] - res["by_band"][k]["mean"]] for k in labels]).T
    ax.bar(x, means, 0.55, color=RED)
    ax.errorbar(x, means, yerr=err, fmt="none", ecolor=INK2, capsize=4, lw=1)
    for i, v in enumerate(means):
        ax.text(i - 0.15, v / 2, f"{v:+.0f}", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(x, [f"{k}\n(n={res['by_band'][k]['n']:,})" for k in labels])
    ax.set(xlabel="Player rating band", ylabel="Change in estimated rating\n(under pressure - before)")
    save(fig, out, "fig15_final_penalty_by_band.png")

    if "placebo" in res:
        P = res["placebo"]
        items = [("Placebo\n(normal vs. normal)", P["placebo"]), ("Pressure\n(same games)", P["pressure_same_games"]),
                 ("Difference-in-\ndifferences", P["did"]), ("Position-\nadjusted", res["position_adjusted"]),
                 ("Main estimate\n(all pairs)", res["main"])]
        fig, ax = plt.subplots(figsize=(8, 3.8))
        for i, (lab, d) in enumerate(items):
            col = BLUE if i == 0 else RED
            ax.errorbar(i, d["mean"], yerr=[[d["mean"] - d["ci95"][0]], [d["ci95"][1] - d["mean"]]],
                        fmt="o", color=col, ms=8, capsize=5, lw=1.5)
            ax.text(i + 0.12, d["mean"], f"{d['mean']:+.0f}", va="center", fontsize=9, color=INK2)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xticks(range(len(items)), [l for l, _ in items])
        ax.set_xlim(-0.5, len(items) - 0.3)
        ax.set(ylabel="Change in estimated rating (points)")
        save(fig, out, "fig16_placebo_and_robustness.png")

    th = res["thresholds"]
    ks = sorted(th, key=lambda s: int(s[:-1]))
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    xv = [int(k[:-1]) for k in ks]
    mv = [th[k]["mean"] for k in ks]
    lo = [th[k]["mean"] - th[k]["ci95"][0] for k in ks]
    hi = [th[k]["ci95"][1] - th[k]["mean"] for k in ks]
    ax.errorbar(xv, mv, yerr=[lo, hi], color=RED, marker="o", ms=6, capsize=4, lw=2)
    for xx, k in zip(xv, ks):
        ax.text(xx, th[k]["ci95"][0] - 4, f"n={th[k]['n']:,}", ha="center", va="top", fontsize=8, color=INK2)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(xv, [f"<{v}%" for v in xv])
    ax.set(xlabel="Time-pressure threshold (% of starting time left)", ylabel="Mean penalty (points)")
    save(fig, out, "fig17_threshold_sensitivity.png")
    return res


# ================================================================== E4: when does pressure hurt
FRAC_EDGES = [0, .025, .05, .075, .10, .15, .20, .30, .50, 1.01]
SEC_EDGES = [0, 10, 20, 30, 45, 60, 90, 120, 180, 1e9]


def adjusted_odds(m, out, max_rows=2_000_000):
    import statsmodels.api as sm
    d = m[m.ply >= C.OPENING_PLIES]
    if len(d) > max_rows:
        d = d.sample(max_rows, random_state=SEED)
    d = d.assign(
        fbin=pd.cut(d.frac_remaining.clip(0, 1), FRAC_EDGES, right=False, labels=False),
        sbin=pd.cut(d.clk_before, SEC_EDGES, right=False, labels=False),
        plyb=pd.cut(d.ply, [0, 40, 60, 80, 100, 1000], right=False, labels=False),
        evb=pd.cut(d.eval_before.abs(), [0, 50, 150, 300, 600, 2000], right=False, labels=False),
        bandc=d.player_elo.map(C.band_of),
    )
    out_res = {}
    for var, edges, ref, unit in (("fbin", FRAC_EDGES, len(FRAC_EDGES) - 2, "pct"),
                                  ("sbin", SEC_EDGES, len(SEC_EDGES) - 2, "sec")):
        X = pd.get_dummies(d[[var, "plyb", "evb", "bandc"]].astype("category"), drop_first=False)
        X = X.drop(columns=[f"{var}_{ref}", "plyb_0", "evb_0", f"bandc_{C.BANDS[0]}"], errors="ignore")
        X["endgame"] = (d.phase == "endgame").astype(float).to_numpy()
        X["rapid"] = (d.tc_cat == "rapid").astype(float).to_numpy()
        X = sm.add_constant(X.astype(float))
        fit = sm.Logit(d.is_mistake.astype(float).to_numpy(), X).fit(disp=0, maxiter=200)
        ci = fit.conf_int()
        rows = []
        for b in range(len(edges) - 1):
            col = f"{var}_{b}"
            lo_, hi_ = edges[b], edges[b + 1]
            raw = float(d.loc[d[var] == b, "is_mistake"].mean()) if (d[var] == b).any() else np.nan
            nb = int((d[var] == b).sum())
            if col in fit.params:
                rows.append(dict(lo=lo_, hi=hi_, OR=float(np.exp(fit.params[col])),
                                 lo95=float(np.exp(ci.loc[col, 0])), hi95=float(np.exp(ci.loc[col, 1])),
                                 raw_rate=raw, n=nb))
            else:
                rows.append(dict(lo=lo_, hi=hi_, OR=1.0, lo95=1.0, hi95=1.0, raw_rate=raw, n=nb))
        tab = pd.DataFrame(rows)
        # breakpoint: the upper clock edge of the highest bin whose adjusted odds are
        # clearly elevated (lower 95% bound above 1.10, i.e. at least ~10% higher odds)
        hot = tab[tab.lo95 > 1.10]
        bp = float(hot.hi.max()) if len(hot) else None
        if bp is not None and unit == "pct":
            bp = min(bp, 1.0)
        out_res[unit] = dict(table=[{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
                                    for r in tab.to_dict("records")],
                             breakpoint=bp, n_moves=int(len(d)))
    # figure: two panels
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, unit, lab in ((axes[0], "pct", "Clock remaining (% of starting time)"),
                          (axes[1], "sec", "Clock remaining (seconds)")):
        t = pd.DataFrame(out_res[unit]["table"])
        names = [f"{t.lo[i] * 100:g}-{min(t.hi[i], 1) * 100:g}" if unit == "pct"
                 else (f"{t.lo[i]:g}-{t.hi[i]:g}" if t.hi[i] < 1e8 else f"{t.lo[i]:g}+") for i in range(len(t))]
        x = np.arange(len(t))
        ax.errorbar(x, t.OR, yerr=[t.OR - t.lo95, t.hi95 - t.OR], fmt="o-", color=RED, ms=5, capsize=3, lw=1.8)
        ax.axhline(1, color=INK2, lw=1, ls="--")
        bp = out_res[unit]["breakpoint"]
        if bp is not None:
            j = int(np.argmin(np.abs(t.hi.clip(upper=1.0 if unit == "pct" else 1e9).to_numpy() - bp)))
            ax.axvline(j + 0.5, color=BLUE, lw=1.2, ls=":")
            ax.text(j + 0.55, ax.get_ylim()[1], f" odds clearly up\n below {bp * 100:g}%" if unit == "pct"
                    else f" odds clearly up\n below {bp:g} s", va="top", fontsize=8, color=BLUE)
        ax.set_xticks(x, names, rotation=45, ha="right", fontsize=8)
        ax.set(xlabel=lab, ylabel="Adjusted odds ratio of a mistake")
    save(fig, out, "fig18_adjusted_odds_by_clock.png")
    return out_res


# ================================================================== E5: classifier robustness
def classifier_robustness(m, out, max_rows=1_000_000):
    d = m[m.ply >= C.OPENING_PLIES].copy()
    d["elo_diff"] = d.player_elo.astype(np.float32) - d.opp_elo
    d["tc_rapid"] = (d.tc_cat == "rapid").astype(np.float32)
    d["abs_eval_before"] = d.eval_before.abs()
    d["phase_middlegame"] = (d.phase == "middlegame").astype(np.float32)
    d["phase_endgame"] = (d.phase == "endgame").astype(np.float32)
    d["in_check"] = d.in_check.astype(np.float32)
    d["split"] = d.player.map({p: C.split_of(p) for p in d.player.unique()})
    parts = {}
    for s in ("train", "val", "test"):
        x = d[d.split == s]
        cap = max_rows if s == "train" else max_rows // 4
        parts[s] = x.sample(min(cap, len(x)), random_state=SEED)
    clock = ["frac_remaining", "clk_before", "time_spent"]
    configs = {"All features (cp label)": (CLF_FEATURES, "is_mistake"),
               "No clock features (cp label)": ([f for f in CLF_FEATURES if f not in clock], "is_mistake"),
               "All features (win% label)": (CLF_FEATURES, "is_wp_mistake")}
    res = {}
    for name, (feats, lab) in configs.items():
        ytr = parts["train"][lab].to_numpy(np.int8)
        pos = ytr.mean()
        mdl = XGBClassifier(n_estimators=2000, learning_rate=0.08, max_depth=6, subsample=0.8,
                            colsample_bytree=0.8, min_child_weight=20, tree_method="hist",
                            scale_pos_weight=(1 - pos) / max(pos, 1e-6), early_stopping_rounds=40,
                            eval_metric="auc", n_jobs=-1, random_state=SEED)
        mdl.fit(parts["train"][feats].to_numpy(np.float32), ytr,
                eval_set=[(parts["val"][feats].to_numpy(np.float32), parts["val"][lab].to_numpy(np.int8))],
                verbose=False)
        te = parts["test"]
        p = mdl.predict_proba(te[feats].to_numpy(np.float32))[:, 1]
        y = te[lab].to_numpy(np.int8)
        pres = te.pressure.to_numpy()
        res[name] = dict(AUC=round(roc_auc_score(y, p), 4), positive_rate=round(float(y.mean()), 4),
                         AUC_pressure_moves=round(roc_auc_score(y[pres], p[pres]), 4) if pres.sum() > 100 and y[pres].min() != y[pres].max() else None)
        log(f"  [mistake] {name:30s} {res[name]}")
    fig, ax = plt.subplots(figsize=(7, 2.8))
    names = list(res)
    vals = [res[n]["AUC"] for n in names]
    ax.barh(names[::-1], vals[::-1], 0.55, color=BLUE)
    for i, v in enumerate(vals[::-1]):
        ax.text(v, i, f"  {v:.3f}", va="center", fontsize=9, color=INK2)
    ax.set_xlim(0.5, max(vals) + 0.06)
    ax.set(xlabel="Test AUC (XGBoost, 1M training moves)")
    ax.grid(axis="y", visible=False)
    save(fig, out, "fig19_classifier_ablation.png")
    return res


# ================================================================== orchestration
def write_summary(data_dir, R):
    L = ["# Final results", ""]
    a = R["E1_rating"]
    L += ["## E1. Rating estimator v2 (no time-control feature, blitz/rapid balanced, cp_max dropped)", "",
          f"Selected on validation MAE: **{a['selected']}**. Rows: train {a['rows']['train']:,}, "
          f"val {a['rows']['val']:,}, test {a['rows']['test']:,}.", "",
          "| Model | Val MAE | Test MAE | Test RMSE | Test R² | Train s |", "|---|---|---|---|---|---|"]
    for n, v in a["models"].items():
        L.append(f"| {n} | {v['val']['MAE']} | {v['test']['MAE']} | {v['test']['RMSE']} | {v['test']['R2']} | {v['train_seconds']} |")
    L += ["", f"Best tuned XGBoost params: `{a['tuning']['best']['params']}`",
          "Top features: " + ", ".join(f"`{k}` ({v:.2f})" for k, v in a["top_features"].items()), ""]
    c = R["E2_calibration"]
    L += ["## E2. Calibration", "",
          f"Slope b = **{c['slope_b']}** (intercept {c['intercept']}); largest deviation of binned means from "
          f"the line: {c['max_bin_deviation']} points. Known-difference slope on {c['known_diff_pairs']:,} "
          f"test window pairs: **{c['known_diff_slope']}**.", "",
          "| True gap | Raw estimate gap | Corrected (gap/b) | Error | n |", "|---|---|---|---|---|"]
    for r in c["known_diff_table"]:
        L.append(f"| {r['true_gap']:+} | {r['est_gap']:+} | {r['corrected']:+} | {r['error']:+} | {r['n']:,} |")
    p = R["E3_penalty"]
    f = lambda d: f"{d['mean']:+.0f} [{d['ci95'][0]:+.0f}, {d['ci95'][1]:+.0f}] (corr. {d['corrected']:+.0f})"
    L += ["", "## E3. Final pressure penalty (test players, player-level bootstrap)", "",
          f"- Main: **{f(p['main'])}**, {p['main']['n']:,} pairs, {p['main']['players']:,} players"]
    if "placebo" in p:
        L += [f"- Placebo (two adjacent normal-time windows): **{f(p['placebo']['placebo'])}**, n={p['placebo']['placebo']['n']:,}",
              f"- Pressure in the same games: {f(p['placebo']['pressure_same_games'])}",
              f"- Difference-in-differences: **{f(p['placebo']['did'])}**"]
    L += [f"- Position-adjusted: **{f(p['position_adjusted'])}**"]
    if "reweighted" in p:
        L += [f"- Reweighted for evaluation availability: {p['reweighted']['mean']:+.0f} (corr. {p['reweighted']['corrected']:+.0f})"]
    if "band_gap_2000_vs_800" in p:
        g = p["band_gap_2000_vs_800"]
        L += [f"- 2000-2399 minus 800-1199: {g['mean']:+.0f} [{g['ci95'][0]:+.0f}, {g['ci95'][1]:+.0f}]"]
    if "tc_gap_blitz_vs_rapid" in p:
        g = p["tc_gap_blitz_vs_rapid"]
        L += [f"- Blitz minus rapid: {g['mean']:+.0f} [{g['ci95'][0]:+.0f}, {g['ci95'][1]:+.0f}]"]
    L += [f"- Audit: players in more than one split = {p['audit']['players_in_more_than_one_split']}", "",
          "| Group | Pairs | Players | Mean [95% CI] | Corrected |", "|---|---|---|---|---|"]
    for grp in ("by_band", "by_tc", "thresholds"):
        for k, d in p[grp].items():
            L.append(f"| {grp.replace('by_', '')}: {k} | {d['n']:,} | {d['players']:,} | "
                     f"{d['mean']:+.0f} [{d['ci95'][0]:+.0f}, {d['ci95'][1]:+.0f}] | {d['corrected']:+.0f} |")
    e = R["E4_threshold"]
    L += ["", "## E4. Adjusted odds of a mistake by clock remaining", "",
          f"Logit on {e['pct']['n_moves']:,} moves after move 10, controlling for move number, |eval|, rating "
          f"band, endgame and time control. Mistake odds are clearly elevated (lower 95% bound > 1.10) below "
          f"**{(e['pct']['breakpoint'] or 0) * 100:g}%** of starting time and below **{e['sec']['breakpoint'] or 0:g} s** remaining.", "",
          "| Clock left | Adj. OR [95% CI] | Raw mistake rate | n |", "|---|---|---|---|"]
    for unit in ("pct", "sec"):
        for r in e[unit]["table"]:
            name = (f"{r['lo'] * 100:g}-{min(r['hi'], 1) * 100:g}%" if unit == "pct"
                    else (f"{r['lo']:g}-{r['hi']:g} s" if r['hi'] < 1e8 else f"{r['lo']:g}+ s"))
            L.append(f"| {name} | {r['OR']:.2f} [{r['lo95']:.2f}, {r['hi95']:.2f}] | {r['raw_rate']:.1%} | {r['n']:,} |")
    L += ["", "## E5. Mistake classifier robustness (test AUC)", "", "| Setting | AUC | AUC on pressure moves | Positive rate |",
          "|---|---|---|---|"]
    for n, v in R["E5_classifier"].items():
        L.append(f"| {n} | {v['AUC']} | {v['AUC_pressure_moves']} | {v['positive_rate']:.1%} |")
    L += ["", f"Total run time: {R['minutes']} min", ""]
    with open(os.path.join(data_dir, "final_summary.md"), "w") as fh:
        fh.write("\n".join(L))
    return "\n".join(L)


def run(data_dir, skip=()):
    t0 = time.time()
    out = os.path.join(data_dir, "figures")
    os.makedirs(out, exist_ok=True)
    R = {}
    log("Loading windows")
    w = pd.read_parquet(os.path.join(data_dir, "windows.parquet"))
    a, model, va, te = rating_models_v2(w)
    R["E1_rating"] = a
    names = list(a["models"])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    vals = [a["models"][n]["test"]["MAE"] for n in names]
    ax.barh(names[::-1], vals[::-1], 0.55, color=[RED if n == a["selected"] else BLUE for n in names[::-1]])
    for i, v in enumerate(vals[::-1]):
        ax.text(v, i, f"  {v:.1f}", va="center", color=INK2, fontsize=9)
    ax.set_xlim(0, max(vals) * 1.12)
    ax.set(xlabel="Test MAE (rating points)")
    ax.grid(axis="y", visible=False)
    save(fig, out, "fig20_final_rating_models.png")

    log("E2: calibration")
    R["E2_calibration"], slope = calibration(model, va, te, out)
    del w, va, te
    log("Loading moves")
    m = load_moves(data_dir)
    R["E3_penalty"] = penalty_final(m, model, slope, data_dir, out)
    log("E4: adjusted odds by clock remaining")
    R["E4_threshold"] = adjusted_odds(m, out)
    log("E5: classifier robustness")
    R["E5_classifier"] = classifier_robustness(m, out)
    R["minutes"] = round((time.time() - t0) / 60, 1)
    with open(os.path.join(data_dir, "final_results.json"), "w") as fh:
        json.dump(R, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(write_summary(data_dir, R))
    log(f"done in {R['minutes']} min")
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    run(ap.parse_args().data)
