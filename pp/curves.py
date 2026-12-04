"""Training vs. validation loss curves (for the reports).

Retrains the two XGBoost models with the same settings as models.py, but records the
loss on the training and validation sets after every boosting round:
  fig12_learning_curves.png   left: rating estimator (MAE), right: mistake classifier (log loss)
Runs in about 5-10 minutes on Colab after run_pipeline.py has finished.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor

from . import common as C
from .eda import BLUE, RED, INK2, plt, save
from .features import FEATURES
from .models import CLF_FEATURES, SEED


def _curve(ax, ev, metric, best, title, ylabel):
    tr, va = ev["validation_0"][metric], ev["validation_1"][metric]
    x = np.arange(1, len(tr) + 1)
    ax.plot(x, tr, color=BLUE, linewidth=2, label="Training")
    ax.plot(x, va, color=RED, linewidth=2, label="Validation")
    ax.axvline(best + 1, color=INK2, linestyle="--", linewidth=1)
    ax.text(best + 1, ax.get_ylim()[1], " best round", va="top", fontsize=8, color=INK2)
    ax.set(title=title, xlabel="Boosting round (trees)", ylabel=ylabel)
    ax.legend(loc="center right")
    return dict(rounds=len(tr), best_round=int(best + 1),
                train_final=round(float(tr[best]), 4), val_final=round(float(va[best]), 4),
                train_start=round(float(tr[0]), 4), val_start=round(float(va[0]), 4))


def run(data_dir, max_train=400_000, max_moves=2_000_000):
    out = os.path.join(data_dir, "figures")
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 6.2))
    summary = {}

    w = pd.read_parquet(os.path.join(data_dir, "windows.parquet"))
    tr, va = w[w.split == "train"], w[w.split == "val"]
    if len(tr) > max_train:
        tr = tr.sample(max_train, random_state=SEED)
    reg = XGBRegressor(n_estimators=2000, learning_rate=0.05, max_depth=6, subsample=0.8,
                       colsample_bytree=0.8, min_child_weight=20, early_stopping_rounds=50,
                       eval_metric="mae", n_jobs=-1, random_state=SEED)
    reg.fit(tr[FEATURES].to_numpy(np.float32), tr.player_elo.to_numpy(np.float32),
            eval_set=[(tr[FEATURES].to_numpy(np.float32), tr.player_elo.to_numpy(np.float32)),
                      (va[FEATURES].to_numpy(np.float32), va.player_elo.to_numpy(np.float32))],
            verbose=False)
    summary["rating_xgb"] = _curve(axes[0], reg.evals_result(), "mae", reg.best_iteration,
                                   "Rating estimator (XGBoost)", "MAE (rating points)")
    del w, tr, va

    m = pd.read_parquet(os.path.join(data_dir, "moves"))
    m = m[m.ply >= C.OPENING_PLIES]
    m["elo_diff"] = m.player_elo.astype(np.float32) - m.opp_elo
    m["tc_rapid"] = (m.tc_cat == "rapid").astype(np.float32)
    m["abs_eval_before"] = m.eval_before.abs()
    m["phase_middlegame"] = (m.phase == "middlegame").astype(np.float32)
    m["phase_endgame"] = (m.phase == "endgame").astype(np.float32)
    m["in_check"] = m.in_check.astype(np.float32)
    m["split"] = m.player.map({p: C.split_of(p) for p in m.player.unique()})
    mt = m[m.split == "train"]
    mv = m[m.split == "val"]
    if len(mt) > max_moves:
        mt = mt.sample(max_moves, random_state=SEED)
    if len(mv) > max_moves // 4:
        mv = mv.sample(max_moves // 4, random_state=SEED)
    Xt, yt = mt[CLF_FEATURES].to_numpy(np.float32), mt.is_mistake.to_numpy(np.int8)
    Xv, yv = mv[CLF_FEATURES].to_numpy(np.float32), mv.is_mistake.to_numpy(np.int8)
    pos = yt.mean()
    clf = XGBClassifier(n_estimators=2000, learning_rate=0.05, max_depth=6, subsample=0.8,
                        colsample_bytree=0.8, min_child_weight=20,
                        scale_pos_weight=(1 - pos) / max(pos, 1e-6),
                        early_stopping_rounds=50, eval_metric=["logloss", "auc"],  # stop on val AUC, as in models.py
                        n_jobs=-1, random_state=SEED)
    clf.fit(Xt, yt, eval_set=[(Xt, yt), (Xv, yv)], verbose=False)
    summary["mistake_xgb"] = _curve(axes[1], clf.evals_result(), "logloss", clf.best_iteration,
                                    "Mistake classifier (XGBoost)", "Log loss")
    save(fig, out, "fig12_learning_curves.png")
    with open(os.path.join(data_dir, "learning_curves.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    run(ap.parse_args().data)
