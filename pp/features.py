"""Step 2: turn per-move rows into "playing strength" windows and pressure pairs.

A window is a run of consecutive moves by one player in one game (5-15 moves). Its
features describe move quality and the positions faced. They contain NO clock
information, so the rating model judges strength from the moves alone.

  windows.parquet  normal-time windows (every player-game's normal moves chopped into
                   consecutive chunks of random length 5-15). Used to train and
                   evaluate the rating estimator.
  pairs.parquet    for each player-game that reaches time pressure: the first k
                   pressure moves and the k normal-time moves just before pressure
                   began (same length, same game, after the opening). Comparing the
                   rating estimate of the two halves of a pair gives the pressure penalty.
Every row carries the player's split (train/val/test), assigned by username.
"""
import argparse
import os

import numpy as np
import pandas as pd

from . import common as C

# features the rating model may use (deliberately no clock / time / opponent rating)
FEATURES = [
    "n_moves", "cp_mean", "cp_median", "cp_std", "cp_max", "wp_mean",
    "inacc_rate", "mistake_rate", "blunder_rate", "wp_mistake_rate",
    "legal_mean", "abs_eval_mean", "critical_frac", "cp_critical_mean",
    "capture_rate", "check_rate", "material_mean", "npm_mean",
    "phase_opening", "phase_middlegame", "phase_endgame", "tc_rapid",
]


def load_moves(data_dir):
    m = pd.read_parquet(os.path.join(data_dir, "moves"))
    m = m.sort_values(["game_id", "color", "ply"], kind="stable").reset_index(drop=True)
    return m


def aggregate(m, win_id):
    """Aggregate move rows into window features. win_id: array, -1 = not in a window."""
    sel = win_id >= 0
    d = m.loc[sel]
    w = pd.Series(win_id[sel], index=d.index, name="win")
    critical = d.eval_before.abs() < 150
    tmp = pd.DataFrame({
        "win": w,
        "cp": d.cp_loss.astype("float32"),
        "wp": d.wp_loss.astype("float32"),
        "inacc": d.is_inaccuracy.astype("float32"),
        "mist": d.is_mistake.astype("float32"),
        "blun": d.is_blunder.astype("float32"),
        "wpm": d.is_wp_mistake.astype("float32"),
        "legal": d.n_legal.astype("float32"),
        "absev": d.eval_before.abs().astype("float32"),
        "crit": critical.astype("float32"),
        "cp_crit": d.cp_loss.where(critical).astype("float32"),
        "cap": d.is_capture.astype("float32"),
        "chk": d.in_check.astype("float32"),
        "mat": d.material_balance.astype("float32"),
        "npm": d.npm_total.astype("float32"),
        "ph_o": (d.phase == "opening").astype("float32"),
        "ph_m": (d.phase == "middlegame").astype("float32"),
        "ph_e": (d.phase == "endgame").astype("float32"),
    })
    g = tmp.groupby("win", sort=True)
    f = pd.DataFrame({
        "n_moves": g.size(),
        "cp_mean": g.cp.mean(), "cp_median": g.cp.median(), "cp_std": g.cp.std(ddof=0),
        "cp_max": g.cp.max(), "wp_mean": g.wp.mean(),
        "inacc_rate": g.inacc.mean(), "mistake_rate": g.mist.mean(),
        "blunder_rate": g.blun.mean(), "wp_mistake_rate": g.wpm.mean(),
        "legal_mean": g.legal.mean(), "abs_eval_mean": g.absev.mean(),
        "critical_frac": g.crit.mean(), "cp_critical_mean": g.cp_crit.mean(),
        "capture_rate": g.cap.mean(), "check_rate": g.chk.mean(),
        "material_mean": g.mat.mean(), "npm_mean": g.npm.mean(),
        "phase_opening": g.ph_o.mean(), "phase_middlegame": g.ph_m.mean(),
        "phase_endgame": g.ph_e.mean(),
    })
    f["cp_critical_mean"] = f.cp_critical_mean.fillna(f.cp_mean)
    # identity columns from the first move of each window
    first = d.groupby(w).head(1).assign(win=w)
    ident = first.set_index("win")[["game_id", "color", "player", "player_elo", "opp_elo",
                                    "tc_cat", "base", "inc", "ply"]]
    ident = ident.rename(columns={"ply": "start_ply"})
    out = ident.join(f)
    out["tc_rapid"] = (out.tc_cat == "rapid").astype("float32")
    out["band"] = out.player_elo.map(C.band_of)
    out["split"] = out.player.map(C.split_of)
    return out.reset_index()


def build(data_dir, seed=0):
    rng = np.random.default_rng(seed)
    m = load_moves(data_dir)
    n = len(m)
    keys = (m.game_id.astype(str) + "|" + m.color.astype(str)).to_numpy()
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    ends = np.r_[starts[1:], n]
    pressure = m.pressure.to_numpy()
    ply = m.ply.to_numpy()

    win_norm = np.full(n, -1, dtype=np.int64)
    win_pair = np.full(n, -1, dtype=np.int64)
    pairs = []
    wn = wp = 0
    for s, e in zip(starts, ends):
        idx = np.arange(s, e)
        p = pressure[s:e]
        # (a) chop normal-time moves into consecutive windows of random length
        normal = idx[~p]
        pos = 0
        while len(normal) - pos >= C.WIN_MIN:
            L = int(rng.integers(C.WIN_MIN, C.WIN_MAX + 1))
            chunk = normal[pos:pos + L]
            if len(chunk) < C.WIN_MIN:
                break
            win_norm[chunk] = wn
            wn += 1
            pos += L
        # (b) pressure pair: first k pressure moves vs. k normal moves right before onset
        if p.any():
            onset = int(np.argmax(p))
            pres = idx[p]
            pre = idx[:onset][(~p[:onset]) & (ply[s:s + onset] >= C.OPENING_PLIES)]
            k = min(len(pres), len(pre), C.WIN_MAX)
            if k >= C.WIN_MIN:
                win_pair[pre[-k:]] = wp
                win_pair[pres[:k]] = wp + 1
                pairs.append((wp, wp + 1))
                wp += 2

    windows = aggregate(m, win_norm)
    pw = aggregate(m, win_pair).set_index("win")
    pp = pd.DataFrame(pairs, columns=["pre_win", "pres_win"])
    pre = pw.loc[pp.pre_win].reset_index(drop=True).add_prefix("pre_")
    pres = pw.loc[pp.pres_win].reset_index(drop=True).add_prefix("pres_")
    pair_df = pd.concat([pre, pres], axis=1)
    for c in ["game_id", "color", "player", "player_elo", "opp_elo", "tc_cat", "band", "split"]:
        pair_df[c] = pair_df["pre_" + c]
    windows.to_parquet(os.path.join(data_dir, "windows.parquet"), index=False)
    pair_df.to_parquet(os.path.join(data_dir, "pairs.parquet"), index=False)
    print(f"moves {n:,} | player-games {len(starts):,} | normal windows {len(windows):,} "
          f"| pressure pairs {len(pair_df):,}")
    print(windows.split.value_counts().to_dict())
    return windows, pair_df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    build(ap.parse_args().data)
