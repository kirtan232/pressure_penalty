"""Step 3: exploratory data analysis -> figures/*.png and eda_summary.md."""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import common as C

# palette (validated reference instance): categorical slots + one sequential blue ramp
BLUE, RED = "#2a78d6", "#d03b3b"
SEQ = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]      # light -> dark = low -> high rating
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
WIDE_BANDS = [(800, 1200), (1200, 1600), (1600, 2000), (2000, 2400)]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "figure.dpi": 150,
})


def wide_band(r):
    for lo, hi in WIDE_BANDS:
        if lo <= r < hi:
            return f"{lo}-{hi - 1}"
    return None


def save(fig, out, name):
    fig.tight_layout()
    path = os.path.join(out, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def grouped_bars(ax, labels, a, b, la, lb, fmt="{:.0f}"):
    x = np.arange(len(labels))
    w = 0.38
    ax.bar(x - w / 2 - 0.01, a, w, color=BLUE, label=la)
    ax.bar(x + w / 2 + 0.01, b, w, color=RED, label=lb)
    ax.set_xticks(x, labels, rotation=0)
    top = np.nanmax(np.r_[np.asarray(a, float), np.asarray(b, float)])
    ax.set_ylim(0, top * 1.25)
    ax.legend(loc="upper right", ncol=2)


def run(data_dir):
    out = os.path.join(data_dir, "figures")
    os.makedirs(out, exist_ok=True)
    cols = ["game_id", "color", "player", "player_elo", "tc_cat", "ply", "frac_remaining",
            "pressure", "cp_loss", "is_mistake", "is_blunder", "phase", "time_spent"]
    m = pd.read_parquet(os.path.join(data_dir, "moves"), columns=cols)
    g = pd.read_parquet(os.path.join(data_dir, "games.parquet"))
    m["band"] = m.player_elo.map(C.band_of)
    m["wband"] = m.player_elo.map(wide_band)
    band_order = [C.band_label(b) for b in C.BANDS]
    m["band_lbl"] = pd.Categorical(m.band.map(C.band_label), band_order, ordered=True)
    s = {}
    md = ["# EDA summary", ""]

    # ---- dataset size
    pg = m.groupby(["game_id", "color"], observed=True).agg(
        band=("band", "first"), tc=("tc_cat", "first"), reached=("pressure", "any"))
    s["games"] = int(len(g))
    s["moves"] = int(len(m))
    s["players"] = int(m.player.nunique())
    s["tc_share"] = g.tc_cat.value_counts(normalize=True).round(3).to_dict()
    s["pressure_move_share"] = round(float(m.pressure.mean()), 4)
    s["player_games_reaching_pressure"] = round(float(pg.reached.mean()), 4)
    s["mistake_rate_normal"] = round(float(m.loc[~m.pressure, "is_mistake"].mean()), 4)
    s["mistake_rate_pressure"] = round(float(m.loc[m.pressure, "is_mistake"].mean()), 4)
    md += [f"- Games: **{s['games']:,}**, moves: **{s['moves']:,}**, distinct players: **{s['players']:,}**",
           f"- Time controls: " + ", ".join(f"{k} {v:.0%}" for k, v in s["tc_share"].items()),
           f"- Moves played under time pressure (<{C.PRESSURE_FRAC:.0%} of base time): **{s['pressure_move_share']:.1%}**",
           f"- Player-games that reach time pressure: **{s['player_games_reaching_pressure']:.1%}**",
           f"- Significant-mistake rate (>= {C.MISTAKE_CP} cp lost): normal **{s['mistake_rate_normal']:.1%}**, "
           f"under pressure **{s['mistake_rate_pressure']:.1%}**", ""]

    # ---- fig 1: rating distribution by time control
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bins = np.arange(C.RATING_MIN, C.RATING_MAX + 1, 50)
    for tc, col in (("blitz", BLUE), ("rapid", RED)):
        ax.hist(m.drop_duplicates(["game_id", "color"]).query("tc_cat == @tc").player_elo,
                bins=bins, histtype="step", linewidth=2, color=col, label=tc.capitalize())
    ax.set(title="Player ratings in the sample", xlabel="Lichess rating", ylabel="Player-games")
    ax.legend()
    save(fig, out, "fig1_rating_distribution.png")

    # ---- fig 2: mistake rate vs fraction of clock remaining (the key EDA plot)
    edges = np.array([0, .025, .05, .075, .10, .15, .20, .30, .40, .50, .60, .70, .80, .90, 1.01])
    mids = (edges[:-1] + edges[1:]) / 2
    m["fbin"] = pd.cut(m.frac_remaining.clip(0, 1.0), edges, right=False, labels=False)
    late = m[m.ply >= C.OPENING_PLIES]                       # skip memorized openings
    fig, ax = plt.subplots(figsize=(7.5, 4))
    curve_rows = []
    for (lo, hi), col in zip(WIDE_BANDS, SEQ):
        lbl = f"{lo}-{hi - 1}"
        d = late[late.wband == lbl].groupby("fbin").is_mistake.agg(["mean", "size"])
        d = d[d["size"] >= 200]
        if d.empty:
            continue
        x = mids[d.index.astype(int)] * 100
        ax.plot(x, d["mean"] * 100, color=col, linewidth=2, marker="o", markersize=4)
        ax.annotate(lbl, (x[-1], d["mean"].iloc[-1] * 100), xytext=(6, 0),
                    textcoords="offset points", va="center", color=INK2, fontsize=9)
        for xi, (mean, n) in zip(x, d.itertuples(index=False)):
            curve_rows.append((lbl, round(xi, 1), round(mean, 4), int(n)))
    ax.axvline(C.PRESSURE_FRAC * 100, color=INK2, linestyle="--", linewidth=1)
    ax.text(C.PRESSURE_FRAC * 100 + 1, ax.get_ylim()[1] * 0.95, "time-pressure\nthreshold",
            color=INK2, fontsize=8, va="top")
    ax.set(title="Mistake rate rises as the clock runs down",
           xlabel="Clock remaining before the move (% of starting time)",
           ylabel="Moves losing >= 100 cp (%)")
    ax.set_xlim(0, 112)
    save(fig, out, "fig2_mistake_rate_vs_clock.png")
    pd.DataFrame(curve_rows, columns=["band", "pct_clock_left", "mistake_rate", "n_moves"]) \
        .to_csv(os.path.join(out, "fig2_data.csv"), index=False)

    # ---- fig 3: mean centipawn loss by band, normal vs pressure
    t = late.groupby(["band_lbl", "pressure"], observed=True).cp_loss.mean().unstack()
    t = t.reindex(columns=[False, True])
    fig, ax = plt.subplots(figsize=(8, 3.8))
    grouped_bars(ax, [l.split("-")[0] for l in t.index.astype(str)], t[False], t[True],
                 "Normal time", "Under pressure")
    ax.set(title="Average centipawn loss per move, by rating band",
           xlabel="Rating band (lower edge)", ylabel="Mean centipawn loss")
    save(fig, out, "fig3_cp_loss_by_band.png")
    md += ["## Mean centipawn loss per move (after move 10)", "",
           "| Band | Normal | Pressure | Increase |", "|---|---|---|---|"]
    for b, r in t.iterrows():
        inc_ = (r[True] / r[False] - 1) if pd.notna(r[True]) else np.nan
        md.append(f"| {b} | {r[False]:.1f} | {r[True]:.1f} | {inc_:+.0%} |")
    md.append("")

    # ---- fig 4: share of player-games reaching time pressure
    pg["band_lbl"] = pd.Categorical(pg.band.map(C.band_label), band_order, ordered=True)
    r = pg.groupby(["band_lbl", "tc"], observed=True).reached.mean().unstack() * 100
    r = r.reindex(columns=["blitz", "rapid"])
    fig, ax = plt.subplots(figsize=(8, 3.8))
    grouped_bars(ax, [l.split("-")[0] for l in r.index.astype(str)], r["blitz"], r["rapid"],
                 "Blitz", "Rapid")
    ax.set(title="How often players reach time pressure",
           xlabel="Rating band (lower edge)", ylabel="Player-games reaching <10% clock (%)")
    save(fig, out, "fig4_pressure_reach_rate.png")
    md += ["## Player-games reaching time pressure (%)", "", "| Band | Blitz | Rapid |", "|---|---|---|"]
    for b, row in r.iterrows():
        md.append(f"| {b} | {row['blitz']:.1f} | {row['rapid']:.1f} |")
    md.append("")

    # ---- fig 5: phase confound check
    ph = late.groupby(["phase", "pressure"], observed=True).is_mistake.mean().unstack() * 100
    ph = ph.reindex(["middlegame", "endgame"]).reindex(columns=[False, True])
    pshare = (late.groupby("pressure").phase.value_counts(normalize=True) * 100).unstack()
    fig, ax = plt.subplots(figsize=(6, 3.6))
    grouped_bars(ax, ["Middlegame", "Endgame"], ph[False], ph[True], "Normal time", "Under pressure")
    ax.set(title="Pressure effect holds within each game phase",
           ylabel="Moves losing >= 100 cp (%)")
    save(fig, out, "fig5_mistakes_by_phase.png")
    md += ["## Confound check: game phase", "",
           "Time pressure happens late in games, so pressure moves are more often endgame moves. "
           "Comparing within a phase separates the clock effect from the phase effect.", "",
           "| Phase | Mistake % normal | Mistake % pressure | Share of normal moves | Share of pressure moves |",
           "|---|---|---|---|---|"]
    for p_ in ph.index:
        md.append(f"| {p_} | {ph.loc[p_, False]:.1f} | {ph.loc[p_, True]:.1f} | "
                  f"{pshare.loc[False].get(p_, np.nan):.0f}% | {pshare.loc[True].get(p_, np.nan):.0f}% |")
    md.append("")

    # ---- fig 6: analyzed-game selection bias
    sp = os.path.join(data_dir, "scan_stats.json")
    if os.path.exists(sp):
        st = json.load(open(sp))
        pb = pd.DataFrame(st["per_band"]).T
        pb["analyzed_pct"] = pb.analyzed / pb.eligible.clip(lower=1) * 100
        fig, ax = plt.subplots(figsize=(8, 3.6))
        ax.bar([l.split("-")[0] for l in pb.index], pb.analyzed_pct, 0.6, color=BLUE)
        ax.set(title="Share of eligible games that include engine evaluations",
               xlabel="Rating band (lower edge)", ylabel="Analyzed games (%)")
        save(fig, out, "fig6_analyzed_share.png")
        md += ["## Selection-bias check: which games have evaluations", "",
               f"Scanned {st['scanned']:,} games from `{os.path.basename(st['source'])}`.", "",
               "| Band | Eligible | With evals | % with evals | Kept |", "|---|---|---|---|---|"]
        for b, row in pb.iterrows():
            md.append(f"| {b} | {int(row.eligible):,} | {int(row.analyzed):,} | "
                      f"{row.analyzed_pct:.1f}% | {int(row.kept):,} |")
        md.append("")
        s["scan"] = {"scanned": st["scanned"], "per_band_analyzed_pct": pb.analyzed_pct.round(2).to_dict()}

    with open(os.path.join(data_dir, "eda_summary.md"), "w") as f:
        f.write("\n".join(md))
    with open(os.path.join(data_dir, "eda_summary.json"), "w") as f:
        json.dump(s, f, indent=2, default=str)
    print("\n".join(md[:8]))
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    run(ap.parse_args().data)
