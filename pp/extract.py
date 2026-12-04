"""Step 1: stream a Lichess monthly .pgn.zst and extract analyzed blitz/rapid games.

The 30 GB monthly file is never saved. It is decompressed as it downloads, games are
filtered on their headers and on whether they contain both [%eval] and [%clk], and
the scan stops once every rating band has its quota.

Outputs (in --out):
  moves/part-*.parquet   one row per move, with move-quality, clock and position features
  games.parquet          one row per kept game
  scan_stats.json        counts per rating band of eligible vs. analyzed games (bias check)
"""
import argparse
import io
import json
import os
import re
import sys
import time
from collections import Counter
from multiprocessing import Pool

import chess
import pandas as pd

from . import common as C

MOVE_RE = re.compile(r"([KQRBNa-hO][^\s{}()]*)\s*\{([^}]*)\}")
EVAL_RE = re.compile(r"\[%eval\s+([^\]\s]+)\]")
CLK_RE = re.compile(r"\[%clk\s+([^\]\s]+)\]")
HDR_RE = re.compile(r'^\[(\w+)\s+"(.*)"\]\s*$')
BAD_TERMINATIONS = {"Abandoned", "Rules infraction", "Unterminated"}


# ------------------------------------------------------------------ input streams
def open_text_stream(source: str):
    """Return a text stream for a URL or local path (.pgn.zst or plain .pgn)."""
    if source.startswith("http://") or source.startswith("https://"):
        import requests
        resp = requests.get(source, stream=True, timeout=60)
        resp.raise_for_status()
        raw = resp.raw
    else:
        raw = open(source, "rb")
    if source.endswith(".zst"):
        import zstandard
        raw = zstandard.ZstdDecompressor(max_window_size=2 ** 31).stream_reader(raw)
    return io.TextIOWrapper(raw, encoding="utf-8", errors="replace", newline="")


def iter_games(stream):
    """Yield (headers: dict, movetext: str) for each game in a PGN text stream."""
    headers, moves, in_moves = {}, [], False
    for line in stream:
        if line.startswith("[Event "):
            if headers:
                yield headers, " ".join(moves)
            headers, moves, in_moves = {}, [], False
        if line.startswith("["):
            if not in_moves:
                m = HDR_RE.match(line)
                if m:
                    headers[m.group(1)] = m.group(2)
            continue
        s = line.strip()
        if s:
            in_moves = True
            moves.append(s)
    if headers:
        yield headers, " ".join(moves)


# ------------------------------------------------------------------ header filter
def header_check(h):
    """Return (band, base, inc, tc_cat) if the game is eligible on headers, else None."""
    if h.get("Variant", "Standard") != "Standard":
        return None
    if not h.get("Event", "").startswith("Rated"):
        return None
    if h.get("Termination", "Normal") in BAD_TERMINATIONS:
        return None
    if h.get("Result") not in ("1-0", "0-1", "1/2-1/2"):
        return None
    tc = h.get("TimeControl", "-")
    if "+" not in tc:
        return None
    try:
        base, inc = (int(x) for x in tc.split("+"))
        we, be = int(h["WhiteElo"]), int(h["BlackElo"])
    except (ValueError, KeyError):
        return None
    cat = C.tc_category(base, inc)
    if cat not in ("blitz", "rapid") or base <= 0:
        return None
    if not (C.RATING_MIN <= we < C.RATING_MAX and C.RATING_MIN <= be < C.RATING_MAX):
        return None
    return C.band_of((we + be) / 2), base, inc, cat


# ------------------------------------------------------------------ per-game parsing
def _npm_and_balance(board, color):
    npm = 0
    bal = 0
    for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        w = len(board.pieces(pt, chess.WHITE))
        b = len(board.pieces(pt, chess.BLACK))
        v = C.PIECE_VALUES[pt]
        if pt != chess.PAWN:
            npm += (w + b) * v
        bal += (w - b) * v
    return npm, (bal if color == chess.WHITE else -bal)


def parse_game(args):
    """Replay one game and build its per-move rows. Returns (game_row, move_rows) or None."""
    h, movetext, base, inc, cat = args
    tokens = MOVE_RE.findall(movetext)
    if len(tokens) < 2 * C.MIN_FULL_MOVES:
        return None
    board = chess.Board()
    prev_eval = float(C.START_EVAL_CP)          # white POV
    prev_clk = {chess.WHITE: float(base), chess.BLACK: float(base)}
    gid = h.get("Site", "").rsplit("/", 1)[-1] or h.get("GameId", "")
    elo = {chess.WHITE: int(h["WhiteElo"]), chess.BLACK: int(h["BlackElo"])}
    name = {chess.WHITE: h.get("White", "?"), chess.BLACK: h.get("Black", "?")}
    rows = []
    for ply, (san, comment) in enumerate(tokens):
        mover = board.turn
        clk_m = CLK_RE.search(comment)
        ev_m = EVAL_RE.search(comment)
        if clk_m is None:
            return None
        clk_after = C.parse_clock(clk_m.group(1))
        if clk_after is None:
            return None
        clk_before = prev_clk[mover]
        spent = clk_before - clk_after + (inc if ply >= 2 else 0)
        if clk_after > clk_before + inc + 1.0:     # time was added by the opponent
            return None
        # position features BEFORE the move
        npm, bal = _npm_and_balance(board, mover)
        n_legal = board.legal_moves.count()
        in_check = board.is_check()
        san_clean = san.rstrip("?!")
        try:
            move = board.parse_san(san_clean)
        except ValueError:
            return None
        is_capture = board.is_capture(move)
        board.push(move)
        # eval AFTER the move (white POV); the mating move carries no eval
        if ev_m is not None:
            ev_after = C.parse_eval(ev_m.group(1))
        elif board.is_checkmate():
            ev_after = float(C.CP_CLIP if mover == chess.WHITE else -C.CP_CLIP)
        else:
            ev_after = None
        if ev_after is None:
            if ply < len(tokens) - 1:
                return None                       # gap inside an "analyzed" game
            break
        sign = 1.0 if mover == chess.WHITE else -1.0
        before_m, after_m = sign * prev_eval, sign * ev_after
        cp_loss = max(0.0, before_m - after_m)
        wp_loss = max(0.0, C.win_pct(before_m) - C.win_pct(after_m))
        frac = clk_before / base
        phase = ("opening" if ply < C.OPENING_PLIES
                 else "endgame" if npm <= C.ENDGAME_NPM else "middlegame")
        rows.append((
            gid, int(mover == chess.BLACK), name[mover], elo[mover], elo[not mover],
            base, inc, cat, ply, clk_before, clk_after, max(spent, 0.0), frac,
            frac < C.PRESSURE_FRAC, before_m, after_m, cp_loss, wp_loss,
            cp_loss >= C.INACCURACY_CP, cp_loss >= C.MISTAKE_CP, cp_loss >= C.BLUNDER_CP,
            wp_loss >= C.WP_MISTAKE, phase, bal, npm, n_legal, in_check, is_capture,
        ))
        prev_eval = ev_after
        prev_clk[mover] = clk_after
    if len(rows) < 2 * C.MIN_FULL_MOVES:
        return None
    game = dict(
        game_id=gid, white=name[chess.WHITE], black=name[chess.BLACK],
        white_elo=elo[chess.WHITE], black_elo=elo[chess.BLACK],
        band=C.band_of((elo[chess.WHITE] + elo[chess.BLACK]) / 2),
        base=base, inc=inc, tc_cat=cat, result=h.get("Result"),
        termination=h.get("Termination", ""), n_plies=len(rows),
        eco=h.get("ECO", ""), opening=h.get("Opening", ""), date=h.get("UTCDate", ""),
    )
    return game, rows


MOVE_COLS = [
    "game_id", "color", "player", "player_elo", "opp_elo", "base", "inc", "tc_cat",
    "ply", "clk_before", "clk_after", "time_spent", "frac_remaining", "pressure",
    "eval_before", "eval_after", "cp_loss", "wp_loss", "is_inaccuracy", "is_mistake",
    "is_blunder", "is_wp_mistake", "phase", "material_balance", "npm_total", "n_legal",
    "in_check", "is_capture",
]

DTYPES = {
    "color": "int8", "player_elo": "int16", "opp_elo": "int16", "base": "int16",
    "inc": "int16", "ply": "int16", "clk_before": "float32", "clk_after": "float32",
    "time_spent": "float32", "frac_remaining": "float32", "eval_before": "float32",
    "eval_after": "float32", "cp_loss": "float32", "wp_loss": "float32",
    "material_balance": "int8", "npm_total": "int8", "n_legal": "int16",
    "tc_cat": "category", "phase": "category",
}


def flush(rows, games, out_dir, part):
    if not rows:
        return part
    df = pd.DataFrame(rows, columns=MOVE_COLS).astype(DTYPES)
    df.to_parquet(os.path.join(out_dir, "moves", f"part-{part:04d}.parquet"), index=False)
    pd.DataFrame(games).to_parquet(os.path.join(out_dir, "games_parts", f"part-{part:04d}.parquet"),
                                   index=False)
    return part + 1


# ------------------------------------------------------------------ main loop
def run(source, out_dir, target_games=150_000, max_scan=20_000_000, workers=None,
        flush_every=10_000, log_every=500_000):
    import shutil
    for sub in ("moves", "games_parts"):           # a rerun starts clean
        shutil.rmtree(os.path.join(out_dir, sub), ignore_errors=True)
        os.makedirs(os.path.join(out_dir, sub))
    quota = {b: target_games // len(C.BANDS) for b in C.BANDS}
    taken = Counter()
    eligible, analyzed = Counter(), Counter()     # for the analyzed-games bias check
    eligible_tc, analyzed_tc = Counter(), Counter()
    scanned = 0
    kept = 0
    rows, games, part = [], [], 0
    t0 = time.time()
    workers = workers or os.cpu_count() or 1

    def candidates():
        nonlocal scanned
        for h, mt in iter_games(open_text_stream(source)):
            scanned += 1
            if scanned % log_every == 0:
                print(f"  scanned {scanned:,} games | accepted {sum(taken.values()):,} "
                      f"| kept {kept:,} | {time.time() - t0:,.0f}s", flush=True)
            if scanned > max_scan:
                return
            chk = header_check(h)
            if chk is None:
                continue
            band, base, inc, cat = chk
            eligible[band] += 1
            eligible_tc[cat] += 1
            if "%eval" not in mt or "%clk" not in mt:
                continue
            analyzed[band] += 1
            analyzed_tc[cat] += 1
            if taken[band] >= quota[band]:
                if all(taken[b] >= quota[b] for b in C.BANDS):
                    return
                continue
            taken[band] += 1
            yield (h, mt, base, inc, cat)

    with Pool(workers) as pool:
        for res in pool.imap_unordered(parse_game, candidates(), chunksize=64):
            if res is None:
                continue
            g, r = res
            games.append(g)
            rows.extend(r)
            kept += 1
            if len(games) >= flush_every:
                part = flush(rows, games, out_dir, part)
                rows, games = [], []
    part = flush(rows, games, out_dir, part)

    gdf = pd.read_parquet(os.path.join(out_dir, "games_parts"))
    gdf.to_parquet(os.path.join(out_dir, "games.parquet"), index=False)
    stats = dict(
        source=source, scanned=scanned, kept_games=int(len(gdf)),
        seconds=round(time.time() - t0, 1),
        per_band={C.band_label(b): dict(eligible=eligible[b], analyzed=analyzed[b],
                                        accepted=taken[b],
                                        kept=int((gdf.band == b).sum()) if len(gdf) else 0)
                  for b in C.BANDS},
        per_tc={k: dict(eligible=eligible_tc[k], analyzed=analyzed_tc[k])
                for k in ("blitz", "rapid")},
    )
    with open(os.path.join(out_dir, "scan_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(f"done: scanned {scanned:,}, kept {len(gdf):,} games in {stats['seconds']}s")
    return stats


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True, help="Lichess .pgn.zst URL or local path")
    p.add_argument("--out", default="data")
    p.add_argument("--target-games", type=int, default=150_000)
    p.add_argument("--max-scan", type=int, default=20_000_000)
    p.add_argument("--workers", type=int, default=None)
    a = p.parse_args(argv)
    run(a.source, a.out, a.target_games, a.max_scan, a.workers)


if __name__ == "__main__":
    sys.exit(main())
