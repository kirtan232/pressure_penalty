"""Synthetic Lichess-style PGN generator, ONLY for testing the pipeline code.

Moves are random legal moves; evaluations and clocks are simulated so that weaker
players lose more centipawns and everyone loses more under time pressure (a planted
effect). Results computed on this data say nothing about real chess. Their only use is
to check that the pipeline runs end to end and recovers an effect we know is there.
"""
import argparse
import io
import math
import random

import chess
import zstandard

from . import common as C

TIME_CONTROLS = ["180+2", "300+0", "300+3", "600+0", "600+5", "900+10"]


def mean_cp_loss(elo, pressure):
    base = 110.0 * math.exp(-(elo - 800) / 1100.0)              # ~110 at 800, ~26 at 2400
    mult = 1.0 + (0.9 - 0.5 * (elo - 800) / 1600.0) if pressure else 1.0   # 1.9x -> 1.4x
    return base * mult


def fmt_clock(s):
    s = max(0, int(s))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def fmt_eval(cp):
    if abs(cp) >= 950:
        n = random.randint(1, 6)
        return f"#{n}" if cp > 0 else f"#-{n}"
    return f"{cp / 100:.2f}"


def make_game(rng, players, gid, analyzed):
    (wn, we), (bn, be) = rng.sample(players, 2)
    tc = rng.choice(TIME_CONTROLS)
    base, inc = (int(x) for x in tc.split("+"))
    budget = {chess.WHITE: rng.uniform(12, 40), chess.BLACK: rng.uniform(12, 40)}
    clk = {chess.WHITE: float(base), chess.BLACK: float(base)}
    elo = {chess.WHITE: we, chess.BLACK: be}
    board = chess.Board()
    ev = float(C.START_EVAL_CP)
    n_plies = rng.randint(60, 150)
    parts, result, term = [], None, "Normal"
    for ply in range(n_plies):
        moves = list(board.legal_moves)
        if not moves:
            break
        mover = board.turn
        caps = [m for m in moves if board.is_capture(m)]
        mv = rng.choice(caps) if caps and rng.random() < 0.35 else rng.choice(moves)
        san = board.san(mv)
        pressure = clk[mover] / base < C.PRESSURE_FRAC
        think = rng.expovariate(1.0 / max(clk[mover] / budget[mover], 0.3)) if ply >= 2 else 0
        clk[mover] = clk[mover] - think + (inc if ply >= 2 else 0)
        loss = rng.expovariate(1.0 / mean_cp_loss(elo[mover], pressure))
        gain = rng.expovariate(1.0 / 8.0)
        sign = 1 if mover == chess.WHITE else -1
        ev = max(-C.CP_CLIP, min(C.CP_CLIP, ev + sign * (gain - loss)))
        board.push(mv)
        num = f"{ply // 2 + 1}. " if mover == chess.WHITE else f"{ply // 2 + 1}... "
        if clk[mover] <= 0:
            clk[mover] = 0
            parts.append(f"{num}{san} {{ [%clk {fmt_clock(0)}] }}" if not analyzed else
                         f"{num}{san} {{ [%eval {fmt_eval(ev)}] [%clk {fmt_clock(0)}] }}")
            result, term = ("0-1" if mover == chess.WHITE else "1-0"), "Time forfeit"
            break
        body = f"[%eval {fmt_eval(ev)}] [%clk {fmt_clock(clk[mover])}]" if analyzed \
            else f"[%clk {fmt_clock(clk[mover])}]"
        parts.append(f"{num}{san} {{ {body} }}")
    if result is None:
        result = "1-0" if ev > 150 else "0-1" if ev < -150 else "1/2-1/2"
    speed = C.tc_category(base, inc).capitalize()
    hdr = [
        f'[Event "Rated {speed} game"]', f'[Site "https://lichess.org/{gid}"]',
        '[Date "2026.08.15"]', f'[White "{wn}"]', f'[Black "{bn}"]', f'[Result "{result}"]',
        '[UTCDate "2026.08.15"]', '[UTCTime "12:00:00"]', f'[WhiteElo "{we}"]',
        f'[BlackElo "{be}"]', '[ECO "A00"]', '[Opening "Synthetic Opening"]',
        f'[TimeControl "{tc}"]', f'[Termination "{term}"]',
    ]
    return "\n".join(hdr) + "\n\n" + " ".join(parts) + f" {result}\n\n"


def generate(path, n_games=8000, analyzed_frac=0.35, n_players=2500, seed=7):
    rng = random.Random(seed)
    random.seed(seed)
    players = [(f"synth_player_{i:05d}", int(min(2399, max(800, rng.gauss(1550, 380)))))
               for i in range(n_players)]
    cctx = zstandard.ZstdCompressor(level=3)
    with open(path, "wb") as fh, cctx.stream_writer(fh) as zw:
        w = io.TextIOWrapper(zw, encoding="utf-8")
        for i in range(n_games):
            gid = f"s{i:07d}"
            w.write(make_game(rng, players, gid, rng.random() < analyzed_frac))
        w.flush()
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="synthetic_sample.pgn.zst")
    p.add_argument("--games", type=int, default=8000)
    a = p.parse_args()
    print(generate(a.out, a.games))
