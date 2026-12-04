"""Shared constants and helpers for the Pressure Penalty pipeline.

All definitions that the report depends on live here, so the proposal, the code and
the write-up never drift apart.
"""
import math

# ---------------------------------------------------------------- study definitions
RATING_MIN, RATING_MAX = 800, 2400            # both players must be in this range
BAND_WIDTH = 200                               # rating bands: 800-999, 1000-1199, ...
BANDS = list(range(RATING_MIN, RATING_MAX, BAND_WIDTH))
MIN_FULL_MOVES = 20                            # games shorter than this are dropped
PRESSURE_FRAC = 0.10                           # "time pressure" = <10% of base time left
CP_CLIP = 1000                                 # evals (incl. mate) clipped to +/-1000 cp
START_EVAL_CP = 20                             # eval of the starting position (white POV)

# move-quality labels (centipawn loss from the mover's point of view)
INACCURACY_CP, MISTAKE_CP, BLUNDER_CP = 50, 100, 300   # "significant mistake" = >=100 cp
# Lichess-style labels on the 0-100 win% scale (robust in already-decided positions)
WP_INACCURACY, WP_MISTAKE, WP_BLUNDER = 5.0, 10.0, 15.0

# game phase (decided from the position BEFORE the move)
OPENING_PLIES = 20                             # first 10 full moves
ENDGAME_NPM = 13                               # total non-pawn material (pawn units) <= 13
PIECE_VALUES = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}   # chess.PAWN..KING


# windows of consecutive moves by one player, used to estimate "playing strength"
WIN_MIN, WIN_MAX = 5, 15
SPLIT_SEED = "pressure-penalty-v1"


def split_of(player: str) -> str:
    """Deterministic 70/15/15 train/val/test split by player username.

    Every game-side of a player lands in the same split, so models are always tested
    on people they have never seen.
    """
    import hashlib
    h = int(hashlib.md5((SPLIT_SEED + player).encode()).hexdigest()[:8], 16) % 100
    return "train" if h < 70 else "val" if h < 85 else "test"


def band_of(rating: float) -> int:
    """Lower edge of the 200-point band a rating falls in (e.g. 1437 -> 1400)."""
    b = int(rating // BAND_WIDTH * BAND_WIDTH)
    return min(max(b, RATING_MIN), RATING_MAX - BAND_WIDTH)


def band_label(b: int) -> str:
    return f"{b}-{b + BAND_WIDTH - 1}"


def tc_category(base_s: int, inc_s: int) -> str:
    """Lichess speed category from estimated game duration = base + 40 * increment."""
    est = base_s + 40 * inc_s
    if est < 29:
        return "ultrabullet"
    if est < 179:
        return "bullet"
    if est < 479:
        return "blitz"
    if est < 1499:
        return "rapid"
    return "classical"


def win_pct(cp: float) -> float:
    """Lichess win-probability (0-100) for a white-POV centipawn eval."""
    cp = max(-CP_CLIP, min(CP_CLIP, cp))
    return 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-0.00368208 * cp)) - 1.0)


def parse_eval(tok: str):
    """'0.17' -> 17 cp ; '#-3' -> -1000 ; returns white-POV cp clipped, or None."""
    tok = tok.strip()
    if not tok:
        return None
    if tok.startswith("#"):
        n = tok[1:]
        return -CP_CLIP if n.startswith("-") else CP_CLIP
    try:
        cp = float(tok) * 100.0
    except ValueError:
        return None
    return max(-CP_CLIP, min(CP_CLIP, cp))


def parse_clock(tok: str):
    """'0:02:57' or '0:02:57.3' -> seconds (float)."""
    try:
        h, m, s = tok.strip().split(":")
        return int(h) * 3600 + int(m) * 60 + float(s)
    except ValueError:
        return None
