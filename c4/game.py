"""Connect Four on 64-bit bitboards. Bit index is col * 7 + row; the 7th bit of each column is a guard.

A state is (pos, mask): the stones of the side to move and all stones. Every function works on
Python ints and, unless noted, element-wise on NumPy uint64 arrays.
"""
import numpy as np

ROWS, COLS, H = 6, 7, 7
BOTTOM = sum(1 << (c * H) for c in range(COLS))
FULL = BOTTOM * ((1 << ROWS) - 1)
BOTTOM_COL = np.array([1 << (c * H) for c in range(COLS)], dtype=np.uint64)
TOP_COL = np.array([1 << (c * H + ROWS - 1) for c in range(COLS)], dtype=np.uint64)
# (row, col) -> bit index, used to unpack boards into network input planes
BITS = np.array([[c * H + r for c in range(COLS)] for r in range(ROWS)], dtype=np.uint64)
SHIFTS = tuple(np.uint64(s) for s in (1, H - 1, H, H + 1))


def has_won(stones):
    """Four in a row anywhere (arrays only)."""
    out = np.zeros(stones.shape, dtype=bool)
    for s in SHIFTS:
        m = stones & (stones >> s)
        out |= (m & (m >> (s + s))) != 0
    return out


def legal_moves(mask):
    """(n,) masks -> (n, 7) booleans."""
    return (mask[:, None] & TOP_COL) == 0


def play(pos, mask, col):
    """Apply one move per board. Returns the new (pos, mask) from the opponent's view and a win flag."""
    new_mask = mask | (mask + BOTTOM_COL[col])
    new_pos = pos ^ mask
    return new_pos, new_mask, has_won(new_pos ^ new_mask)


def to_planes(pos, mask):
    """(n, 3, 6, 7): own stones, opponent stones, and whether the side to move started the game."""
    own = (pos[:, None, None] >> BITS) & np.uint64(1)
    opp = ((pos ^ mask)[:, None, None] >> BITS) & np.uint64(1)
    first = (np.bitwise_count(mask) % 2 == 0)[:, None, None]
    return np.stack([own, opp, np.broadcast_to(first, own.shape)], 1).astype(np.float32)


def random_openings(n, plies, rng):
    """`n` non-terminal positions reached by `plies` uniform random moves (finished games are rejected)."""
    pos, mask = np.zeros(0, np.uint64), np.zeros(0, np.uint64)
    while len(pos) < n:
        p, m = np.zeros(max(n, 256), np.uint64), np.zeros(max(n, 256), np.uint64)
        for _ in range(plies):
            col = (rng.random((len(p), COLS)) * legal_moves(m)).argmax(1)
            p, m, won = play(p, m, col)
            p, m = p[~won], m[~won]
        pos, mask = np.concatenate([pos, p])[:n], np.concatenate([mask, m])[:n]
    return pos, mask
