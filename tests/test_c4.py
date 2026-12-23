import functools

import numpy as np
import pytest

from c4 import game
from c4.mcts import Search, rollout_evaluator
from c4.players import match, make_player, mirror
from c4.solver import Solver, winning_cells


# the 69 four-cell lines, built cell by cell (independent of the shift tricks under test)
LINES = [sum(1 << ((c + i * dc) * 7 + r + i * dr) for i in range(4))
         for c in range(7) for r in range(6) for dc, dr in ((1, 0), (0, 1), (1, 1), (1, -1))
         if 0 <= c + 3 * dc < 7 and 0 <= r + 3 * dr < 6]


def naive_win(stones):
    return any(stones & line == line for line in LINES)


def random_position(plies, rng):
    p, m = game.random_openings(1, plies, rng)
    return int(p[0]), int(m[0])


def board(columns):
    """Position after playing the given columns in order."""
    p, m = np.zeros(1, np.uint64), np.zeros(1, np.uint64)
    for c in columns:
        p, m, won = game.play(p, m, np.array([c]))
        assert not won[0]
    return p, m


def test_win_detection_matches_naive():
    rng = np.random.default_rng(0)
    stones = rng.integers(0, 2**63, 3000, dtype=np.uint64) & np.uint64(game.FULL)
    stones &= rng.integers(0, 2**63, 3000, dtype=np.uint64) | rng.integers(0, 2**63, 3000, dtype=np.uint64)
    expected = [naive_win(int(s)) for s in stones]
    assert 0.05 < np.mean(expected) < 0.95
    assert game.has_won(stones).tolist() == expected


def test_winning_cells_matches_naive():
    rng = np.random.default_rng(1)
    for _ in range(300):
        p, m = random_position(int(rng.integers(4, 30)), rng)
        empty = [b for c in range(7) for r in range(6) if not m >> (b := c * 7 + r) & 1]
        assert winning_cells(p, m) == sum(1 << b for b in empty if naive_win(p | 1 << b))


@pytest.mark.parametrize("columns, answer", [
    ([0, 6, 1, 6, 2, 5], 3),     # complete own row
    ([0, 0, 1, 1, 6, 2, 6], 3),  # block the opponent's row (played on row 0)
])
def test_mcts_finds_forced_move(columns, answer):
    p, m = board(columns)
    visits, _ = Search(rollout_evaluator(np.random.default_rng(0)), 600, c_puct=5.0).run(p, m)
    assert visits.sum() == 600
    assert visits[0].argmax() == answer


@functools.cache
def brute_force(p, m):
    if m == game.FULL:
        return 0
    best = -1
    for c in range(7):
        move = (m + (1 << c * 7)) & (0x3F << c * 7)
        if move:
            best = max(best, 1 if naive_win(p | move) else -brute_force(p ^ m, m | move))
        if best == 1:
            break
    return best


def test_solver_matches_brute_force():
    rng = np.random.default_rng(2)
    seen = set()
    for _ in range(120):
        p, m = random_position(int(rng.integers(34, 38)), rng)
        value = brute_force(p, m)
        seen.add(value)
        assert Solver().solve(p, m) == value
        assert max(Solver().move_values(p, m).values()) == value
    assert seen == {-1, 0, 1}


def test_solver_mirror_symmetry():
    rng = np.random.default_rng(3)
    for _ in range(20):
        p, m = random_position(26, rng)
        a, b = Solver().move_values(p, m), Solver().move_values(mirror(p), mirror(m))
        assert a == {6 - c: v for c, v in b.items()}


def test_search_is_independent_across_games():
    def uniform(p, m):
        legal = game.legal_moves(m)
        return legal / legal.sum(1, keepdims=True), (np.bitwise_count(p) % 3 - 1).astype(np.float32) / 2

    p, m = game.random_openings(5, 8, np.random.default_rng(4))
    together = Search(uniform, 80).run(p, m)[0]
    alone = np.concatenate([Search(uniform, 80).run(p[i:i + 1], m[i:i + 1])[0] for i in range(5)])
    assert np.array_equal(together, alone)


def test_match_pairs_colours():
    rng = np.random.default_rng(5)
    res = match(make_player(("alphabeta", 3), rng), make_player(("random",), rng), 20, rng)
    assert res.shape == (20, 2) and res.mean() > 0.85
