"""Batched players, matches from randomised openings, and solver-labelled position sets."""
import numpy as np

from . import game
from .mcts import Search, rollout_evaluator
from .solver import Budget, Solver, alphabeta_move

PHASES = {"ply 10-17": (10, 18), "ply 18-25": (18, 26), "ply 26-39": (26, 40)}


def make_player(spec, rng, net_eval=None):
    """spec: ("random",), ("alphabeta", depth), ("mcts", sims), ("raw",) or ("search", sims)."""
    kind = spec[0]
    if kind == "random":
        return lambda p, m: (rng.random((len(p), 7)) * game.legal_moves(m)).argmax(1)
    if kind == "alphabeta":
        return lambda p, m: np.array([alphabeta_move(int(a), int(b), spec[1], rng) for a, b in zip(p, m)])
    if kind == "raw":
        return lambda p, m: net_eval(p, m)[0].argmax(1)
    search = Search(net_eval, spec[1]) if kind == "search" else Search(rollout_evaluator(rng), spec[1], c_puct=5.0)

    def act(p, m):
        visits = search.run(p, m)[0]
        return (visits + 0.5 * rng.random(visits.shape) * game.legal_moves(m)).argmax(1)

    return act


def match(a, b, openings, rng, opening_plies=4):
    """Play every opening twice with colours swapped. Returns a's results (openings, 2) in {1, 0.5, 0}."""
    op, om = game.random_openings(openings, opening_plies, rng)
    pos, mask = np.repeat(op, 2), np.repeat(om, 2)
    a_turn = np.tile([True, False], openings)
    result = np.full(2 * openings, 0.5)
    live = np.arange(2 * openings)
    while len(live):
        col = np.zeros(len(live), np.int64)
        for player, sel in ((a, a_turn[live]), (b, ~a_turn[live])):
            if sel.any():
                col[sel] = player(pos[live][sel], mask[live][sel])
        assert game.legal_moves(mask[live])[np.arange(len(live)), col].all()
        pos[live], mask[live], won = game.play(pos[live], mask[live], col)
        result[live[won]] = a_turn[live[won]]
        live = live[~won & (mask[live] != np.uint64(game.FULL))]
        a_turn[live] = ~a_turn[live]
    return result.reshape(openings, 2)


def match_summary(results, rng, boot=4000):
    """Score (win = 1, draw = 0.5) with a 95% bootstrap interval over opening pairs."""
    pairs = results.mean(1)
    means = pairs[rng.integers(len(pairs), size=(boot, len(pairs)))].mean(1)
    return {"score": float(pairs.mean()), "ci95": np.quantile(means, [0.025, 0.975]).tolist(),
            "wins": int((results == 1).sum()), "draws": int((results == 0.5).sum()),
            "losses": int((results == 0).sum())}


def candidate_positions(count, seed):
    """Positions from depth-3 alpha-beta games with 25% random moves, independent of the network.

    At most one position per game and phase; mirror images count as duplicates.
    """
    rng = np.random.default_rng(seed)
    out, seen = {k: [] for k in PHASES}, set()
    while any(len(v) < count for v in out.values()):
        pos, mask = np.zeros(1, np.uint64), np.zeros(1, np.uint64)
        history = []
        for ply in range(42):
            history.append((int(pos[0]), int(mask[0])))
            if rng.random() < 0.25:
                col = make_player(("random",), rng)(pos, mask)
            else:
                col = np.array([alphabeta_move(*history[-1], 3, rng)])
            pos, mask, won = game.play(pos, mask, col)
            if won[0]:
                break
        for name, (lo, hi) in PHASES.items():
            if len(history) > lo and len(out[name]) < count:
                p, m = history[rng.integers(lo, min(hi, len(history)))]
                key = min(p + m, mirror(p) + mirror(m))
                if key not in seen:
                    seen.add(key)
                    out[name].append((p, m))
    return out


def mirror(board):
    return sum(((board >> (c * game.H)) & 0x7F) << ((6 - c) * game.H) for c in range(7))


def label(task):
    """Exact value of every legal move, or None if the node budget runs out."""
    (p, m), max_nodes = task
    try:
        return Solver(max_nodes).move_values(p, m)
    except Budget:
        return None
