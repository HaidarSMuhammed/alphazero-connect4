"""PUCT tree search over many games at once, with trees stored as NumPy arrays.

Each simulation descends every tree by one path, so the new leaves of all games form one network
batch. No virtual loss is needed: each tree is searched sequentially.
"""
import numpy as np

from . import game


class Search:
    def __init__(self, evaluate, sims, c_puct=1.5):
        self.evaluate, self.sims, self.c = evaluate, sims, c_puct

    def run(self, pos, mask, rng=None, noise=0.0, alpha=1.0):
        """Search from non-terminal roots. Returns root visit counts (n, 7) and root values (n,)."""
        n, size = len(pos), self.sims + 1
        games = np.arange(n)
        child = np.full((n, size, 7), -1, np.int32)
        N = np.zeros((n, size, 7), np.float32)
        W = np.zeros((n, size, 7), np.float32)  # from the view of the player choosing the move
        P = np.zeros((n, size, 7), np.float32)
        boards = np.zeros((n, size), np.uint64), np.zeros((n, size), np.uint64)
        terminal = np.zeros((n, size), bool)
        term_value = np.zeros((n, size), np.float32)
        used = np.ones(n, np.int32)
        boards[0][:, 0], boards[1][:, 0] = pos, mask
        P[:, 0] = self.evaluate(pos, mask)[0]
        if noise:
            legal = game.legal_moves(mask)
            d = rng.gamma(alpha, size=(n, 7)) * legal
            P[:, 0] = (1 - noise) * P[:, 0] + noise * d / d.sum(1, keepdims=True)

        for _ in range(self.sims):
            node = np.zeros(n, np.int32)
            leaf_value = np.zeros(n, np.float32)
            path, expand = [], []
            active = games
            while len(active):
                at = node[active]
                visits = N[active, at]
                q = W[active, at] / np.maximum(visits, 1)
                u = self.c * P[active, at] * np.sqrt(visits.sum(1, keepdims=True) + 1) / (1 + visits)
                score = np.where(game.legal_moves(boards[1][active, at]), q + u, -np.inf)
                move = score.argmax(1)
                path.append((active, at, move))
                nxt = child[active, at, move]

                new = nxt < 0
                if new.any():
                    g, parent, col = active[new], at[new], move[new]
                    idx = used[g]
                    used[g] += 1
                    child[g, parent, col] = idx
                    p, m, won = game.play(boards[0][g, parent], boards[1][g, parent], col)
                    boards[0][g, idx], boards[1][g, idx] = p, m
                    done = won | (m == np.uint64(game.FULL))
                    terminal[g, idx] = done
                    term_value[g, idx] = np.where(won, -1.0, 0.0)
                    node[g] = idx
                    leaf_value[g] = term_value[g, idx]
                    expand.append((g[~done], idx[~done]))

                g, nxt = active[~new], nxt[~new]
                node[g] = nxt
                stop = terminal[g, nxt]
                leaf_value[g[stop]] = term_value[g[stop], nxt[stop]]
                active = g[~stop]

            if expand:
                g = np.concatenate([e[0] for e in expand])
                idx = np.concatenate([e[1] for e in expand])
                if len(g):
                    P[g, idx], leaf_value[g] = self.evaluate(boards[0][g, idx], boards[1][g, idx])

            value = leaf_value.copy()
            for g, at, move in reversed(path):
                value[g] = -value[g]
                N[g, at, move] += 1
                W[g, at, move] += value[g]

        return N[:, 0], W[:, 0].sum(1) / N[:, 0].sum(1)


def rollout_evaluator(rng):
    """Uniform priors and one uniformly random playout per leaf (the classical MCTS baseline)."""
    def evaluate(pos, mask):
        legal = game.legal_moves(mask)
        priors = legal / legal.sum(1, keepdims=True)
        value = np.zeros(len(pos), np.float32)
        p, m = pos.copy(), mask.copy()
        live = np.arange(len(pos))[mask != np.uint64(game.FULL)]
        sign = 1.0
        while len(live):
            col = (rng.random((len(live), 7)) * game.legal_moves(m[live])).argmax(1)
            p[live], m[live], won = game.play(p[live], m[live], col)
            value[live[won]] = sign
            live = live[~won & (m[live] != np.uint64(game.FULL))]
            sign = -sign
        return priors, value
    return evaluate
