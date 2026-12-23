"""Exact win/draw/loss alpha-beta solver, and a depth-limited alpha-beta player. Pure Python ints.

The solver only explores moves that do not lose at once, orders them by the number of threats
they create, and keeps lower/upper bounds in a transposition table.
"""
from .game import BOTTOM, FULL, H

ORDER = (3, 2, 4, 1, 5, 0, 6)
COLUMNS = tuple(0x3F << (c * H) for c in range(7))


def winning_cells(stones, mask):
    """Empty cells that would complete four for `stones`."""
    r = (stones << 1) & (stones << 2) & (stones << 3)
    for s in (H, H - 1, H + 1):
        p = (stones << s) & (stones << 2 * s)
        r |= p & (stones << 3 * s)
        r |= p & (stones >> s)
        p = (stones >> s) & (stones >> 2 * s)
        r |= p & (stones << s)
        r |= p & (stones >> 3 * s)
    return r & (FULL ^ mask)


class Budget(Exception):
    pass


class Solver:
    def __init__(self, max_nodes=None):
        self.table, self.nodes, self.max_nodes = {}, 0, max_nodes

    def solve(self, pos, mask):
        """+1, 0 or -1 for the side to move. The previous move must not have won."""
        if mask == FULL:
            return 0
        if winning_cells(pos, mask) & (mask + BOTTOM):
            return 1
        return self._search(pos, mask, -1, 1)

    def move_values(self, pos, mask):
        """{column: exact value of playing it} for the side to move."""
        out, possible = {}, (mask + BOTTOM) & FULL
        wins = winning_cells(pos, mask)
        for c in range(7):
            move = possible & COLUMNS[c]
            if move:
                out[c] = 1 if wins & move else -self.solve(pos ^ mask, mask | move)
        return out

    def _search(self, pos, mask, alpha, beta):
        # precondition: the side to move cannot win immediately
        self.nodes += 1
        if self.max_nodes and self.nodes > self.max_nodes:
            raise Budget
        possible = (mask + BOTTOM) & FULL
        threats = winning_cells(pos ^ mask, mask)
        forced = possible & threats
        if forced:
            if forced & (forced - 1):
                return -1
            possible = forced
        possible &= ~(threats >> 1)  # never play directly under an opponent threat
        if not possible:
            return -1
        if mask.bit_count() >= 40:
            return 0
        key = pos + mask
        lo, hi = self.table.get(key, (-1, 1))
        alpha, beta = max(alpha, lo), min(beta, hi)
        if alpha >= beta:
            return lo if lo >= beta else hi
        moves = []
        for c in ORDER:
            move = possible & COLUMNS[c]
            if move:
                moves.append((winning_cells(pos | move, mask | move).bit_count(), move))
        moves.sort(key=lambda t: -t[0])
        start, best = alpha, -1
        for _, move in moves:
            score = -self._search(pos ^ mask, mask | move, -beta, -alpha)
            if score > best:
                best = score
                alpha = max(alpha, score)
                if alpha >= beta:
                    break
        if best <= start:
            self.table[key] = (lo, best)
        elif best >= beta:
            self.table[key] = (best, hi)
        else:
            self.table[key] = (best, best)
        return best


def heuristic(pos, mask):
    opp = pos ^ mask
    centre = COLUMNS[3]
    return (10 * (winning_cells(pos, mask).bit_count() - winning_cells(opp, mask).bit_count())
            + (pos & centre).bit_count() - (opp & centre).bit_count())


def negamax(pos, mask, depth, alpha, beta):
    possible = (mask + BOTTOM) & FULL
    if winning_cells(pos, mask) & possible:
        return 10000 + depth
    if not possible:
        return 0
    for c in ORDER:
        move = possible & COLUMNS[c]
        if not move:
            continue
        if depth == 1:
            score = -heuristic(pos ^ mask, mask | move)
        else:
            score = -negamax(pos ^ mask, mask | move, depth - 1, -beta, -alpha)
        if score >= beta:
            return score
        alpha = max(alpha, score)
    return alpha


def alphabeta_move(pos, mask, depth, rng):
    """Best move at fixed depth, ties broken at random."""
    possible = (mask + BOTTOM) & FULL
    wins = winning_cells(pos, mask) & possible
    scores = {}
    for c in ORDER:
        move = possible & COLUMNS[c]
        if not move:
            continue
        if wins & move:
            return c
        if depth == 1:
            scores[c] = -heuristic(pos ^ mask, mask | move)
        else:
            scores[c] = -negamax(pos ^ mask, mask | move, depth - 1, -100000, 100000)
    best = max(scores.values())
    return int(rng.choice([c for c, s in scores.items() if s == best]))
