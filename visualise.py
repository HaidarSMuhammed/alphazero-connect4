"""Rebuild the figures and the hero animation from results/.

The two games in the hero are stored in results/hero_games.json; delete that file to replay them
with results/model.pt (a few minutes, mostly the exact solver).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from c4 import game, style
from c4.mcts import Search
from c4.net import Net, evaluator
from c4.players import PHASES
from c4.solver import Budget, Solver, alphabeta_move

OUT = Path("results")
SIMS, DEPTH, SEED = 400, 6, 3000


def play_game(net_eval, opening, network_first, rng):
    """Network + search against alpha-beta from `opening`, with exact verdicts where affordable."""
    search, solver = Search(net_eval, SIMS), Solver()
    pos, mask = opening[0].copy(), opening[1].copy()
    moves, ours = [], network_first
    while True:
        p, m = int(pos[0]), int(mask[0])
        row = {"network": ours}
        if ours:
            visits = search.run(pos, mask)[0][0]
            col = int((visits + 0.5 * rng.random(7) * (visits > 0)).argmax())
            row["visits"] = (visits / visits.sum()).round(4).tolist()
            if m.bit_count() >= 10:
                solver.nodes, solver.max_nodes = 0, 2_000_000
                try:
                    values = solver.move_values(p, m)
                    row["value"], row["chosen"] = max(values.values()), values[col]
                except Budget:
                    pass
        else:
            col = alphabeta_move(p, m, DEPTH, rng)
        row["col"] = col
        moves.append(row)
        print(f"ply {m.bit_count():2d} {'network' if ours else 'alphabeta'} -> {col}", flush=True)
        pos, mask, won = game.play(pos, mask, np.array([col]))
        if won[0]:
            return {"moves": moves, "result": "win" if ours else "loss"}
        if int(mask[0]) == game.FULL:
            return {"moves": moves, "result": "draw"}
        ours = not ours


def hero_games():
    path = OUT / "hero_games.json"
    if path.exists():
        return json.loads(path.read_text())
    torch.set_num_threads(2)
    net = Net()
    net.load_state_dict(torch.load(OUT / "model.pt", weights_only=True))
    # the first opening of the evaluation matches, so it is not picked by outcome
    op, om = game.random_openings(100, 4, np.random.default_rng(SEED))
    opening = op[:1], om[:1]
    stones, turn = [], 0
    bits = int(om[0])
    for c in range(7):
        for r in range(6):
            if bits >> (c * 7 + r) & 1:
                stones.append([c, r, int(bool(int(op[0]) >> (c * 7 + r) & 1))])  # 1 = first player
    data = {"opening": stones,
            "games": [play_game(evaluator(net), opening, first, np.random.default_rng(SEED))
                      for first in (True, False)]}
    path.write_text(json.dumps(data))
    return data


def font(size, bold=False):
    prop = font_manager.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal")
    return ImageFont.truetype(font_manager.findfont(prop), size)


class Canvas:
    """Draws in 960 x 600 logical coordinates at 2x resolution."""

    def __init__(self):
        self.im = Image.new("RGB", (1920, 1200), style.BG)
        self.d = ImageDraw.Draw(self.im)

    def text(self, x, y, s, size, fill=style.TEXT, bold=False, anchor="mm"):
        self.d.text((2 * x, 2 * y), s, font=font(2 * size, bold), fill=fill, anchor=anchor)

    def rect(self, box, fill, radius=0):
        self.d.rounded_rectangle([2 * v for v in box], 2 * radius, fill=fill)

    def disc(self, x, y, r, fill, outline=None, width=0):
        self.d.ellipse([2 * (x - r), 2 * (y - r), 2 * (x + r), 2 * (y + r)], fill=fill, outline=outline,
                       width=2 * width)


def winning_line(cells):
    for (c, r), who in cells.items():
        for dc, dr in ((1, 0), (0, 1), (1, 1), (1, -1)):
            line = [(c + i * dc, r + i * dr) for i in range(4)]
            if all(cells.get(x) == who for x in line):
                return line
    return []


CELL, TOP = 52, 188


def draw_board(cv, x0, data, index, t, phase):
    """Board `index` with `t` moves completed; phase < 1 animates the fall of move t."""
    g = data["games"][index]
    network_first = index == 0
    network_colour = 1 if network_first else 0  # which stone owner is the network
    moves = g["moves"]
    cells = {(c, r): who for c, r, who in data["opening"]}
    player = 1  # an even number of opening stones: the first player moves next
    heights = [sum((c, r) in cells for r in range(6)) for c in range(7)]
    falling = None
    for i, mv in enumerate(moves[:t + 1]):
        c, r = mv["col"], heights[mv["col"]]
        if i < t:
            cells[c, r] = player
            heights[c] += 1
        elif phase is not None:
            falling = (c, r, player)
        player ^= 1
    cx = lambda c: x0 + CELL * c + CELL / 2
    cy = lambda r: TOP + CELL * (5 - r) + CELL / 2
    colour = lambda who: style.BLUE if who == network_colour else style.ORANGE

    cv.text(x0 + 182, 72, "Network moves first" if network_first else "Alpha-beta moves first", 15, bold=True)
    shown = [mv for mv in moves[:t + 1] if mv["network"]]
    if shown:
        for c, share in enumerate(shown[-1]["visits"]):
            h = 50 * share
            cv.rect((cx(c) - 14, 174 - h - 1, cx(c) + 14, 174), style.BLUE, 2)
            if share >= 0.05:
                cv.text(cx(c), 165 - h, f"{share:.0%}", 11, style.MUTED)
    cv.text(x0, 94, "search visits per column", 11, style.MUTED, anchor="lm")
    cv.rect((x0 - 4, TOP - 4, x0 + 7 * CELL + 4, TOP + 6 * CELL + 4), "#1b222c", 10)
    for c in range(7):
        for r in range(6):
            cv.disc(cx(c), cy(r), 21, style.BG)
    for (c, r), who in cells.items():
        cv.disc(cx(c), cy(r), 21, colour(who))
    if falling:
        c, r, who = falling
        cv.disc(cx(c), cy(5) + (cy(r) - cy(5)) * phase ** 2, 21, colour(who))

    done = t >= len(moves)
    for c, r in winning_line(cells):
        cv.disc(cx(c), cy(r), 21, None, style.TEXT, 3)

    verdicts = [mv for mv in moves[:t] if "value" in mv]
    y = TOP + 6 * CELL + 20
    if verdicts:
        v = verdicts[-1]
        name = {1: "won", 0: "drawn", -1: "lost"}[v["value"]]
        cv.text(x0 + 182, y, f"solver: position is {name} for the network", 13, style.MUTED)
        errors = sum(mv["chosen"] < mv["value"] for mv in verdicts)
        cv.text(x0 + 182, y + 19, f"network moves from ply 10 that gave away value: {errors}", 12,
                "#eb6263" if errors else style.MUTED)
    else:
        cv.text(x0 + 182, y, "solver: scoring starts at ply 10", 13, style.MUTED)
    if done:
        label, col = {"win": ("Network + search wins", "#0aac23"), "loss": ("Alpha-beta wins", "#eb6263"),
                      "draw": ("Draw", style.MUTED)}[g["result"]]
        cv.text(x0 + 182, y + 41, label, 17, col, bold=True)


def frame(data, score, t, phase):
    cv = Canvas()
    cv.text(480, 22, "Self-taught network with search vs depth-6 alpha-beta, same opening, colours swapped",
            17, bold=True)
    cv.disc(250, 48, 7, style.BLUE)
    cv.text(263, 48, f"network + {SIMS}-simulation search", 12, anchor="lm")
    cv.disc(560, 48, 7, style.ORANGE)
    cv.text(573, 48, f"alpha-beta, depth {DEPTH}", 12, anchor="lm")
    for i, x0 in enumerate((58, 538)):
        draw_board(cv, x0, data, i, min(t, len(data["games"][i]["moves"])),
                   phase if t < len(data["games"][i]["moves"]) else None)
    cv.text(480, 586, f"Over 200 evaluation games: score {score['score']:.3f}, 95% CI "
            f"[{score['ci95'][0]:.3f}, {score['ci95'][1]:.3f}] ({score['wins']} wins, {score['draws']} draws, "
            f"{score['losses']} losses)", 12, style.MUTED)
    return cv.im


def hero(metrics):
    data = hero_games()
    score = metrics["matches"][f"search-{SIMS}"][f"alphabeta-{DEPTH}"]
    longest = max(len(g["moves"]) for g in data["games"])
    frames, durations = [], []
    step = min(280, int(9500 / longest)) // 4
    for t in range(longest):
        for phase in (0.0, 0.5, 0.8, 1.0):
            frames.append(frame(data, score, t, phase))
            durations.append(max(50, step // 10 * 10))
    final = frame(data, score, longest, None)
    final.save(OUT / "hero.png", optimize=True)
    frames.append(final)
    durations.append(2000)
    small = [f.resize((960, 600), Image.LANCZOS) for f in frames]
    palette = small[-1].quantize(128, method=Image.MEDIANCUT)
    small = [f.quantize(palette=palette, dither=Image.NONE) for f in small]
    small[0].save(OUT / "hero.gif", save_all=True, append_images=small[1:], duration=durations, loop=0,
                  optimize=True)


def charts(metrics):
    style.use()
    probes = metrics["over_iterations"]
    x = [r["games"] / 1000 for r in probes]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    sims = metrics["config"]["probe_sims"]
    for key, label, colour, ls in (("search", f"with search ({sims} sims)", style.BLUE, "-"),
                                   ("raw", "raw policy", style.GREY, "--")):
        y = [r[key]["accuracy"] for r in probes]
        ax[0].plot(x, y, ls, c=colour, marker="o", ms=3)
        ax[0].annotate(label, (x[-1], y[-1]), xytext=(0, -14), textcoords="offset points", ha="right",
                       color=colour, fontsize=10)
    ax[0].set(xlabel="self-play games (thousands)", title="Exact move accuracy", ylim=(0.3, 1.02))
    score = [r["vs_alphabeta4"]["score"] for r in probes]
    ci = np.array([r["vs_alphabeta4"]["ci95"] for r in probes])
    ax[1].plot(x, score, "o-", c=style.BLUE, ms=3)
    ax[1].fill_between(x, ci[:, 0], ci[:, 1], color=style.BLUE, alpha=0.2, lw=0)
    ax[1].axhline(0.5, c=style.GREY, lw=1, ls=":")
    ax[1].set(xlabel="self-play games (thousands)", title="Score vs depth-4 alpha-beta", ylim=(0, 1.02))
    fig.tight_layout(w_pad=3)
    fig.savefig(OUT / "strength.png")
    plt.close(fig)

    shown = (("search-400", "network + search 400", style.BLUE), ("raw", "raw network", style.GREY),
             ("alphabeta-6", "alpha-beta depth 6", style.ORANGE), ("mcts-1600", "pure MCTS 1600", style.AQUA))
    shown = [x for x in shown if x[0] in metrics["solver_test"]]  # reduced runs have fewer players
    fig, ax = plt.subplots(figsize=(10, 4.2))
    width = 0.2
    for i, (key, label, colour) in enumerate(shown):
        y = [metrics["solver_test"][key][p]["accuracy"] for p in PHASES]
        bars = ax.bar(np.arange(len(PHASES)) + (i - 1.5) * width, y, width - 0.02, color=colour, label=label)
        ax.bar_label(bars, fmt="%.3f", fontsize=9, color=style.TEXT, padding=2)
    rand = [metrics["solver_test"]["random"][p]["accuracy"] for p in PHASES]
    ax.hlines(rand, np.arange(len(PHASES)) - 0.4, np.arange(len(PHASES)) + 0.4, colors=style.TEXT,
              linestyles=":", label="random move")
    ax.set_xticks(np.arange(len(PHASES)), list(PHASES))
    ax.set_ylim(0, 1.08)
    ax.grid(axis="x", visible=False)
    ax.set_title("Exact move accuracy by game phase", pad=34)
    ax.legend(ncols=5, loc="lower left", bbox_to_anchor=(-0.01, 1.0), fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "phase_accuracy.png")
    plt.close(fig)


if __name__ == "__main__":
    metrics = json.loads((OUT / "metrics.json").read_text())
    charts(metrics)
    hero(metrics)  # needs the default evaluation settings
