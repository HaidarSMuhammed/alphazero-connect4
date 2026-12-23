"""AlphaZero self-play training on Connect Four, then evaluation against an exact solver and baselines."""
import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from c4 import game
from c4.mcts import Search
from c4.net import Net, evaluator
from c4.players import candidate_positions, label, make_player, match, match_summary
from visualise import charts

OUT, DATA = Path("results"), Path("data")


def init_worker():
    torch.set_num_threads(1)


def load_net(state, a):
    net = Net(a.channels, a.blocks)
    net.load_state_dict(state)
    return net


def self_play(task):
    """Play `n` games in lockstep. Returns (pos, mask, visit policy, value target) arrays."""
    state, a, n, seed = task
    rng = np.random.default_rng(seed)
    search = Search(evaluator(load_net(state, a)), a.sims)
    pos, mask = np.zeros(n, np.uint64), np.zeros(n, np.uint64)
    live, records, outcome = np.arange(n), [], np.zeros(n)
    for ply in range(42):
        visits, q = search.run(pos[live], mask[live], rng, noise=0.25)
        pi = visits / visits.sum(1, keepdims=True)
        records.append((live, pos[live], mask[live], pi, q))
        # temperature 1 for the opening moves, greedy afterwards
        greedy = (visits + 0.5 * rng.random(visits.shape) * (visits > 0)).argmax(1)
        sampled = (pi.cumsum(1) > rng.random((len(live), 1)) * 0.999999).argmax(1)
        col = sampled if ply < a.temp_plies else greedy
        pos[live], mask[live], won = game.play(pos[live], mask[live], col)
        outcome[live[won]] = 1 if ply % 2 == 0 else -1  # from the first player's view
        live = live[~won & (mask[live] != np.uint64(game.FULL))]
        if not len(live):
            break
    ps, ms, pis, vs = [], [], [], []
    for ply, (ids, p, m, pi, q) in enumerate(records):
        z = outcome[ids] * (1 if ply % 2 == 0 else -1)
        ps.append(p), ms.append(m), pis.append(pi), vs.append((z + q) / 2)
    return (np.concatenate(ps), np.concatenate(ms), np.concatenate(pis).astype(np.float32),
            np.concatenate(vs).astype(np.float32))


def fit(net, opt, buf, steps, batch, rng):
    net.train()
    pos, mask, pi, v = buf
    totals = np.zeros(2)
    for _ in range(steps):
        i = rng.integers(len(pos), size=batch)
        x, target = game.to_planes(pos[i], mask[i]), pi[i].copy()
        flip = rng.random(batch) < 0.5  # left-right mirror augmentation
        x[flip], target[flip] = x[flip][..., ::-1], target[flip][:, ::-1]
        logits, value = net(torch.from_numpy(x))
        lp = -(torch.from_numpy(target) * logits.log_softmax(1)).sum(1).mean()
        lv = torch.nn.functional.mse_loss(value, torch.from_numpy(v[i]))
        opt.zero_grad()
        (lp + lv).backward()
        opt.step()
        totals += (lp.item(), lv.item())
    return totals / steps


def train(a, pool):
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    net = Net(a.channels, a.blocks)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    buf = [np.zeros(0, np.uint64), np.zeros(0, np.uint64), np.zeros((0, 7), np.float32), np.zeros(0, np.float32)]
    history, used = [], 0.0
    ckpt = DATA / "train_state.pt"
    if a.resume and ckpt.exists():
        s = torch.load(ckpt, weights_only=False)
        net.load_state_dict(s["net"]), opt.load_state_dict(s["opt"])
        buf, history, used = s["buf"], s["history"], s["history"][-1]["minutes"]
    else:
        torch.save(net.state_dict(), DATA / "iter_000.pt")
    start = time.time() - 60 * used
    it = len(history)
    while it < a.iterations and (time.time() - start) / 60 < a.train_minutes:
        it += 1
        t = time.time()
        state = {k: v.clone() for k, v in net.state_dict().items()}
        per = a.games // a.workers
        parts = pool.map(self_play, [(state, a, per, a.seed * 100000 + it * 100 + w) for w in range(a.workers)])
        new = [np.concatenate(c) for c in zip(*parts)]
        # sliding window that widens with the iteration count, so early weak games are dropped sooner
        window = int(len(new[0]) * min(a.window, 2 + it // 3))
        buf = [np.concatenate([old, x])[-window:] for old, x in zip(buf, new)]
        t_play = time.time() - t
        frac = max((time.time() - start) / 60 / a.train_minutes, it / a.iterations)
        opt.param_groups[0]["lr"] = a.lr * (1.0 if frac < 0.6 else 0.3 if frac < 0.85 else 0.1)
        steps = max(1, int(a.reuse * len(new[0]) / a.batch))
        lp, lv = fit(net, opt, buf, steps, a.batch, rng)
        history.append({"iteration": it, "games": it * per * a.workers, "positions": len(new[0]),
                        "policy_loss": lp, "value_loss": lv, "minutes": (time.time() - start) / 60})
        torch.save(net.state_dict(), DATA / f"iter_{it:03d}.pt")
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "buf": buf, "history": history}, ckpt)
        torch.save(net.state_dict(), OUT / "model.pt")
        (OUT / "history.json").write_text(json.dumps(history, indent=1))
        print(f"iter {it:3d} positions {len(new[0])} policy {lp:.3f} value {lv:.3f} "
              f"self-play {t_play:.0f}s fit {time.time()-t-t_play:.0f}s total {history[-1]['minutes']:.1f}min",
              flush=True)
    return net, history


def solved_positions(pool, per_phase, seed, max_nodes):
    """Label positions with exact move values; positions over the node budget are dropped and counted."""
    cands = candidate_positions(per_phase, seed)
    out = {}
    for name, positions in cands.items():
        t = time.time()
        labels = pool.map(label, [(p, max_nodes) for p in positions], chunksize=1)
        kept = [(p, l) for p, l in zip(positions, labels) if l is not None]
        pos = np.array([p[0] for p, _ in kept], np.uint64)
        mask = np.array([p[1] for p, _ in kept], np.uint64)
        values = np.full((len(kept), 7), -2)
        for i, (_, l) in enumerate(kept):
            values[i, list(l)] = list(l.values())
        out[name] = {"pos": pos, "mask": mask, "values": values, "dropped": len(positions) - len(kept)}
        print(f"solved {name}: {len(kept)}/{len(positions)} in {time.time()-t:.0f}s", flush=True)
    return out


def accuracy(task):
    """Move accuracy and value error of one player on one solved set.

    Accuracy counts positions where the legal moves differ in value; a move is correct if it keeps
    the exact game value. Value error uses every position.
    """
    spec, state, a, data, seed = task
    rng = np.random.default_rng(seed)
    pos, mask, values = data["pos"], data["mask"], data["values"]
    best = values.max(1)
    decisive = np.where(values == -2, best[:, None], values).min(1) < best
    net_eval = evaluator(load_net(state, a)) if state is not None else None
    estimate = None
    if spec[0] == "raw":
        priors, estimate = net_eval(pos, mask)
        move = priors.argmax(1)
    elif spec[0] == "search":
        visits, estimate = Search(net_eval, spec[1]).run(pos, mask)
        move = visits.argmax(1)
    else:
        move = make_player(spec, rng)(pos, mask)
    correct = values[np.arange(len(pos)), move] == best
    if spec[0] == "random":  # exact expectation instead of one sample
        legal = values != -2
        correct = ((values == best[:, None]) & legal).sum(1) / legal.sum(1)
    row = {"n": int(len(pos)), "n_decisive": int(decisive.sum()), "accuracy": float(correct[decisive].mean())}
    if estimate is not None:
        row["value_mae"] = float(np.abs(estimate - best).mean())
    return row


def play_match(task):
    agent, opponent, state, a, openings, seed = task
    rng = np.random.default_rng(seed)
    net_eval = evaluator(load_net(state, a))
    return match(make_player(agent, rng, net_eval), make_player(opponent, rng, net_eval), openings,
                 np.random.default_rng(seed))


def name_of(spec):
    return "-".join(str(s) for s in spec)


def pooled(rows):
    """Combine per-phase accuracy rows, weighted by their position counts."""
    out = {"n": sum(r["n"] for r in rows), "n_decisive": sum(r["n_decisive"] for r in rows)}
    out["accuracy"] = sum(r["accuracy"] * r["n_decisive"] for r in rows) / out["n_decisive"]
    if "value_mae" in rows[0]:
        out["value_mae"] = sum(r["value_mae"] * r["n"] for r in rows) / out["n"]
    return out


def evaluate(a, pool, net, history, metrics):
    state = {k: v.clone() for k, v in net.state_dict().items()}

    def save():
        (OUT / "metrics.json").write_text(json.dumps(metrics, indent=1))

    # strength over iterations, on a position set disjoint in seed from the final test set
    probe_data = solved_positions(pool, a.probe_positions, 1000 + a.seed, a.solver_nodes)
    last = len(history)
    picks = sorted({int(round(x)) for x in np.linspace(0, last, min(last + 1, a.probes))})
    states = {i: torch.load(DATA / f"iter_{i:03d}.pt", weights_only=True) for i in picks}
    probes = []
    for i in picks:
        row = {"iteration": i, "games": history[i - 1]["games"] if i else 0}
        for spec in (("raw",), ("search", a.probe_sims)):
            res = pool.map(accuracy, [(spec, states[i], a, d, 7) for d in probe_data.values()])
            row[spec[0]] = pooled(res)
        probes.append(row)
    jobs = [(("search", a.probe_sims), ("alphabeta", 4), states[i], a, a.probe_openings, 500) for i in picks]
    for row, res in zip(probes, pool.map(play_match, jobs, chunksize=1)):
        row["vs_alphabeta4"] = match_summary(res, np.random.default_rng(0))
    metrics["over_iterations"] = probes
    save()
    print("iteration probes done", flush=True)

    # exact-solver evaluation on the test positions
    test = solved_positions(pool, a.test_positions, 2000 + a.seed, a.solver_nodes)
    seen = {(int(p), int(m)) for d in probe_data.values() for p, m in zip(d["pos"], d["mask"])}
    metrics["test_set"] = {k: {"n": len(d["pos"]), "dropped_over_budget": d["dropped"],
                               "also_in_probe_set": sum((int(p), int(m)) in seen
                                                        for p, m in zip(d["pos"], d["mask"]))}
                           for k, d in test.items()}
    specs = [("random",), ("alphabeta", 2), ("alphabeta", 4), ("alphabeta", 6), *[("mcts", s) for s in a.mcts_sims[1:]],
             ("raw",), *[("search", s) for s in a.test_sims]]
    jobs = [(s, state if s[0] in ("raw", "search") else None, a, d, 11) for s in specs for d in test.values()]
    res = pool.map(accuracy, jobs, chunksize=1)
    metrics["solver_test"] = {}
    for i, spec in enumerate(specs):
        rows = res[i * len(test):(i + 1) * len(test)]
        metrics["solver_test"][name_of(spec)] = {"overall": pooled(rows), **dict(zip(test, rows))}
    values = np.concatenate([d["values"].max(1) for d in test.values()])
    metrics["value_mae_constant_predictor"] = float(np.abs(values - np.median(values)).mean())
    save()
    print("solver evaluation done", flush=True)

    # matches, split into chunks of openings so the workers stay busy
    agents = [("raw",), ("search", 100), ("search", 400)]
    opponents = [("random",), ("alphabeta", 2), ("alphabeta", 4), ("alphabeta", 6),
                 *[("mcts", s) for s in a.mcts_sims]]
    chunks = 2
    metrics["matches"] = {}
    for opp in opponents:
        jobs = [(ag, opp, state, a, a.match_openings // chunks, 3000 + c) for ag in agents for c in range(chunks)]
        res = pool.map(play_match, jobs, chunksize=1)
        for i, ag in enumerate(agents):
            merged = np.concatenate(res[i * chunks:(i + 1) * chunks])
            row = match_summary(merged, np.random.default_rng(0))
            metrics["matches"].setdefault(name_of(ag), {})[name_of(opp)] = row
            print(f"{name_of(ag):11s} vs {name_of(opp):11s} score {row['score']:.3f} "
                  f"[{row['ci95'][0]:.3f}, {row['ci95'][1]:.3f}]", flush=True)
        save()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-minutes", type=float, default=50, help="self-play and fitting; evaluation follows")
    ap.add_argument("--iterations", type=int, default=60)
    ap.add_argument("--games", type=int, default=512, help="self-play games per iteration")
    ap.add_argument("--sims", type=int, default=100)
    ap.add_argument("--temp-plies", type=int, default=10)
    ap.add_argument("--channels", type=int, default=48)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--reuse", type=float, default=4.0, help="gradient samples per new position")
    ap.add_argument("--window", type=int, default=10, help="replay window in iterations")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--solver-nodes", type=int, default=3_000_000)
    ap.add_argument("--probes", type=int, default=9)
    ap.add_argument("--probe-positions", type=int, default=100)
    ap.add_argument("--probe-sims", type=int, default=50)
    ap.add_argument("--probe-openings", type=int, default=50)
    ap.add_argument("--test-positions", type=int, default=400, help="per game phase")
    ap.add_argument("--test-sims", type=int, nargs="+", default=[25, 100, 400])
    ap.add_argument("--mcts-sims", type=int, nargs="+", default=[100, 400, 1600], help="pure-MCTS opponents")
    ap.add_argument("--match-openings", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True), DATA.mkdir(exist_ok=True)
    torch.set_num_threads(a.workers)  # fitting runs alone in the main process
    t0 = time.time()
    with Pool(a.workers, initializer=init_worker) as pool:
        net, history = train(a, pool)
        metrics = {"config": vars(a), "parameters": sum(p.numel() for p in net.parameters()), "training": history}
        evaluate(a, pool, net, history, metrics)
        metrics["total_minutes"] = (time.time() - t0) / 60
        (OUT / "metrics.json").write_text(json.dumps(metrics, indent=1))
    charts(metrics)
    print(f"done in {metrics['total_minutes']:.1f} min", flush=True)


if __name__ == "__main__":
    main()
