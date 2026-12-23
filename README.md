# AlphaZero for Connect Four, measured against an exact solver

A 196k-parameter policy-value network learns Connect Four from self-play only, and every move it makes on a test set is checked against the game-theoretic truth.

![The trained network with search plays depth-6 alpha-beta from the same opening with colours swapped](results/hero.gif)

The two games start from the first opening of the evaluation set, chosen before seeing any outcome, and were replayed with the saved model. The network wins both; this is not the typical margin, as it lost 26 of the 200 evaluation games against this opponent. Bars show the search visits at the network's latest move.

## Results

Test set: 1188 solved positions, 596 of them "decisive" (legal moves differ in game value). Accuracy is the share of decisive positions where the chosen move keeps the exact win/draw/loss value. Value error is the mean absolute difference from the exact value (-1, 0, +1) over all positions. Scores count a draw as half a win over 200 games from randomised openings with colours swapped.

| Player | Move accuracy | Value error | Score vs alpha-beta d6 | Score vs pure MCTS 1600 |
|---|---|---|---|---|
| random move | 0.413 | | | |
| alpha-beta depth 2 | 0.898 | | | |
| alpha-beta depth 4 | 0.930 | | | |
| alpha-beta depth 6 | 0.940 | | | |
| pure MCTS, 400 simulations | 0.945 | | | |
| pure MCTS, 1600 simulations | 0.961 | | | |
| **network, raw policy** | 0.859 | 0.447 | 0.608 | 0.568 |
| **network + search 25** | 0.936 | 0.258 | | |
| **network + search 100** | 0.960 | 0.210 | 0.820 | 0.790 |
| **network + search 400** | 0.968 | 0.168 | 0.848 | 0.790 |

Predicting a constant gives a value error of 0.747. 95% bootstrap intervals over opening pairs for search 400: 0.800 to 0.890 against alpha-beta depth 6, and 0.730 to 0.845 against pure MCTS 1600. All match-ups are in `results/metrics.json`.

![Move accuracy by game phase](results/phase_accuracy.png)

![Strength over self-play games](results/strength.png)

What the numbers say:

- Search does much of the work: the raw policy is less accurate than a depth-2 alpha-beta player, while 400 simulations with the same network lift accuracy from 0.859 to 0.968 and cut value error from 0.447 to 0.168.
- Search 400 and pure MCTS with 1600 rollouts are not clearly separated on move accuracy (0.968 and 0.961; one binomial standard error is about 0.007), and MCTS is ahead for positions at ply 18-25 (0.974 against 0.964). In direct play the network with search scores 0.790.
- Raw-policy accuracy levels off around 0.87-0.88 in the last part of training.

## Method

**Board.** Two 64-bit integers (stones of the side to move, all stones). Move generation and win detection are bit operations that also work element-wise on NumPy arrays. The network sees three 6x7 planes: own stones, opponent stones, and whether the side to move started.

**Network.** A 4-block, 48-channel residual network with a policy head over 7 columns and a tanh value head.

**Search.** PUCT selects in each node

    a* = argmax_a  Q(s,a) + c P(s,a) sqrt(1 + N(s)) / (1 + N(s,a)),     c = 1.5

Trees of many games are stored as NumPy arrays and descended together, so each simulation produces one network batch with one leaf per game and needs no virtual loss.

**Training.** 512 games per iteration with 100 simulations per move, Dirichlet noise (alpha 1, weight 0.25) at the root, and moves sampled by visit count for the first 10 plies. The policy target is the visit distribution pi; the value target is the average of the game outcome z and the root value q:

    loss = -sum_a pi(a) log p(a) + (v - (z + q) / 2)^2

AdamW, sliding replay window of up to about 10 iterations, left-right mirror augmentation. The reported model is the last one; there is no checkpoint selection.

**Solver.** Alpha-beta over win/draw/loss with a transposition table, pruning of moves that lose immediately and threat-based move ordering. It is tested against plain minimax on small endgames.

**Baselines.** Depth-limited alpha-beta with a threat and centre heuristic; pure MCTS with uniform priors and one random playout per leaf (c = 5).

**Test positions.** Drawn from games of a depth-3 alpha-beta player with 25% random moves, independent of the network, at most one per game and phase, mirror images removed. A separate set was used for the training curves (no positions in common).

The reported run: 34 iterations (17,408 self-play games) in 180 minutes of training on a 4-core cloud CPU, 232 minutes including evaluation.

## How to run

```
pip install -r requirements.txt
python -m pytest -q
python train.py --workers 4 --train-minutes 180   # the reported run
python visualise.py                                # figures and animation from results/
```

The default is 8 workers and 50 minutes of training. A run overwrites `results/`; delete `results/hero_games.json` to replay the animated games with a new model.

## Limitations

- One training seed. The intervals cover the choice of openings, not variation between training runs.
- 12 of 400 early positions (ply 10-17) exceeded the solver's node budget and were dropped, which removes some of the hardest cases.
- Positions before ply 10 are not scored, so opening play is measured only through matches.
- Test positions come from a weak alpha-beta player with random moves, not from strong play.
- The network is far from perfect play; nothing here measures it against a full-game solver.
- Training stops on wall-clock time, so the number of iterations depends on the machine.

## References

- D. Silver et al., "Mastering the game of Go without human knowledge", Nature, 2017.
- D. Silver et al., "A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play", Science, 2018.
- L. Kocsis and C. Szepesvari, "Bandit based Monte-Carlo planning", ECML, 2006.
- C. Rosin, "Multi-armed bandits with episode context", Annals of Mathematics and Artificial Intelligence, 2011.
- V. Allis, "A knowledge-based approach of Connect-Four", MSc thesis, Vrije Universiteit Amsterdam, 1988.
