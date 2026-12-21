# Connect 4

Connect 4 in Python: a two-player game you can play in a window, and an experiment that evolves neural networks to play it using a genetic algorithm.

## Setup

This project uses [uv](https://docs.astral.sh/uv/). With uv installed:

```sh
uv sync
```

This creates a `.venv` with Python 3.14 and the dependencies (numpy, Numba, PyTorch, DEAP, and [pygame-ce](https://pyga.me), the maintained fork of pygame, imported as `pygame`). Training needs only numpy, Numba and DEAP; PyTorch and pygame-ce are in the `play` dependency group, which `uv sync` installs by default and the cluster image leaves out.

## Play

```sh
uv run play.py
```

Two players take turns on the same computer. Yellow goes first.

| Action | Controls |
| --- | --- |
| Drop a chip | Click a column, or press `1`–`7` |
| Move the chip, then drop it | `←` / `→`, then `Space`, `Enter` or `↓` |
| New game | `R` (or click / `Space` when a game is over) |
| Quit | `Esc` or `Q` |

The score is kept until you close the window.

### Against the AI

After a training run (see below), play against the best network it produced:

```sh
uv run play.py --ai          # you play yellow and move first
uv run play.py --ai-first    # the AI plays yellow and moves first
```

`--population PATH` loads a different saved population. The AI always plays its best column that has room. Populations saved before the board encoding changed (see below) will play poorly; retrain to get a matching one.

## Train

```sh
uv run main.py
```

This evolves a population of 300 neural networks for 10,000 generations with [DEAP](https://github.com/DEAP/deap). It prints the best and mean fitness each generation, then saves the final population to `population.pkl` (only at the end, so stopping early saves nothing). Networks are scored in parallel by worker processes, one per performance core on Apple silicon and one per core elsewhere (set `WORKERS` to change that); while they start, the first generations are scored in the main process. A full run takes about an hour on a 16-core Mac. The settings are constants at the top of `main.py`. Each one read with `setting()` can also be set without editing the file, by an environment variable holding a Python literal: `CONNECT4_GENERATIONS=2000 CONNECT4_HIDDEN_SIZES="(32, 16)" uv run main.py`. Misspelled names are refused. A population trained with different `HIDDEN_SIZES` or `LINE_INPUTS` needs the same variables set to play it. Networks are scored by `fast_eval.py`, a copy of `evaluate()` compiled with [Numba](https://numba.pydata.org/) that is about 30 times faster; there is no build step (the first run compiles it in about a second and caches the result in `__pycache__`). Set `COMPILED = False` to use the pure-Python `evaluate()` instead. A change to the rules, the network or the fitness must be made in both.

Nothing in the setup tells the networks how to play: no strategy, no tactics, no openings. They only see the board and get points for results, so whatever they do well is found by evolution.

- **Genome:** each individual is a flat list of floats, the weights of a small network (`neural_net.py`, with `LAYER_SIZES` from `HIDDEN_SIZES` and `LINE_INPUTS` in `main.py`; 2,369 genes). During training the network runs in numpy or Numba, which is much faster than PyTorch for a network this small, so training doesn't load PyTorch at all. `genotype_to_phenotype()` turns a genome back into a PyTorch network. During training the population is a numpy matrix, one genome per row, and the genetic operators below work on all of it at once.
- **Network:** one small network (138 inputs → 16 → 8 → 1 score) scores each column from the board as seen by the player to move (+1 its own chips, −1 the opponent's, 0 empty): the 7 × 7 window of cells centred on the cell a chip dropped there would land in, plus a flag for each window cell that's off the board, plus the line inputs below. The same weights score every column, so a pattern the network learns, like three in a row with a gap, counts wherever it appears, and the same network can play either side. An earlier design, one network seeing all 42 cells and scoring all 7 columns, never found general tactics in 20,000 generations; this one takes wins and blocks threats far more often within a few hundred.
- **Line inputs (`LINE_INPUTS`):** the network also gets, for each line of four cells through the landing cell in any direction, what its other 3 cells hold (how many are its own, the opponent's, empty and playable now, empty but not yet playable), as a count of lines with each of the 20 possible mixes; and the same for the cell above, once the chip is in. Whatever the network learns about a mix then counts in every direction. The inputs only encode the win rule (four in a line); what each mix is worth is evolved. Without them, networks blocked vertical threats about twice as reliably as horizontal ones (52% against 32%); with them (and 40 games per opponent type, below), they block 99% of vertical and 78% of horizontal threats, and win 84–87% of games against look4.
- **Move:** the network scores each column and plays the highest-scoring column that has room. In training games it instead draws a column with probability proportional to exp(score / `TRAINING_TEMPERATURE`), so that two networks don't always play the same game and evolution can't win by memorizing lines. The network's own scores set the odds, so it can evolve to be as decisive as it likes. Benchmarks and `play.py` always take the top column.
- **Fitness:** the average points per game: for a win, 1 minus up to 0.25 in proportion to how long the game lasted (so a win at move 42 scores 0.75, and passing up a win to win later costs points); 0.5 for a draw; and for a loss up to 0.25, also in proportion to how long the game lasted. Each network plays both sides against each of:
  - the **blocker** described below, `BLOCKER_OPPONENT_PAIRS` (40) times;
  - `CHAMPION_OPPONENTS` (40) networks from a hall of fame: every `HALL_OF_FAME_EVERY` (10) generations, the generation's best network joins it, and once it holds `HALL_OF_FAME_SIZE` (1,000) networks, each new one replaces a random one. The same champions are drawn for the whole generation.
  - optionally, `LOOKAHEAD_OPPONENT_PAIRS` (0) games against a look-ahead player (see below) that sees `LOOKAHEAD_DEPTH` + 1 moves ahead. Off by default, so look2 and look4 stay independent yardsticks.

  The blocker on its own teaches the basics but not how to beat other strategies; the hall of fame keeps the networks from forgetting how to beat earlier ones. Every network is re-scored each generation, because the games differ. With 20 of each instead of 40, the noise in fitness hides small defensive gains: networks trained that way lose most head-to-head games against those trained with 40.
- **Evolution:** the 5 best networks are copied into the next generation unchanged (elitism). The rest are picked by tournament selection (size 3), then two-point crossover (50%) and Gaussian mutation are applied (every offspring is mutated, each gene with 10% probability).

What didn't help and was removed: games between networks of the same generation (they learned habits that beat each other but not the blocker), games against the random player, fading out the blocker over training, competitive fitness sharing, a lower mutation rate (only 20% of offspring mutated: the population collapsed to near-copies), and doubling the network's hidden units (better against fixed opponents, worse head to head).

### Is it improving?

Fitness comes from a few dozen games against opponents that change every generation, so it's a noisy measure. To measure real progress, the best network also plays 200 games on each side against fixed opponents, at the start and every 25 generations:

- **random:** picks a random column with room.
- **blocker:** takes a winning move if it has one, otherwise blocks its opponent's winning move, otherwise plays randomly.
- **look2, look4:** see forced wins and losses 2 or 4 moves ahead, otherwise play randomly. By default they only measure, and aren't used in training.

It also reports, from its games against look4, how often the network took a win it had, how often it blocked the opponent's only winning move when it had no win itself, and how often it avoided a move that let the opponent set up two winning threats at once (when it had a choice). That's measured, never rewarded. For example, after 10,000 generations:

```
  Best network wins (first/second)  random 100%/100%  blocker 96%/96%  look2 88%/96%  look4 86%/88%  |  vs look4: takes wins 83%, blocks 94%, stops forks 97%
```

A move into a full column counts as a loss.

### On the cluster

Runs can also train on the Kubernetes cluster, each as a Job in the `connect4-training` namespace (set up in the infrastructure repository, `clusters/production/applications/connect4-training`). Pushing a change to the training files builds the image `ghcr.io/suhaibinator/connect4-training` (`Dockerfile`, `.github/workflows/training-image.yml`), tagged with the commit. Then, from a checkout of that commit with cluster access:

```sh
cluster/submit mixed-1 --node worker1 LOOKAHEAD_OPPONENT_PAIRS=20   # SETTING=VALUE as above
kubectl -n connect4-training get jobs                                # all runs
kubectl -n connect4-training logs -f job/train-mixed-1               # follow one
cluster/fetch mixed-1                                                # -> runs/mixed-1/
```

A run's output (`population.pkl` and `train.log`) is copied to the shared results volume when it ends, and `cluster/fetch` copies it to `runs/NAME/` here (`cluster/fetch --list` lists what is there). Each run is pinned to Beast or Worker1 and limited to 28 CPUs by default (`--cpus`), the same number of worker processes. It requests only 2 CPUs, so it uses idle CPU without blocking the CI runners that share those nodes, and runs more slowly while they are busy. Finished Jobs are deleted after a week; their results stay on the volume.

## Files

| File | Contents |
| --- | --- |
| `game.py` | The rules: board state, moves, wins and draws. No UI. |
| `play.py` | The pygame window. |
| `neural_net.py` | The network the training evolves (PyTorch definition). |
| `main.py` | The genetic algorithm. |
| `fast_eval.py` | A compiled (Numba) copy of the rules, network and fitness, used to score networks during training. |
| `Dockerfile`, `cluster/` | The training image, and scripts to run training on the cluster and fetch the results. |

## Using the rules in code

```python
from game import Game, MoveResult

game = Game()
game.play(3)                  # current player drops a chip in column 3 (0-6)
game.current_player           # 1 or 2
game.valid_moves()            # columns that aren't full
game.vectorize_board()        # 42 floats: 0 empty, 1 player 1, 2 player 2
game.is_over, game.result     # result is a MoveResult once the game ends
```

`play()` returns `MOVE_MADE`, `PLAYER1_WON`, `PLAYER2_WON` or `DRAW`. A full column returns `INVALID_MOVE`, and the same player keeps the turn.
