# Connect 4

Connect 4 in Python: a two-player game you can play in a window, and an experiment that evolves neural networks to play it using a genetic algorithm.

## Setup

This project uses [uv](https://docs.astral.sh/uv/). With uv installed:

```sh
uv sync
```

This creates a `.venv` with Python 3.14 and the dependencies (numpy, Numba, PyTorch, DEAP, and [pygame-ce](https://pyga.me), the maintained fork of pygame, imported as `pygame`).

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

This evolves a population of 300 neural networks for 1000 generations with [DEAP](https://github.com/DEAP/deap). It prints the best and mean fitness each generation, then saves the final population to `population.pkl` (only at the end, so stopping early saves nothing). Networks are scored in parallel by worker processes, one per performance core on Apple silicon and one per core elsewhere (set `WORKERS` to change that); while they start, the first generations are scored in the main process. A full run takes about 40 seconds on a 16-core Mac (3,000 generations, about 2 minutes). The settings are constants at the top of `main.py`. Networks are scored by `fast_eval.py`, a copy of `evaluate()` compiled with [Numba](https://numba.pydata.org/) that is about 30 times faster; there is no build step (the first run compiles it in about a second and caches the result in `__pycache__`). Set `COMPILED = False` to use the pure-Python `evaluate()` instead. A change to the rules, the network or the fitness must be made in both.

- **Genome:** each individual is a flat list of floats, the weights of a small network (`neural_net.py`, with `LAYER_SIZES` from `NETWORK` and `HIDDEN_SIZES` in `main.py`). During training the network runs in numpy or Numba, which is much faster than PyTorch for a network this small, so training doesn't load PyTorch at all. `genotype_to_phenotype()` turns a genome back into a PyTorch network. During training the population is a numpy matrix, one genome per row, and the genetic operators below work on all of it at once.
- **Input:** the board as seen by the player to move: +1 for its own chips, −1 for the opponent's, 0 for empty. So the same network can play either side.
- **Network (`NETWORK = "window"`, the default):** one small network (98 inputs → 16 → 8 → 1 score) scores each column from the 7 × 7 window of cells centred on the cell a chip dropped there would land in, plus a flag for each window cell that's off the board. The same weights score every column, so a pattern the network learns, like three in a row with a gap, counts wherever it appears. `NETWORK = "mlp"` is the older design: one network sees all 42 cells and outputs 7 scores. With the MLP, evolution never found general tactics: after 20,000 generations its best network took a win it had in 68% of its games against look4 (below) and blocked a threat in 50%. The window network gets there in a few hundred generations, and after 3,000 takes wins and blocks about 87% of the time, beating the MLP on every measure below.
- **Move:** the network scores each column and plays the highest-scoring column that has room.
- **Fitness:** the average points per game: 1 for a win, 0.5 for a draw, and for a loss up to 0.25, in proportion to how long the game lasted. Each network plays the **blocker** described below 20 times from each side (40 games). `RANDOM_OPPONENT_PAIRS` can add games against the **random** player; they're off by default, because networks trained on the blocker alone beat the random player anyway.

  `PEER_OPPONENTS` and `CHAMPION_OPPONENTS` can add networks from its own generation and recent generations' best networks (champions). They're off by default: in a sweep of setups, networks scored against each other learned habits that beat the population but not the blocker (3% wins against it after 1000 generations, against 45% with fixed opponents only). With these settings, 20,000 generations reached about 76% wins against the blocker moving first and 65% moving second, and 96% / 90% against the random player.

  Every network is re-scored each generation, because the random games differ.

  Other opponent options, off by default: `CHAMPION_OPPONENTS` networks from a hall of fame of past generations' best (`HALL_OF_FAME_EVERY`, `HALL_OF_FAME_SIZE`), `FITNESS_SHARING` (points against each opponent everyone plays are divided by the population's average against it, so rare wins count more), and `BLOCKER_FADE_GENERATIONS` (the blocker games shrink to none over that many generations).
- **Evolution:** the 5 best networks are copied into the next generation unchanged (elitism). The rest are picked by tournament selection (size 3), then two-point crossover (50%) and Gaussian mutation (20%) are applied.

### Is it improving?

Fitness comes from a few dozen random games (and, if enabled, opponents from the population), so it's a noisy measure. To measure real progress, the best network also plays 200 games on each side against fixed opponents, at the start and every 25 generations:

- **random:** picks a random column with room.
- **blocker:** takes a winning move if it has one, otherwise blocks its opponent's winning move, otherwise plays randomly.
- **look2, look4:** see forced wins and losses 2 or 4 moves ahead, otherwise play randomly. These only measure, they're never used in training (and need `COMPILED`).

It also reports, from its games against look4, how often the network took a win it had, and how often it blocked the opponent's only winning move when it had no win itself. That's measured, never rewarded. For example, after 500 generations:

```
  Best network wins (first/second)  random 99%/84%  blocker 92%/79%  look2 67%/70%  look4 56%/70%  |  vs look4: takes wins 85%, blocks 90%
```

A move into a full column counts as a loss.

## Files

| File | Contents |
| --- | --- |
| `game.py` | The rules: board state, moves, wins and draws. No UI. |
| `play.py` | The pygame window. |
| `neural_net.py` | The network the training evolves (PyTorch definition). |
| `main.py` | The genetic algorithm. |
| `fast_eval.py` | A compiled (Numba) copy of the rules, network and fitness, used to score networks during training. |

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
