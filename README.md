# Connect 4

Connect 4 in Python: a two-player game you can play in a window, and an experiment that evolves neural networks to play it using a genetic algorithm.

## Setup

This project uses [uv](https://docs.astral.sh/uv/). With uv installed:

```sh
uv sync
```

This creates a `.venv` with Python 3.14 and the dependencies (numpy, PyTorch, DEAP, and [pygame-ce](https://pyga.me), the maintained fork of pygame, imported as `pygame`).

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

`--population PATH` loads a different saved population. If the network's top choice is a full column, it plays its best column that has room.

## Train

```sh
uv run main.py
```

This evolves a population of 100 neural networks for 1000 generations with [DEAP](https://github.com/DEAP/deap). It prints the best and mean fitness each generation, then saves the final population to `population.pkl` (only at the end, so stopping early saves nothing). A full run takes a few minutes. The settings are constants at the top of `main.py`.

- **Genome:** each individual is a flat list of floats, the weights of a small network (`neural_net.py`: 42 inputs → 10 → 5 → 7 outputs). The network reads the board and picks a column. During training the network runs in numpy, which is much faster than PyTorch for a network this small. `genotype_to_phenotype()` turns a genome back into a PyTorch network.
- **Fitness:** each individual plays 50 games as the first player against random members of its own generation. It scores +100 for a win, −10 for a loss, −70 for choosing a full column, and +2 for every move played. Every individual is re-scored each generation, because its score depends on the opponents it meets.
- **Evolution:** tournament selection (size 3), two-point crossover (50%) and Gaussian mutation (20%).

### Is it improving?

Fitness only compares networks with their own generation, so a flat fitness curve can mean the whole population is improving together, or that nothing is. To measure real progress, the best network also plays 200 games on each side against two fixed opponents at the start and every 25 generations:

- **random:** picks a random column with room.
- **blocker:** takes a winning move if it has one, otherwise blocks its opponent's winning move, otherwise plays randomly.

```
  Best network wins  vs random:  72% first,  62% second  |  vs blocker:   0% first,   0% second
```

A move into a full column counts as a loss.

## Files

| File | Contents |
| --- | --- |
| `game.py` | The rules: board state, moves, wins and draws. No UI, so the training workers can import it cheaply. |
| `play.py` | The pygame window. |
| `neural_net.py` | The network the training evolves (PyTorch definition). |
| `main.py` | The genetic algorithm. |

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
