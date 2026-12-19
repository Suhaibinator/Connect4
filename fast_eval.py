"""The fitness of one network, compiled with Numba: a faster copy of main.evaluate.

It plays the same games as main.evaluate (each opponent once from each side) with
the same rules, network, opponents and scoring, but as machine code instead of
Python. main.py uses it when COMPILED is True; the Python version stays the
reference, and any change to the rules, network or fitness must be made in both.

Compiled functions are cached in __pycache__ (cache=True), so only the first run
after a change pays the compile time (about a second); later processes, including
training's worker processes, load the cached machine code.

Board: a bitboard per player, as in game.Game: bit column * 7 + height is the cell
`height` chips up from the bottom of `column`, with a spare bit on top of each column.
"""

import numpy as np
from numba import njit

ROWS = 6
COLUMNS = 7
CELLS = ROWS * COLUMNS
_COLUMN_BITS = ROWS + 1

# Players are given as codes: k >= 0 is the network in row k of the genome table;
# these negative codes are the fixed opponents.
RANDOM_PLAYER = -1
BLOCKING_PLAYER = -2


@njit(cache=True, inline="always")
def _has_four(bits: int) -> bool:
    """Whether a bitboard contains four in a row in any direction (see game._has_four)."""
    for shift in (1, _COLUMN_BITS, _COLUMN_BITS - 1, _COLUMN_BITS + 1):
        pairs = bits & (bits >> shift)
        if pairs & (pairs >> (2 * shift)):
            return True
    return False


@njit(cache=True, inline="always")
def _cell_bit(column: int, height: int) -> int:
    return 1 << (column * _COLUMN_BITS + height)


@njit(cache=True)
def _network_move(
    genome: np.ndarray, sizes: np.ndarray, first_layer: np.ndarray, heights: np.ndarray, h1: np.ndarray, h2: np.ndarray
) -> int:
    """main.network_move: the highest-scoring column that has room (first one on ties).

    first_layer: W1 x for the network's input x = encode(game), kept up to date by
    _update_first_layer as chips are played. h1, h2: scratch space for the hidden layers
    (allocated once by the caller, not on every move).
    """
    hidden1, hidden2 = sizes[0], sizes[1]
    # tanh(W1 x + b1), tanh(W2 h + b2), W3 h + b3, with the genome laid out as main.decode reads it.
    b1 = hidden1 * CELLS
    w2 = b1 + hidden1
    b2 = w2 + hidden2 * hidden1
    w3 = b2 + hidden2
    b3 = w3 + COLUMNS * hidden2
    for i in range(hidden1):
        h1[i] = np.tanh(first_layer[i] + genome[b1 + i])
    for i in range(hidden2):
        total = np.float32(0.0)
        row_start = w2 + i * hidden1
        for j in range(hidden1):
            total += genome[row_start + j] * h1[j]
        h2[i] = np.tanh(total + genome[b2 + i])
    best_column = -1
    best_score = np.float32(0.0)
    for column in range(COLUMNS):
        if heights[column] == ROWS:
            continue
        total = np.float32(0.0)
        row_start = w3 + column * hidden2
        for j in range(hidden2):
            total += genome[row_start + j] * h2[j]
        score = total + genome[b3 + column]
        if best_column < 0 or score > best_score:
            best_column, best_score = column, score
    return best_column


@njit(cache=True)
def _update_first_layer(
    genome: np.ndarray, hidden1: int, first_layer: np.ndarray, column: int, height: int, sign: float
) -> None:
    """Add the network's first-layer weights for a new chip (sign +1 its own, -1 the opponent's).

    encode() puts the cell `height` up in `column` at input row * COLUMNS + column.
    """
    cell = (ROWS - 1 - height) * COLUMNS + column
    for i in range(hidden1):
        first_layer[i] += np.float32(sign) * genome[i * CELLS + cell]


@njit(cache=True)
def _random_move(heights: np.ndarray) -> int:
    """main.random_player: uniformly random among the columns that have room."""
    valid = 0
    for column in range(COLUMNS):
        if heights[column] < ROWS:
            valid += 1
    pick = np.random.randint(0, valid)
    for column in range(COLUMNS):
        if heights[column] < ROWS:
            if pick == 0:
                return column
            pick -= 1
    return -1


@njit(cache=True)
def _blocking_move(bits: np.ndarray, me: int, heights: np.ndarray) -> int:
    """main.blocking_player: win if possible, else block the opponent's win, else random."""
    for player in (me, 3 - me):
        for column in range(COLUMNS):
            if heights[column] < ROWS and _has_four(bits[player] | _cell_bit(column, heights[column])):
                return column
    return _random_move(heights)


@njit(cache=True)
def _play_match(
    genomes: np.ndarray,
    sizes: np.ndarray,
    first: int,
    second: int,
    bits: np.ndarray,
    heights: np.ndarray,
    first_layers: np.ndarray,
    h1: np.ndarray,
    h2: np.ndarray,
) -> tuple[int, int]:
    """main.play_match: one game between the players with codes `first` (moves first) and `second`.

    Returns the winner (1, 2, or 0 for a draw) and the number of moves played.
    A move into a full column loses the game. first_layers: scratch space, a row per player;
    h1, h2: scratch space for _network_move.
    """
    bits[1] = 0
    bits[2] = 0
    heights[:] = 0
    first_layers[:] = 0
    for moves in range(CELLS):
        mover = 1 + moves % 2
        player = first if mover == 1 else second
        if player >= 0:
            column = _network_move(genomes[player], sizes, first_layers[mover], heights, h1, h2)
        elif player == RANDOM_PLAYER:
            column = _random_move(heights)
        else:
            column = _blocking_move(bits, mover, heights)
        if column < 0 or column >= COLUMNS or heights[column] == ROWS:
            return 3 - mover, moves
        bits[mover] |= _cell_bit(column, heights[column])
        if first >= 0:
            _update_first_layer(genomes[first], sizes[0], first_layers[1], column, heights[column], 1 if mover == 1 else -1)
        if second >= 0:
            _update_first_layer(genomes[second], sizes[0], first_layers[2], column, heights[column], 1 if mover == 2 else -1)
        heights[column] += 1
        if _has_four(bits[mover]):
            return mover, moves + 1
    return 0, CELLS


@njit(cache=True)
def _game_points(
    winner: int, me: int, moves: int, win_points: float, draw_points: float, loss_survival_points: float
) -> float:
    """main.game_points."""
    if winner == me:
        return win_points
    if winner == 0:
        return draw_points
    return loss_survival_points * moves / CELLS


@njit(cache=True)
def opponent_points(
    genomes: np.ndarray,
    sizes: np.ndarray,
    opponents: np.ndarray,
    seed: int,
    win_points: float,
    draw_points: float,
    loss_survival_points: float,
) -> np.ndarray:
    """main.opponent_points for the network genomes[0]: for each opponent, the points
    from two games against it, one moving first and one moving second.

    genomes: float32 table of genomes, one per row. sizes: the two hidden layer sizes.
    opponents: a player code per opponent: k (>= 1) for the network genomes[k],
    RANDOM_PLAYER or BLOCKING_PLAYER. seed: seeds the random and blocking players' choices.
    """
    np.random.seed(seed)
    bits = np.zeros(3, dtype=np.int64)
    heights = np.zeros(COLUMNS, dtype=np.int64)
    first_layers = np.empty((3, sizes[0]), dtype=np.float32)
    h1 = np.empty(sizes[0], dtype=np.float32)
    h2 = np.empty(sizes[1], dtype=np.float32)
    points = np.zeros(len(opponents))
    for i in range(len(opponents)):
        opponent = opponents[i]
        winner, moves = _play_match(genomes, sizes, 0, opponent, bits, heights, first_layers, h1, h2)
        first = _game_points(winner, 1, moves, win_points, draw_points, loss_survival_points)
        winner, moves = _play_match(genomes, sizes, opponent, 0, bits, heights, first_layers, h1, h2)
        points[i] = first + _game_points(winner, 2, moves, win_points, draw_points, loss_survival_points)
    return points


@njit(cache=True)
def evaluate_genome(
    genomes: np.ndarray,
    sizes: np.ndarray,
    opponents: np.ndarray,
    seed: int,
    win_points: float,
    draw_points: float,
    loss_survival_points: float,
) -> float:
    """main.evaluate for the network genomes[0]: average points per game (see opponent_points)."""
    points = opponent_points(genomes, sizes, opponents, seed, win_points, draw_points, loss_survival_points)
    return points.sum() / (2 * len(opponents))


@njit(cache=True)
def win_count(genome: np.ndarray, sizes: np.ndarray, opponent: int, network_first: bool, games: int, seed: int) -> int:
    """main.win_count: how many of `games` games the network `genome` wins against the
    fixed opponent with code `opponent`, always moving first or always second.
    """
    np.random.seed(seed)
    genomes = genome.reshape(1, -1)
    bits = np.zeros(3, dtype=np.int64)
    heights = np.zeros(COLUMNS, dtype=np.int64)
    first_layers = np.empty((3, sizes[0]), dtype=np.float32)
    h1 = np.empty(sizes[0], dtype=np.float32)
    h2 = np.empty(sizes[1], dtype=np.float32)
    wins = 0
    for _ in range(games):
        if network_first:
            winner, _moves = _play_match(genomes, sizes, 0, opponent, bits, heights, first_layers, h1, h2)
            wins += winner == 1
        else:
            winner, _moves = _play_match(genomes, sizes, opponent, 0, bits, heights, first_layers, h1, h2)
            wins += winner == 2
    return wins
