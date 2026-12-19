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
# LOOKAHEAD_PLAYER - d: sees forced wins and losses d + 1 moves ahead, otherwise plays
# randomly. Only used to measure networks (main.benchmark), never to train them.
LOOKAHEAD_PLAYER = -10

# The network kinds (sizes[2]); see main.NETWORK.
MLP = 0
WINDOW = 1
WINDOW_SIZE = 7  # the window is WINDOW_SIZE x WINDOW_SIZE cells, centred on the landing cell
WINDOW_CELLS = WINDOW_SIZE * WINDOW_SIZE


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
def _window_move(
    genome: np.ndarray, sizes: np.ndarray, bits: np.ndarray, mover: int, heights: np.ndarray, h1: np.ndarray, scores: np.ndarray
) -> int:
    """main.network_move for a "window" network: the same small network scores each
    column from the 7 x 7 cells around where a chip dropped there would land (inputs
    +1 mine, -1 theirs, 0 empty, then a 1 for each window cell off the board).
    Returns the highest-scoring column that has room (first one on ties), and puts every
    column's score in `scores` (-inf for full columns).
    """
    hidden1, hidden2 = sizes[0], sizes[1]
    inputs = 2 * WINDOW_CELLS
    b1 = hidden1 * inputs
    w2 = b1 + hidden1
    b2 = w2 + hidden2 * hidden1
    w3 = b2 + hidden2
    b3 = w3 + hidden2
    half = WINDOW_SIZE // 2
    mine, theirs = bits[mover], bits[3 - mover]
    best_column = -1
    best_score = np.float32(0.0)
    for column in range(COLUMNS):
        height = heights[column]
        scores[column] = -np.inf
        if height == ROWS:
            continue
        for i in range(hidden1):
            h1[i] = genome[b1 + i]
        for window_row in range(WINDOW_SIZE):
            row = height + window_row - half  # counted from the bottom
            for offset in range(-half, half + 1):
                cell_column = column + offset
                k = window_row * WINDOW_SIZE + offset + half
                if row < 0 or row >= ROWS or cell_column < 0 or cell_column >= COLUMNS:
                    k += WINDOW_CELLS  # the off-board input
                    sign = np.float32(1.0)
                else:
                    bit = _cell_bit(cell_column, row)
                    if mine & bit:
                        sign = np.float32(1.0)
                    elif theirs & bit:
                        sign = np.float32(-1.0)
                    else:
                        continue
                for i in range(hidden1):
                    h1[i] += sign * genome[i * inputs + k]
        for i in range(hidden1):
            h1[i] = np.tanh(h1[i])
        score = genome[b3]
        for i in range(hidden2):
            total = genome[b2 + i]
            row_start = w2 + i * hidden1
            for j in range(hidden1):
                total += genome[row_start + j] * h1[j]
            score += genome[w3 + i] * np.tanh(total)
        scores[column] = score
        if best_column < 0 or score > best_score:
            best_column, best_score = column, score
    return best_column


@njit(cache=True)
def _network_move(
    genome: np.ndarray,
    sizes: np.ndarray,
    first_layer: np.ndarray,
    heights: np.ndarray,
    h1: np.ndarray,
    h2: np.ndarray,
    scores: np.ndarray,
) -> int:
    """main.network_move for an "mlp" network: the highest-scoring column that has room
    (first one on ties). Puts every column's score in `scores` (-inf for full columns).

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
        scores[column] = -np.inf
        if heights[column] == ROWS:
            continue
        total = np.float32(0.0)
        row_start = w3 + column * hidden2
        for j in range(hidden2):
            total += genome[row_start + j] * h2[j]
        score = total + genome[b3 + column]
        scores[column] = score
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
def _negamax(me: int, them: int, heights: np.ndarray, depth: int) -> int:
    """> 0 if the player to move (bitboard `me`) can force a win within depth + 1 of its
    moves (sooner = larger), < 0 if the opponent can, else 0.
    """
    any_move = False
    for column in range(COLUMNS):
        if heights[column] < ROWS:
            any_move = True
            if _has_four(me | _cell_bit(column, heights[column])):
                return depth + 1
    if depth == 0 or not any_move:
        return 0
    best = -1000
    for column in range(COLUMNS):
        height = heights[column]
        if height == ROWS:
            continue
        heights[column] += 1
        value = -_negamax(them, me | _cell_bit(column, height), heights, depth - 1)
        heights[column] -= 1
        if value > best:
            best = value
    return best


@njit(cache=True)
def _lookahead_move(bits: np.ndarray, me: int, heights: np.ndarray, depth: int) -> int:
    """A measuring opponent: the move with the best forced result `depth` + 1 moves
    ahead (a win now first), a random one among equals.
    """
    best, ties, choice = -100000, 0, -1
    for column in range(COLUMNS):
        height = heights[column]
        if height == ROWS:
            continue
        mine = bits[me] | _cell_bit(column, height)
        if _has_four(mine):
            value = 1000
        elif depth > 0:
            heights[column] += 1
            value = -_negamax(bits[3 - me], mine, heights, depth - 1)
            heights[column] -= 1
        else:
            value = 0
        if value > best:
            best, ties, choice = value, 1, column
        elif value == best:
            ties += 1
            if np.random.randint(0, ties) == 0:
                choice = column
    return choice


@njit(cache=True)
def _note_tactics(bits: np.ndarray, mover: int, heights: np.ndarray, column: int, stats: np.ndarray) -> None:
    """Count, for the tracked network about to play `column`: positions where it has a
    winning move (stats[0]) and whether it took one (stats[1]); positions where it has
    none and the opponent has exactly one (stats[2]) and whether it blocked it (stats[3]).
    """
    has_win = False
    threats, threat = 0, -1
    for c in range(COLUMNS):
        if heights[c] < ROWS:
            bit = _cell_bit(c, heights[c])
            if _has_four(bits[mover] | bit):
                has_win = True
            if _has_four(bits[3 - mover] | bit):
                threats += 1
                threat = c
    valid = 0 <= column < COLUMNS and heights[column] < ROWS
    if has_win:
        stats[0] += 1
        if valid and _has_four(bits[mover] | _cell_bit(column, heights[column])):
            stats[1] += 1
    elif threats == 1:
        stats[2] += 1
        if column == threat:
            stats[3] += 1


@njit(cache=True)
def _sample_column(scores: np.ndarray, temperature: float) -> int:
    """A column drawn with probability proportional to exp(score / temperature), among
    those with room (main.TRAINING_TEMPERATURE).
    """
    best = -np.inf
    for column in range(COLUMNS):
        if scores[column] > best:
            best = scores[column]
    total = 0.0
    for column in range(COLUMNS):
        if scores[column] > -np.inf:
            total += np.exp((scores[column] - best) / temperature)
    pick = np.random.random() * total
    last = -1
    for column in range(COLUMNS):
        if scores[column] > -np.inf:
            last = column
            pick -= np.exp((scores[column] - best) / temperature)
            if pick < 0:
                return column
    return last


@njit(cache=True)
def _win_count(player_bits: int, heights: np.ndarray) -> int:
    """How many columns the player could win in by playing there now."""
    count = 0
    for column in range(COLUMNS):
        if heights[column] < ROWS and _has_four(player_bits | _cell_bit(column, heights[column])):
            count += 1
    return count


@njit(cache=True)
def _allows_fork(bits: np.ndarray, me: int, heights: np.ndarray, column: int) -> bool:
    """Whether, after `me` plays `column`, the opponent can win at once, or play a move
    that leaves it two winning moves (a fork) while `me` has no win of its own.
    """
    them = 3 - me
    mine = bits[me] | _cell_bit(column, heights[column])
    heights[column] += 1
    allows = _win_count(bits[them], heights) > 0
    if not allows:
        for reply in range(COLUMNS):
            if heights[reply] == ROWS:
                continue
            theirs = bits[them] | _cell_bit(reply, heights[reply])
            heights[reply] += 1
            if _win_count(mine, heights) == 0 and _win_count(theirs, heights) >= 2:
                allows = True
            heights[reply] -= 1
            if allows:
                break
    heights[column] -= 1
    return allows


@njit(cache=True)
def _note_forks(bits: np.ndarray, me: int, heights: np.ndarray, column: int, stats: np.ndarray) -> None:
    """Count positions (with no immediate win for either side) where some moves let the
    opponent set up a fork and some don't (stats[4]), and whether the tracked player
    chose one that doesn't (stats[5]).
    """
    if _win_count(bits[me], heights) > 0 or _win_count(bits[3 - me], heights) > 0:
        return
    safe = unsafe = False
    for c in range(COLUMNS):
        if heights[c] < ROWS:
            if _allows_fork(bits, me, heights, c):
                unsafe = True
            else:
                safe = True
    if safe and unsafe:
        stats[4] += 1
        if 0 <= column < COLUMNS and heights[column] < ROWS and not _allows_fork(bits, me, heights, column):
            stats[5] += 1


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
    track: int,
    stats: np.ndarray,
    temperature: float,
) -> tuple[int, int]:
    """main.play_match: one game between the players with codes `first` (moves first) and `second`.

    Returns the winner (1, 2, or 0 for a draw) and the number of moves played.
    A move into a full column loses the game. first_layers: scratch space, a row per player;
    h1, h2: scratch space for _network_move. If `track` is 1 or 2, that player's tactics
    are counted into `stats` (see _note_tactics and _note_forks). If `temperature` is
    above 0, networks draw their moves with _sample_column instead of taking the top score.
    """
    window = sizes[2] == WINDOW
    scores = np.empty(COLUMNS, dtype=np.float32)
    bits[1] = 0
    bits[2] = 0
    heights[:] = 0
    first_layers[:] = 0
    for moves in range(CELLS):
        mover = 1 + moves % 2
        player = first if mover == 1 else second
        if player >= 0:
            if window:
                column = _window_move(genomes[player], sizes, bits, mover, heights, h1, scores)
            else:
                column = _network_move(genomes[player], sizes, first_layers[mover], heights, h1, h2, scores)
            if temperature > 0:
                column = _sample_column(scores, temperature)
        elif player == RANDOM_PLAYER:
            column = _random_move(heights)
        elif player == BLOCKING_PLAYER:
            column = _blocking_move(bits, mover, heights)
        else:
            column = _lookahead_move(bits, mover, heights, LOOKAHEAD_PLAYER - player)
        if mover == track:
            _note_tactics(bits, mover, heights, column, stats)
            _note_forks(bits, mover, heights, column, stats)
        if column < 0 or column >= COLUMNS or heights[column] == ROWS:
            return 3 - mover, moves
        bits[mover] |= _cell_bit(column, heights[column])
        if first >= 0 and not window:
            _update_first_layer(genomes[first], sizes[0], first_layers[1], column, heights[column], 1 if mover == 1 else -1)
        if second >= 0 and not window:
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
    temperature: float,
) -> np.ndarray:
    """main.opponent_points for the network genomes[0]: for each opponent, the points
    from two games against it, one moving first and one moving second.

    genomes: float32 table of genomes, one per row. sizes: the two hidden layer sizes and the network kind.
    opponents: a player code per opponent: k (>= 1) for the network genomes[k],
    RANDOM_PLAYER or BLOCKING_PLAYER. seed: seeds the random choices. temperature: see _play_match.
    """
    np.random.seed(seed)
    bits = np.zeros(3, dtype=np.int64)
    heights = np.zeros(COLUMNS, dtype=np.int64)
    first_layers = np.empty((3, sizes[0]), dtype=np.float32)
    h1 = np.empty(sizes[0], dtype=np.float32)
    h2 = np.empty(sizes[1], dtype=np.float32)
    no_stats = np.zeros(4, dtype=np.int64)
    points = np.zeros(len(opponents))
    for i in range(len(opponents)):
        opponent = opponents[i]
        winner, moves = _play_match(genomes, sizes, 0, opponent, bits, heights, first_layers, h1, h2, 0, no_stats, temperature)
        first = _game_points(winner, 1, moves, win_points, draw_points, loss_survival_points)
        winner, moves = _play_match(genomes, sizes, opponent, 0, bits, heights, first_layers, h1, h2, 0, no_stats, temperature)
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
    points = opponent_points(genomes, sizes, opponents, seed, win_points, draw_points, loss_survival_points, 0.0)
    return points.sum() / (2 * len(opponents))


@njit(cache=True)
def win_count(
    genome: np.ndarray, sizes: np.ndarray, opponent: int, network_first: bool, games: int, seed: int, stats: np.ndarray
) -> int:
    """main.win_count: how many of `games` games the network `genome` wins against the
    fixed opponent with code `opponent`, always moving first or always second. Adds the
    network's tactics in these games to `stats` (see _note_tactics and _note_forks).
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
            winner, _moves = _play_match(genomes, sizes, 0, opponent, bits, heights, first_layers, h1, h2, 1, stats, 0.0)
            wins += winner == 1
        else:
            winner, _moves = _play_match(genomes, sizes, opponent, 0, bits, heights, first_layers, h1, h2, 2, stats, 0.0)
            wins += winner == 2
    return wins
