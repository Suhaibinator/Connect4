"""Evolve neural networks that play Connect 4, using a genetic algorithm (DEAP)."""

import ast
import ctypes
import multiprocessing
import os
import pickle
import random
import signal
import sys
import traceback
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from math import prod
from multiprocessing.connection import Connection, wait
from multiprocessing.process import BaseProcess
from multiprocessing.shared_memory import SharedMemory
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from deap import base, creator

from game import _COLUMN_BITS, COLUMNS, PLAYER1, PLAYER2, ROWS, Game, MoveResult, _has_four

if TYPE_CHECKING:
    from multiprocessing.sharedctypes import Synchronized

    from torch.nn import Module

# Every setting below in CAPITALS that is read with setting() can be overridden, without
# editing this file, by an environment variable CONNECT4_<NAME> holding a Python literal:
# CONNECT4_GENERATIONS=2000 or CONNECT4_HIDDEN_SIZES="(32, 16)". Cluster jobs use these.
_SETTINGS: dict[str, object] = {}  # name -> value, for every setting read


def setting[T](name: str, default: T) -> T:
    text = os.environ.get(f"CONNECT4_{name}")
    value: T = default if text is None else ast.literal_eval(text)
    if type(value) is not type(default) and not (type(default) is float and type(value) is int):
        raise SystemExit(f"CONNECT4_{name}={text!r}: expected a value like {default!r}")
    _SETTINGS[name] = value
    return value


# Evolution
POPULATION_SIZE = setting("POPULATION_SIZE", 300)
GENERATIONS = setting("GENERATIONS", 10000)
ELITE_COUNT = setting("ELITE_COUNT", 5)  # best networks copied into the next generation unchanged
CROSSOVER_PROBABILITY = setting("CROSSOVER_PROBABILITY", 0.5)
MUTATION_PROBABILITY = setting("MUTATION_PROBABILITY", 1.0)  # chance each offspring is mutated
MUTATION_SIGMA = setting("MUTATION_SIGMA", 0.2)  # standard deviation of the Gaussian noise added to a gene
MUTATION_GENE_PROBABILITY = setting("MUTATION_GENE_PROBABILITY", 0.1)  # chance each gene of a mutant is changed
TOURNAMENT_SIZE = setting("TOURNAMENT_SIZE", 3)

# Fitness: each network plays every opponent below once from each side.
BLOCKER_OPPONENT_PAIRS = setting("BLOCKER_OPPONENT_PAIRS", 40)  # pairs of games against blocking_player
LOOKAHEAD_OPPONENT_PAIRS = setting("LOOKAHEAD_OPPONENT_PAIRS", 0)  # pairs of games against lookahead_player(LOOKAHEAD_DEPTH)
LOOKAHEAD_DEPTH = setting("LOOKAHEAD_DEPTH", 3)  # it sees forced wins and losses LOOKAHEAD_DEPTH + 1 moves ahead
CHAMPION_OPPONENTS = setting("CHAMPION_OPPONENTS", 40)  # networks from the hall of fame, the same ones for the whole generation

# Hall of fame: past generations' best networks, which CHAMPION_OPPONENTS are drawn from.
HALL_OF_FAME_EVERY = setting("HALL_OF_FAME_EVERY", 10)  # add the generation's best network every this many generations
HALL_OF_FAME_SIZE = setting("HALL_OF_FAME_SIZE", 1000)  # once full, each new network replaces a random one

# In training games, a network plays a column drawn with probability proportional to
# exp(score / TRAINING_TEMPERATURE), instead of always its top-scoring column. Without
# it, two networks only ever play the same two games, so evolution can win by
# memorising lines rather than by reading the board. The network's own scores set the
# odds, so evolution can make it as decisive as it likes. 0 = always the top column.
# Benchmarks and play.py always use the top column.
TRAINING_TEMPERATURE = setting("TRAINING_TEMPERATURE", 1.0)

# Points per game; fitness is the average.
WIN_POINTS = setting("WIN_POINTS", 1.0)
WIN_SPEED_POINTS = setting("WIN_SPEED_POINTS", 0.25)  # a win loses up to this, in proportion to how long the game lasted
DRAW_POINTS = setting("DRAW_POINTS", 0.5)
LOSS_SURVIVAL_POINTS = setting("LOSS_SURVIVAL_POINTS", 0.25)  # a loss earns up to this, in proportion to how long the game lasted

# Speed
# Score networks with fast_eval (compiled with Numba, many times faster) instead of
# evaluate below. Both compute the same fitness; evaluate is the readable reference.
COMPILED = True


def performance_cores() -> int:
    """The CPU cores to score on. On Apple silicon, only the performance cores: a compiled
    network is scored in about 0.1 ms, so a generation is over in a millisecond or two
    and waits for its slowest network, which an efficiency core makes later, not sooner.
    """
    count = ctypes.c_int(0)
    size = ctypes.c_size_t(ctypes.sizeof(count))
    if sys.platform == "darwin":
        name = b"hw.perflevel0.physicalcpu"
        if ctypes.CDLL(None).sysctlbyname(name, ctypes.byref(count), ctypes.byref(size), None, 0) != 0:
            count.value = 0
    return count.value or os.cpu_count() or 1


# Processes that score networks in parallel; 1 = no extra processes. Uncompiled games
# are slow enough that the efficiency cores help too.
WORKERS = setting("WORKERS", performance_cores() if COMPILED else os.cpu_count() or 1)

# Benchmark
BENCHMARK_EVERY = setting("BENCHMARK_EVERY", 25)  # generations
BENCHMARK_GAMES = setting("BENCHMARK_GAMES", 200)  # per opponent, per side

# The network (neural_net.YourNetwork with LAYER_SIZES): one small network scores each
# column from the 7 x 7 cells centred on the cell a chip dropped there would land in
# (+1 mine, -1 theirs, 0 empty, and a 1 for each window cell off the board), and the
# highest-scoring column that has room is played. The same weights score every column,
# so a pattern it learns, like three in a row with a gap, counts wherever it appears.
HIDDEN_SIZES = setting("HIDDEN_SIZES", (16, 8))
WINDOW_SIZE = 7  # must match fast_eval.WINDOW_SIZE
WINDOW_CELLS = WINDOW_SIZE * WINDOW_SIZE
# Line inputs: the network also sees, for each line of four cells through the landing
# cell (any direction), what its other 3 cells hold: how many are mine, theirs, empty
# and playable now, and empty but not yet playable. It gets a count of lines for each of
# the 20 possible mixes, so whatever it learns about a mix counts in every direction.
# And the same for the cell above the landing cell, once the chip is in (what the move
# opens up). Lines of four are only the win rule: what each mix is worth is evolved.
LINE_INPUTS = setting("LINE_INPUTS", True)
MIXES = [(m, t, p) for m in range(4) for t in range(4 - m) for p in range(4 - m - t)]  # = fast_eval.MIXES
LINE_DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))  # (rows up, columns right)
LAYER_SIZES = (2 * WINDOW_CELLS + 2 * len(MIXES) * LINE_INPUTS, *HIDDEN_SIZES, 1)
# Training runs the network in numpy (column_scores) or Numba, so neither this module
# nor its worker processes need to load PyTorch.

# Shapes of the network's weights and biases, in the order a genome stores them
# (the order of YourNetwork.parameters(): each layer's weight matrix, then its bias).
PARAM_SHAPES = [
    shape for inputs, outputs in zip(LAYER_SIZES, LAYER_SIZES[1:]) for shape in ((outputs, inputs), (outputs,))
]
NUM_PARAMS = sum(prod(shape) for shape in PARAM_SHAPES)  # genes per genome

Params = list[np.ndarray]
Player = Callable[[Game], int]  # picks a column for the player to move


if TYPE_CHECKING:
    # DEAP's creator builds these classes while the program runs, so type checkers
    # can't see them; this describes them. (Saved populations store how to rebuild
    # the creator classes, so they must stay creator classes at runtime.)
    class Individual(list[float]):
        """A genome (the network's weights as a flat list of floats) and its fitness."""

        fitness: base.Fitness

        def __init__(self, genes: Iterable[float] = ()) -> None: ...

else:
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMax)
    Individual = creator.Individual


def fitness_of(individual: Individual) -> float:
    return individual.fitness.values[0]


def best_of(population: list[Individual]) -> Individual:
    return max(population, key=fitness_of)


# ---- The network -------------------------------------------------------------


def decode(vector: list[float] | np.ndarray) -> Params:
    """Split a genome into the network's weight matrices and bias vectors."""
    flat = np.asarray(vector, dtype=np.float32)
    params, start = [], 0
    for shape in PARAM_SHAPES:
        size = prod(shape)
        params.append(flat[start : start + size].reshape(shape))
        start += size
    return params


def genotype_to_phenotype(vector: list[float]) -> "Module":
    """Build a PyTorch network from a genome, e.g. to use a trained individual elsewhere.

    Feed it encode(game). It picks the top column even if that column is full (whose
    score means nothing).
    """
    from torch import from_numpy

    from neural_net import YourNetwork

    net = YourNetwork(*LAYER_SIZES)
    params = list(net.parameters())
    if [tuple(p.shape) for p in params] != PARAM_SHAPES:
        raise ValueError("YourNetwork's parameters don't match LAYER_SIZES")
    for param, values in zip(params, decode(vector)):
        param.data = from_numpy(values.copy())
    return net


# For "window" networks: the board view padded with 3 rows below and 4 above (so even a
# full column's window fits) and 3 columns on each side, and the matching off-board flags.
_PAD = ((WINDOW_SIZE // 2, WINDOW_SIZE // 2 + 1), (WINDOW_SIZE // 2, WINDOW_SIZE // 2))
_OFF_BOARD_WINDOWS = np.lib.stride_tricks.sliding_window_view(
    np.pad(np.zeros((ROWS, COLUMNS), dtype=np.float32), _PAD, constant_values=1), (WINDOW_SIZE, WINDOW_SIZE)
)
_ALL_COLUMNS = np.arange(COLUMNS)


def encode(game: Game) -> np.ndarray:
    """The network's input, from the view of the player to move: a row per column, the
    7 x 7 window around that column's landing cell (+1 mine, -1 theirs, 0 empty; bottom
    row first), then its off-board flags, then with LINE_INPUTS its line_counts.
    """
    view = game.perspective(game.current_player)
    board = np.pad(view.reshape(ROWS, COLUMNS)[::-1], _PAD)  # bottom row first
    windows = np.lib.stride_tricks.sliding_window_view(board, (WINDOW_SIZE, WINDOW_SIZE))
    heights = np.asarray(game.column_heights)
    cells = windows[heights, _ALL_COLUMNS].reshape(COLUMNS, WINDOW_CELLS)
    off_board = _OFF_BOARD_WINDOWS[heights, _ALL_COLUMNS].reshape(COLUMNS, WINDOW_CELLS)
    if not LINE_INPUTS:
        return np.concatenate([cells, off_board], axis=1)
    return np.concatenate([cells, off_board, line_counts(view.reshape(ROWS, COLUMNS)[::-1], heights)], axis=1)


_MIX_INDEX = {mix: i for i, mix in enumerate(MIXES)}


def line_counts(cells: np.ndarray, heights: np.ndarray) -> np.ndarray:
    """For each column: how many lines of four through its landing cell have each mix of
    other cells (MIXES), then the same for the cell above it once the chip is in (all 0
    for a full column). cells: +1 mine, -1 theirs, 0 empty, bottom row first.
    """
    counts = np.zeros((COLUMNS, 2 * len(MIXES)), dtype=np.float32)
    cells, heights = cells.copy(), heights.copy()
    for column in range(COLUMNS):
        height = heights[column]
        if height == ROWS:
            continue
        _count_lines(cells, heights, height, column, counts[column, : len(MIXES)])
        if height + 1 < ROWS:
            cells[height, column], heights[column] = 1, height + 1
            _count_lines(cells, heights, height + 1, column, counts[column, len(MIXES) :])
            cells[height, column], heights[column] = 0, height
    return counts


def _count_lines(cells: np.ndarray, heights: np.ndarray, row: int, column: int, counts: np.ndarray) -> None:
    for up, right in LINE_DIRECTIONS:
        for first in range(-3, 1):
            line = [(row + j * up, column + j * right) for j in range(first, first + 4)]
            if not all(0 <= r < ROWS and 0 <= c < COLUMNS for r, c in line):
                continue
            others = [(r, c) for r, c in line if (r, c) != (row, column)]
            mine = sum(cells[r, c] > 0 for r, c in others)
            theirs = sum(cells[r, c] < 0 for r, c in others)
            playable = sum(cells[r, c] == 0 and heights[c] == r for r, c in others)
            counts[_MIX_INDEX[mine, theirs, playable]] += 1


def column_scores(params: Params, board: np.ndarray) -> np.ndarray:
    """The network's score for each column, computed in numpy, from encode(game).

    For a network this small, numpy is many times faster than PyTorch.
    """
    w1, b1, w2, b2, w3, b3 = params
    hidden = np.tanh(board @ w1.T + b1)  # a row per column
    hidden = np.tanh(hidden @ w2.T + b2)
    return (hidden @ w3.T + b3).ravel()


def choose_column(params: Params, board: np.ndarray) -> int:
    """The column YourNetwork.forward would pick: the highest-scoring one, full or not."""
    return int(np.argmax(column_scores(params, board)))


def network_move(params: Params, game: Game, temperature: float = 0.0) -> int:
    """The network's move: its highest-scoring column that has room. With a temperature
    above 0, a column drawn with probability proportional to exp(score / temperature).
    """
    scores = column_scores(params, encode(game))
    for column in range(COLUMNS):
        if game.column_heights[column] == ROWS:
            scores[column] = -np.inf
    if temperature <= 0:
        return int(np.argmax(scores))
    weights = np.exp((scores - scores.max()) / temperature)
    return random.choices(range(COLUMNS), weights=weights.tolist())[0]


def network_player(params: Params, temperature: float = 0.0) -> Player:
    return lambda game: network_move(params, game, temperature)


def load_best(path: str = "population.pkl") -> Params:
    """The highest-fitness network from a population saved by a training run."""
    with open(path, "rb") as f:
        population: list[Individual] = pickle.load(f)
    return decode(best_of(population))


# ---- Fixed opponents -----------------------------------------------------------


def random_player(game: Game) -> int:
    return random.choice(game.valid_moves())


def blocking_player(game: Game) -> int:
    """Win if possible, otherwise block the opponent's winning move, otherwise play randomly."""
    me = game.current_player
    column = game.first_winning_move(me)
    if column is None:
        column = game.first_winning_move(PLAYER2 if me == PLAYER1 else PLAYER1)
        if column is None:
            return random.choice(game.valid_moves())
    return column


def _negamax(me: int, them: int, heights: list[int], depth: int) -> int:
    """> 0 if the player to move (bitboard `me`) can force a win within depth + 1 of its
    moves (sooner = larger), < 0 if the opponent can, else 0. fast_eval._negamax.
    """
    moves = [column for column in range(COLUMNS) if heights[column] < ROWS]
    for column in moves:
        if _has_four(me | 1 << column * _COLUMN_BITS + heights[column]):
            return depth + 1
    if depth == 0 or not moves:
        return 0
    best = -1000
    for column in moves:
        cell = 1 << column * _COLUMN_BITS + heights[column]
        heights[column] += 1
        best = max(best, -_negamax(them, me | cell, heights, depth - 1))
        heights[column] -= 1
    return best


def lookahead_player(depth: int) -> Player:
    """A player that plays the move with the best forced result depth + 1 moves ahead
    (a win now first), a random one among equals: with depth 0, the blocker without the
    block. fast_eval._lookahead_move.
    """

    def player(game: Game) -> int:
        me = game.current_player
        mine, theirs = game._bits[me], game._bits[PLAYER2 if me == PLAYER1 else PLAYER1]
        heights = list(game.column_heights)
        best, choices = -100000, []
        for column in game.valid_moves():
            after = mine | 1 << column * _COLUMN_BITS + heights[column]
            if _has_four(after):
                value = 1000
            elif depth > 0:
                heights[column] += 1
                value = -_negamax(theirs, after, heights, depth - 1)
                heights[column] -= 1
            else:
                value = 0
            if value > best:
                best, choices = value, [column]
            elif value == best:
                choices.append(column)
        return random.choice(choices)

    return player


# ---- Games and fitness -----------------------------------------------------------


def play_match(first: Player, second: Player) -> tuple[int, int]:
    """Play one game. Returns the winner (PLAYER1, PLAYER2, or 0 for a draw) and the moves played.

    A move into a full column loses the game.
    """
    game = Game()
    players = {PLAYER1: first, PLAYER2: second}
    while True:
        mover = game.current_player
        result = game.play(players[mover](game))
        if result == MoveResult.INVALID_MOVE:
            return (PLAYER2 if mover == PLAYER1 else PLAYER1), game.num_moves
        if result == MoveResult.PLAYER1_WON:
            return PLAYER1, game.num_moves
        if result == MoveResult.PLAYER2_WON:
            return PLAYER2, game.num_moves
        if result == MoveResult.DRAW:
            return 0, game.num_moves


def game_points(winner: int, me: int, num_moves: int) -> float:
    if winner == me:
        return WIN_POINTS - WIN_SPEED_POINTS * num_moves / (ROWS * COLUMNS)
    if winner == 0:
        return DRAW_POINTS
    return LOSS_SURVIVAL_POINTS * num_moves / (ROWS * COLUMNS)


def evaluate(network: Player, network_opponents: list[Player]) -> float:
    """Average points per game, playing each opponent once as each player:
    `network_opponents`, then the blockers and look-ahead players.
    """
    opponents = (
        network_opponents
        + [blocking_player] * BLOCKER_OPPONENT_PAIRS
        + [lookahead_player(LOOKAHEAD_DEPTH)] * LOOKAHEAD_OPPONENT_PAIRS
    )
    points = 0.0
    for opponent in opponents:
        winner, moves = play_match(network, opponent)
        points += game_points(winner, PLAYER1, moves)
        winner, moves = play_match(opponent, network)
        points += game_points(winner, PLAYER2, moves)
    return points / (2 * len(opponents))


# ---- Scoring a generation, in parallel ---------------------------------------------
# The genomes live in one table: rows 0 to POPULATION_SIZE - 1 hold the population,
# and the rows after it hold the hall of fame. With worker processes, the table is in shared memory, so each
# generation's genomes are written once and every worker reads them without a copy.
# Each worker takes the next unscored network from a shared counter until none are
# left, so faster cores simply score more of them. Workers build only the networks
# they play, and keep them until the next generation.

_CHAMPION_ROWS = POPULATION_SIZE  # first champion row
_TABLE_ROWS = POPULATION_SIZE + HALL_OF_FAME_SIZE
_table: np.ndarray | None = None
_generation_id = 0
_networks: dict[int, Player] = {}  # this process's built networks, by table row
_networks_generation = -1
_next_item: "Synchronized[int] | None" = None  # in a worker: the counter take() shares out work with
_worker_number = 0  # in a worker: which one it is (0 to WORKERS - 1)


def _table_shape() -> tuple[int, int]:
    return (_TABLE_ROWS, NUM_PARAMS)


def _network(row: int, generation_id: int) -> Player:
    global _networks_generation
    if generation_id != _networks_generation:
        _networks.clear()
        _networks_generation = generation_id
    if row not in _networks:
        assert _table is not None
        _networks[row] = network_player(decode(_table[row].copy()), TRAINING_TEMPERATURE)
    return _networks[row]


def score_network(generation_id: int, champion_rows: list[int], index: int) -> float:
    """The fitness of the network in table row `index`, against the hall of fame networks
    in table rows `champion_rows`, the blockers and the look-ahead players.
    """
    if COMPILED:
        return _evaluate_compiled(index, champion_rows)
    opponents = [_network(row, generation_id) for row in champion_rows]
    return evaluate(_network(index, generation_id), opponents)


# fast_eval's inputs that don't change: the hidden layer sizes and number of line
# inputs, and (by the number of network opponents) the opponent codes.
_NETWORK_SIZES = np.array([*HIDDEN_SIZES, 2 * len(MIXES) * LINE_INPUTS], dtype=np.int64)
_compiled_opponents: dict[int, np.ndarray] = {}


def _evaluate_compiled(index: int, opponent_rows: list[int]) -> float:
    """score_network for the network in table row `index` against the networks in
    `opponent_rows` (and the fixed opponents), computed by fast_eval.
    """
    import fast_eval  # imported when first needed: loading Numba takes a moment

    assert _table is not None
    genomes = _table[[index] + opponent_rows]  # row 0 is the network being scored
    opponents = _compiled_opponents.get(len(opponent_rows))
    if opponents is None:
        fixed = [fast_eval.BLOCKING_PLAYER] * BLOCKER_OPPONENT_PAIRS
        fixed += [fast_eval.LOOKAHEAD_PLAYER - LOOKAHEAD_DEPTH] * LOOKAHEAD_OPPONENT_PAIRS
        opponents = np.array(list(range(1, len(opponent_rows) + 1)) + fixed, dtype=np.int64)
        _compiled_opponents[len(opponent_rows)] = opponents
    return fast_eval.evaluate_genome(
        genomes,
        _NETWORK_SIZES,
        opponents,
        random.getrandbits(63),
        WIN_POINTS,
        WIN_SPEED_POINTS,
        DRAW_POINTS,
        LOSS_SURVIVAL_POINTS,
        TRAINING_TEMPERATURE,
    )


def take(count: int) -> Iterator[int]:
    """In a worker: the numbers 0 to count - 1 that no other worker has taken yet, one at
    a time. Workers that finish their items sooner take more of them, so every core
    stays busy until the end.
    """
    assert _next_item is not None
    # Each worker's first item is the one with its number (the counter starts after
    # them), so the workers don't all queue for the counter at the start.
    if _worker_number < count:
        yield _worker_number
    lock, counter = _next_item.get_lock(), _next_item.get_obj()
    while True:
        with lock:
            item = counter.value
            counter.value = item + 1
        if item >= count:
            return
        yield item


def score_networks(generation_id: int, champion_rows: list[int], count: int) -> list[tuple[int, float]]:
    """Worker task: score networks in table rows 0 to count - 1, those this worker
    takes. Returns (row, fitness) pairs.
    """
    return [(row, score_network(generation_id, champion_rows, row)) for row in take(count)]


def _worker_main(connection: Connection, table_name: str, next_item: "Synchronized[int]", number: int) -> None:
    """A worker process: runs the functions the main process sends until told to stop."""
    global _table, _next_item, _worker_number
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # on Ctrl-C the main process stops the workers
    memory = SharedMemory(name=table_name, track=False)
    _table = np.ndarray(_table_shape(), dtype=np.float32, buffer=memory.buf)
    _next_item = next_item
    _worker_number = number
    if COMPILED:  # load the compiled code now, so the first generation doesn't wait for it
        _evaluate_compiled(0, [1])
    connection.send("ready")
    while True:
        try:
            message = connection.recv()
        except EOFError:  # the main process has gone
            message = None
        if message is None:
            # Exit now: a normal exit tidies up the whole interpreter (Numba included),
            # which takes a tenth of a second or more. There is nothing else to save.
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)
        function, args = message
        try:
            reply = (True, function(*args))
        except Exception:
            reply = (False, traceback.format_exc())
        connection.send(reply)


class Workers:
    """Worker processes that share the genome table with this one.

    run() calls a function in every worker at once; the functions share out their work
    with take(). Each worker has its own pipe, so a generation costs a few small
    messages, much less than a multiprocessing.Pool task per network.
    """

    def __init__(self, count: int) -> None:
        rows, genes = _table_shape()
        self._memory = SharedMemory(create=True, size=rows * genes * np.dtype(np.float32).itemsize)
        self.table = np.ndarray((rows, genes), dtype=np.float32, buffer=self._memory.buf)
        # "spawn" starts clean processes (forking a process that has loaded numpy's
        # libraries is unreliable on macOS). They're started once and reused every generation.
        context = multiprocessing.get_context("spawn")
        self._next_item = context.Value("q", 0, lock=context.Lock())
        self._connections: list[Connection] = []
        self._processes: list[BaseProcess] = []
        self._starting: list[Connection] = []  # workers that haven't said they're ready
        self._running = False  # whether start() has been called without finish()
        try:
            for number in range(count):
                mine, theirs = context.Pipe()
                process = context.Process(
                    target=_worker_main, args=(theirs, self._memory.name, self._next_item, number), daemon=True
                )
                process.start()
                theirs.close()
                self._connections.append(mine)
                self._processes.append(process)
        except BaseException:
            self.close()
            raise
        self._starting = list(self._connections)

    def ready(self) -> bool:
        """Whether every worker has started (which takes a few tenths of a second)."""
        for process in self._processes:
            if process.exitcode is not None:
                raise RuntimeError("a worker process stopped unexpectedly")
        for connection in list(self._starting):
            if connection.poll():
                self._receive(connection)  # "ready"
                self._starting.remove(connection)
        return not self._starting

    @staticmethod
    def _receive(connection: Connection) -> Any:
        try:
            return connection.recv()
        except EOFError:
            raise RuntimeError("a worker process stopped unexpectedly") from None

    def run[T](self, function: Callable[..., T], *args: object) -> list[T]:
        """function(*args) in every worker; their results, in worker order."""
        self.start(function, *args)
        return self.finish()

    def start(self, function: Callable[..., object], *args: object) -> None:
        """run() in two steps: this starts function(*args) in every worker, and finish()
        waits for their results.
        """
        if self._running:
            raise RuntimeError("the workers are still running something")
        while not self.ready():
            wait([*self._starting, *(process.sentinel for process in self._processes)])
        with self._next_item.get_lock():
            self._next_item.get_obj().value = len(self._processes)  # see take()
        message = pickle.dumps((function, args))
        for connection in self._connections:
            connection.send_bytes(message)
        self._running = True

    def finish(self) -> list[Any]:
        """The results of the function start() started, in worker order."""
        self._running = False
        results = []
        pending: dict[Any, int] = {connection: i for i, connection in enumerate(self._connections)}
        sentinels = [process.sentinel for process in self._processes]
        failure = None
        while pending:
            for ready in wait([*pending, *sentinels]):
                worker = pending.pop(ready, None)
                if worker is None:
                    raise RuntimeError("a worker process stopped unexpectedly")
                ok, value = self._receive(self._connections[worker])
                if ok:
                    results.append((worker, value))
                elif failure is None:
                    failure = value
        if failure is not None:
            raise RuntimeError(f"a worker process failed:\n{failure}")
        return [value for _, value in sorted(results, key=lambda result: result[0])]

    def close(self) -> None:
        for connection in self._connections:
            try:
                connection.send(None)
            except OSError:
                pass
        for process in self._processes:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join()
        for connection in self._connections:
            connection.close()
        self.table = np.empty((0, 0), dtype=np.float32)  # release the buffer before closing it
        self._memory.close()
        self._memory.unlink()


@contextmanager
def worker_pool() -> Iterator[Workers | None]:
    """WORKERS processes for scoring, sharing the genome table with this one.

    Yields None (score in this process) when WORKERS is 1.
    """
    global _table
    if WORKERS == 1:
        yield None
        return
    workers = Workers(WORKERS)
    try:
        _table = workers.table
        yield workers
    finally:
        _table = None
        workers.close()


def _writable_table(pool: Workers | None) -> np.ndarray:
    """The genome table: shared with `pool`'s workers, or private when there are none."""
    global _table
    if pool is not None:
        return pool.table
    if _table is None:  # no shared table (no workers): use a private one
        _table = np.zeros(_table_shape(), dtype=np.float32)
    return _table


def score_genomes(genomes: np.ndarray, champions: list[np.ndarray], pool: Workers | None = None) -> np.ndarray:
    """The fitness of each row of `genomes` (one genome per row), with `champions` as the
    hall of fame, splitting the work across `pool` if given (from worker_pool()).
    """
    table = _writable_table(pool)
    if champions:
        table[_CHAMPION_ROWS : _CHAMPION_ROWS + len(champions)] = champions
    return start_scoring(genomes, pool, len(champions))()


def start_scoring(genomes: np.ndarray, pool: Workers | None, hall_of_fame_count: int) -> Callable[[], np.ndarray]:
    """Start scoring `genomes` against CHAMPION_OPPONENTS networks drawn from the first
    `hall_of_fame_count` hall of fame rows (the same ones for every network) and the
    blockers. Returns a function that waits for the fitness. With workers, this process
    is free in between.
    """
    global _generation_id
    table = _writable_table(pool)
    table[: len(genomes)] = genomes
    _generation_id += 1
    drawn = random.sample(range(hall_of_fame_count), min(CHAMPION_OPPONENTS, hall_of_fame_count))
    args = (_generation_id, [_CHAMPION_ROWS + row for row in drawn])
    if not drawn and BLOCKER_OPPONENT_PAIRS + LOOKAHEAD_OPPONENT_PAIRS == 0:
        raise ValueError("no opponents to score against: set BLOCKER_OPPONENT_PAIRS or LOOKAHEAD_OPPONENT_PAIRS")
    fitness = np.empty(len(genomes))
    # While the workers start, compiled scoring is quick enough to do here (rather than wait).
    if pool is None or (COMPILED and not pool.ready()):
        for row in range(len(genomes)):
            fitness[row] = score_network(*args, row)
        return lambda: fitness
    pool.start(score_networks, *args, len(genomes))

    def finish() -> np.ndarray:
        for part in pool.finish():
            for row, score in part:
                fitness[row] = score
        return fitness

    return finish


# ---- Benchmark: the best network against fixed opponents only ---------------------
# Fitness mixes in opponents from the population, which change every generation.
# These opponents never change, so the best network's win rate against them shows
# whether training is actually producing a better player.

BENCHMARK_OPPONENTS: dict[str, Player] = {"random": random_player, "blocker": blocking_player}


def win_count(network: Player, opponent: Player, network_first: bool, games: int) -> int:
    wins = 0
    for _ in range(games):
        if network_first:
            wins += play_match(network, opponent)[0] == PLAYER1
        else:
            wins += play_match(opponent, network)[0] == PLAYER2
    return wins


# The benchmark also has two lookahead_player opponents: "look2" sees forced wins and
# losses 2 moves ahead, and "look4" 4 moves ahead; otherwise they play randomly. (They
# measure progress best when LOOKAHEAD_OPPONENT_PAIRS is 0, so they're not also trained
# against.) With COMPILED, it also reports, from the network's games against
# TACTICS_OPPONENT, how often it takes a win it has, blocks the opponent's only winning
# move when it has no win itself, and stops a fork (when some of its moves would let the
# opponent make two winning threats at once, and others wouldn't, whether it picks one
# that doesn't). Only measured, never rewarded.
LOOKAHEAD_OPPONENTS = {"look2": 1, "look4": 3}  # name: search depth (moves ahead - 1)
TACTICS_OPPONENT = "look4"


def _compiled_win_count(genome: np.ndarray, name: str, network_first: bool, games: int, stats: np.ndarray) -> int:
    """win_count by fast_eval; adds the network's tactics to `stats` (fast_eval._note_tactics)."""
    import fast_eval

    if name in LOOKAHEAD_OPPONENTS:
        code = fast_eval.LOOKAHEAD_PLAYER - LOOKAHEAD_OPPONENTS[name]
    else:
        code = {"random": fast_eval.RANDOM_PLAYER, "blocker": fast_eval.BLOCKING_PLAYER}[name]
    return fast_eval.win_count(genome, _NETWORK_SIZES, code, network_first, games, random.getrandbits(63), stats)


def benchmark(genome: list[float] | np.ndarray) -> str:
    """The benchmark line for one network (BENCHMARK_GAMES per opponent and side).

    With COMPILED, fast_eval plays the games and counts the tactics; otherwise they're
    played in Python.
    """
    names = list(BENCHMARK_OPPONENTS) + list(LOOKAHEAD_OPPONENTS)
    matchups = [(name, first) for name in names for first in (True, False)]
    tactic_counts = None
    if COMPILED:
        genes = np.asarray(genome, dtype=np.float32)
        stats = {name: np.zeros(6, dtype=np.int64) for name in names}
        wins = [_compiled_win_count(genes, name, first, BENCHMARK_GAMES, stats[name]) for name, first in matchups]
        tactic_counts = stats[TACTICS_OPPONENT]
    else:
        network = network_player(decode(genome))
        opponents = BENCHMARK_OPPONENTS | {name: lookahead_player(depth) for name, depth in LOOKAHEAD_OPPONENTS.items()}
        wins = [win_count(network, opponents[name], first, BENCHMARK_GAMES) for name, first in matchups]
    rates = iter(count / BENCHMARK_GAMES for count in wins)
    line = "  Best network wins (first/second)  " + "  ".join(f"{name} {next(rates):.0%}/{next(rates):.0%}" for name in names)
    if tactic_counts is not None:
        chances, takes, threats, blocks, forks, stopped = tactic_counts.tolist()
        line += (
            f"  |  vs {TACTICS_OPPONENT}: takes wins {takes / max(chances, 1):.0%}, blocks {blocks / max(threats, 1):.0%},"
            f" stops forks {stopped / max(forks, 1):.0%}"
        )
    return line


def print_benchmark(population: list[Individual]) -> None:
    print(benchmark(best_of(population)))


# ---- Evolution -------------------------------------------------------------------
# The population is a matrix, one genome per row, and the genetic operators work on
# all of it at once in numpy. They are DEAP's selBest, selTournament, cxTwoPoint and
# mutGaussian, with the same probabilities, but much faster than DEAP's per-gene Python.

_rng = np.random.default_rng()


def random_genomes(count: int) -> np.ndarray:
    return _rng.uniform(-1.0, 1.0, (count, NUM_PARAMS))


def select_best(fitness: np.ndarray, count: int) -> np.ndarray:
    """Rows of the `count` fittest genomes, fittest first (ties: earlier row first), like tools.selBest."""
    return np.argsort(-fitness, kind="stable")[:count]


class Variation(NamedTuple):
    """next_generation's random choices. None of them depend on fitness, so they can be
    drawn while the generation before is being scored.
    """

    aspirants: np.ndarray  # each tournament's genomes (rows), drawn with replacement
    crossed: np.ndarray  # the offspring pairs (0-1, 2-3, ...) that cross over, by pair number
    swapped: np.ndarray  # for each crossed pair, the genes it swaps
    mutants: np.ndarray  # the offspring that mutate
    noise: np.ndarray  # for each mutant, what's added to each gene (mostly 0)


def draw_variation() -> Variation:
    """Like DEAP's selTournament, cxTwoPoint and mutGaussian, for POPULATION_SIZE - ELITE_COUNT offspring."""
    offspring = POPULATION_SIZE - ELITE_COUNT
    aspirants = _rng.integers(0, POPULATION_SIZE, (offspring, TOURNAMENT_SIZE))

    crossed = np.flatnonzero(_rng.random(offspring // 2) < CROSSOVER_PROBABILITY)
    point1 = _rng.integers(1, NUM_PARAMS + 1, len(crossed))  # random.randint(1, size)
    point2 = _rng.integers(1, NUM_PARAMS, len(crossed))  # random.randint(1, size - 1)
    point2 += point2 >= point1  # so the points differ
    start, stop = np.minimum(point1, point2), np.maximum(point1, point2)
    genes = np.arange(NUM_PARAMS)
    swapped = (genes >= start[:, None]) & (genes < stop[:, None])

    mutants = np.flatnonzero(_rng.random(offspring) < MUTATION_PROBABILITY)
    changed = _rng.random((len(mutants), NUM_PARAMS)) < MUTATION_GENE_PROBABILITY
    noise = np.zeros(changed.shape)
    noise[changed] = _rng.normal(0.0, MUTATION_SIGMA, int(changed.sum()))
    return Variation(aspirants, crossed, swapped, mutants, noise)


def next_generation(genomes: np.ndarray, fitness: np.ndarray, variation: Variation | None = None) -> np.ndarray:
    """The elites unchanged, then tournament winners with crossover and mutation applied."""
    if variation is None:
        variation = draw_variation()
    elites = genomes[select_best(fitness, ELITE_COUNT)]
    # Each tournament's winner is its fittest aspirant (ties: the first drawn).
    aspirants = variation.aspirants
    offspring = genomes[aspirants[np.arange(len(aspirants)), np.argmax(fitness[aspirants], axis=1)]]
    first, second = 2 * variation.crossed, 2 * variation.crossed + 1
    offspring[first], offspring[second] = (
        np.where(variation.swapped, offspring[second], offspring[first]),
        np.where(variation.swapped, offspring[first], offspring[second]),
    )
    offspring[variation.mutants] += variation.noise
    return np.concatenate([elites, offspring])


def to_population(genomes: np.ndarray, fitness: np.ndarray) -> list[Individual]:
    """DEAP individuals, e.g. to save."""
    population = []
    for genes, score in zip(genomes.tolist(), fitness.tolist()):
        individual = Individual(genes)
        individual.fitness.values = (score,)
        population.append(individual)
    return population


def main() -> None:
    names = {name.removeprefix("CONNECT4_") for name in os.environ if name.startswith("CONNECT4_")}
    if unknown := names - _SETTINGS.keys():
        raise SystemExit(f"No such setting: {', '.join(sorted(unknown))}")
    for name in sorted(names):
        print(f"Setting {name} = {_SETTINGS[name]!r}")
    with worker_pool() as pool:
        evolve(pool)


def evolve(pool: Workers | None) -> None:
    genomes = random_genomes(POPULATION_SIZE)
    table = _writable_table(pool)
    hall_of_fame = 0  # rows of the hall of fame filled so far
    fitness = start_scoring(genomes, pool, hall_of_fame)()
    variation = draw_variation()
    print("Generation 0 (random networks)")
    print(benchmark(genomes[np.argmax(fitness)]))

    for generation in range(1, GENERATIONS + 1):
        if (generation - 1) % HALL_OF_FAME_EVERY == 0:
            row = hall_of_fame if hall_of_fame < HALL_OF_FAME_SIZE else random.randrange(HALL_OF_FAME_SIZE)
            table[_CHAMPION_ROWS + row] = genomes[np.argmax(fitness)]
            hall_of_fame = max(hall_of_fame, row + 1)

        # Opponents change every generation, so everyone (elites included) is re-scored.
        genomes = next_generation(genomes, fitness, variation)
        scores = start_scoring(genomes, pool, hall_of_fame)
        variation = draw_variation()  # for the next generation, while the workers score this one
        fitness = scores()

        print(f"Generation {generation}/{GENERATIONS}  best {fitness.max():.3f}  mean {fitness.mean():.3f}")
        if generation % BENCHMARK_EVERY == 0:
            print(benchmark(genomes[np.argmax(fitness)]))

    with open("population.pkl", "wb") as f:
        pickle.dump(to_population(genomes, fitness), f)
    print("Saved the final population to population.pkl")


if __name__ == "__main__":
    main()
