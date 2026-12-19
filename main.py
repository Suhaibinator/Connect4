"""Evolve neural networks that play Connect 4, using a genetic algorithm (DEAP)."""

import multiprocessing
import os
import pickle
import random
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from math import prod
from multiprocessing.pool import Pool
from multiprocessing.shared_memory import SharedMemory
from typing import TYPE_CHECKING

import numpy as np
from deap import base, creator

import fast_eval
from game import COLUMNS, PLAYER1, PLAYER2, ROWS, Game, MoveResult

if TYPE_CHECKING:
    from multiprocessing.sharedctypes import Synchronized

    from torch.nn import Module

# Evolution
POPULATION_SIZE = 100
GENERATIONS = 1000
ELITE_COUNT = 5  # best networks copied into the next generation unchanged
CROSSOVER_PROBABILITY = 0.5
MUTATION_PROBABILITY = 0.2
MUTATION_SIGMA = 0.2  # standard deviation of the Gaussian noise added to a gene
MUTATION_GENE_PROBABILITY = 0.1  # chance each gene of a mutant is changed
TOURNAMENT_SIZE = 3

# Fitness: each network plays every opponent below once from each side.
PEER_OPPONENTS = 10  # networks from the same generation
CHAMPION_OPPONENTS = 5  # past generations' best networks
CHAMPIONS_KEPT = 50  # how many recent champions to draw from
RANDOM_OPPONENT_PAIRS = 5  # pairs of games against random_player
BLOCKER_OPPONENT_PAIRS = 10  # pairs of games against blocking_player

# Points per game; fitness is the average.
WIN_POINTS = 1.0
DRAW_POINTS = 0.5
LOSS_SURVIVAL_POINTS = 0.25  # a loss earns up to this, in proportion to how long the game lasted

# Speed
WORKERS = os.cpu_count() or 1  # processes that score networks in parallel; 1 = no extra processes
# Score networks with fast_eval (compiled with Numba, many times faster) instead of
# evaluate below. Both compute the same fitness; evaluate is the readable reference.
COMPILED = True

# Benchmark
BENCHMARK_EVERY = 25  # generations
BENCHMARK_GAMES = 200  # per opponent, per side

# The network (neural_net.YourNetwork with these sizes): the board's cells in, two
# hidden layers, a score per column out. Training runs it in numpy (column_scores),
# so neither this module nor its worker processes need to load PyTorch.
LAYER_SIZES = (ROWS * COLUMNS, 10, 5, COLUMNS)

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

    Feed it encode(game). It picks the top column even if that column is full.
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


# How each cell (EMPTY, PLAYER1, PLAYER2) looks to the player about to move.
_VIEWS = {
    PLAYER1: np.array([0, 1, -1], dtype=np.float32),
    PLAYER2: np.array([0, -1, 1], dtype=np.float32),
}


def encode(game: Game) -> np.ndarray:
    """The network's input: the board seen by the player to move (+1 mine, -1 theirs, 0 empty)."""
    return _VIEWS[game.current_player][game.board.ravel()]


def column_scores(params: Params, board: np.ndarray) -> np.ndarray:
    """The network's score for each column, computed in numpy.

    For a network this small, numpy is many times faster than PyTorch.
    """
    w1, b1, w2, b2, w3, b3 = params
    hidden = np.tanh(w1 @ board + b1)
    hidden = np.tanh(w2 @ hidden + b2)
    return w3 @ hidden + b3


def choose_column(params: Params, board: np.ndarray) -> int:
    """The column YourNetwork.forward would pick: the highest-scoring one, full or not."""
    return int(np.argmax(column_scores(params, board)))


def network_move(params: Params, game: Game) -> int:
    """The network's move: its highest-scoring column that has room."""
    scores = column_scores(params, encode(game))
    for column in range(COLUMNS):
        if game.column_heights[column] == ROWS:
            scores[column] = -np.inf
    return int(np.argmax(scores))


def network_player(params: Params) -> Player:
    return lambda game: network_move(params, game)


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
    opponent = PLAYER2 if me == PLAYER1 else PLAYER1
    for player in (me, opponent):
        columns = game.winning_moves(player)
        if columns:
            return columns[0]
    return random.choice(game.valid_moves())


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
        return WIN_POINTS
    if winner == 0:
        return DRAW_POINTS
    return LOSS_SURVIVAL_POINTS * num_moves / (ROWS * COLUMNS)


def evaluate(network: Player, network_opponents: list[Player]) -> float:
    """Average points per game, playing each opponent once as each player.

    The fixed opponents are added to `network_opponents`, so fitness also rewards
    play that works against opponents who don't share the population's habits.
    """
    opponents = (
        network_opponents
        + [random_player] * RANDOM_OPPONENT_PAIRS
        + [blocking_player] * BLOCKER_OPPONENT_PAIRS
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
# the rows after it hold the champions, and the last row holds the network being
# benchmarked. With worker processes, the table is in shared memory, so each
# generation's genomes are written once and every worker reads them without a copy.
# Each worker takes the next unscored network from a shared counter until none are
# left, so faster cores simply score more of them. Workers build only the networks
# they play, and keep them until the next generation.

_CHAMPION_ROWS = POPULATION_SIZE  # first champion row
_BENCHMARK_ROW = POPULATION_SIZE + CHAMPIONS_KEPT
_TABLE_ROWS = _BENCHMARK_ROW + 1
_table: np.ndarray | None = None
_shared_memory: SharedMemory | None = None  # kept so the table's buffer stays open
_next_row: "Synchronized[int] | None" = None  # shared counter: the next row to score
_pool_size = 0
_generation_id = 0
_networks: dict[int, Player] = {}  # this process's built networks, by table row
_networks_generation = -1


def _table_shape() -> tuple[int, int]:
    return (_TABLE_ROWS, NUM_PARAMS)


def _attach_table(name: str, next_row: "Synchronized[int] | None" = None) -> None:
    """Worker start-up: open the shared genome table created by the main process."""
    global _shared_memory, _table, _next_row
    _next_row = next_row
    _shared_memory = SharedMemory(name=name, track=False)
    _table = np.ndarray(_table_shape(), dtype=np.float32, buffer=_shared_memory.buf)


def _network(row: int, generation_id: int) -> Player:
    global _networks_generation
    if generation_id != _networks_generation:
        _networks.clear()
        _networks_generation = generation_id
    if row not in _networks:
        assert _table is not None
        _networks[row] = network_player(decode(_table[row].copy()))
    return _networks[row]


def score_network(generation_id: int, champion_count: int, index: int) -> float:
    """Fitness of the network in table row `index`: against its own generation, past
    champions and the fixed opponents.
    """
    peers = random.sample([row for row in range(POPULATION_SIZE) if row != index], PEER_OPPONENTS)
    champion_rows = range(_CHAMPION_ROWS, _CHAMPION_ROWS + champion_count)
    past = random.sample(champion_rows, min(CHAMPION_OPPONENTS, champion_count))
    if COMPILED:
        return _evaluate_compiled(index, peers + past)
    opponents = [_network(row, generation_id) for row in peers + past]
    return evaluate(_network(index, generation_id), opponents)


def score_networks(generation_id: int, champion_count: int, count: int) -> list[tuple[int, float]]:
    """Worker task: score networks, taking the next row from the shared counter, until
    rows 0 to count - 1 are all taken. Returns (row, fitness) pairs.

    One of these runs on each worker per generation. Taking rows one at a time keeps
    every core busy until the end, with far less overhead than a pool task per network.
    """
    assert _next_row is not None
    scores = []
    lock = _next_row.get_lock()
    while True:
        with lock:
            row = _next_row.value
            _next_row.value = row + 1
        if row >= count:
            return scores
        scores.append((row, score_network(generation_id, champion_count, row)))


# fast_eval's inputs that don't change: the hidden layer sizes, and the fixed opponents.
_HIDDEN_SIZES = np.array([PARAM_SHAPES[0][0], PARAM_SHAPES[2][0]], dtype=np.int64)
_FIXED_OPPONENTS = [fast_eval.RANDOM_PLAYER] * RANDOM_OPPONENT_PAIRS + [
    fast_eval.BLOCKING_PLAYER
] * BLOCKER_OPPONENT_PAIRS


def _evaluate_compiled(index: int, opponent_rows: list[int]) -> float:
    """evaluate() for the network in table row `index` against the networks in
    `opponent_rows` (and the fixed opponents), computed by fast_eval.
    """
    assert _table is not None
    genomes = _table[[index] + opponent_rows]  # row 0 is the network being scored
    opponents = np.array(list(range(1, len(opponent_rows) + 1)) + _FIXED_OPPONENTS, dtype=np.int64)
    return fast_eval.evaluate_genome(
        genomes,
        _HIDDEN_SIZES,
        opponents,
        random.getrandbits(63),
        WIN_POINTS,
        DRAW_POINTS,
        LOSS_SURVIVAL_POINTS,
    )


@contextmanager
def worker_pool() -> Iterator[Pool | None]:
    """WORKERS processes for evaluate_population, sharing the genome table with this one.

    Yields None (score in this process) when WORKERS is 1.
    """
    global _table, _shared_memory, _next_row, _pool_size
    if WORKERS == 1:
        yield None
        return
    rows, genes = _table_shape()
    shared = SharedMemory(create=True, size=rows * genes * np.dtype(np.float32).itemsize)
    try:
        _shared_memory = shared
        _table = np.ndarray((rows, genes), dtype=np.float32, buffer=shared.buf)
        # "spawn" starts clean processes (forking a process that has loaded numpy's
        # libraries is unreliable on macOS). They're started once and reused every generation.
        context = multiprocessing.get_context("spawn")
        _next_row = context.Value("l", 0)
        _pool_size = WORKERS
        with context.Pool(WORKERS, initializer=_attach_table, initargs=(shared.name, _next_row)) as pool:
            yield pool
    finally:
        _table = None  # release the buffer before closing it
        _shared_memory = None
        _next_row = None
        shared.close()
        shared.unlink()


def _writable_table(pool: Pool | None) -> np.ndarray:
    """The genome table: shared with `pool`'s workers, or private when there are none."""
    global _table
    if pool is not None and _shared_memory is None:
        raise ValueError("a pool for scoring must come from worker_pool()")
    if _table is None:  # no shared table (no workers): use a private one
        _table = np.zeros(_table_shape(), dtype=np.float32)
    return _table


def score_genomes(genomes: np.ndarray, champions: list[np.ndarray], pool: Pool | None = None) -> np.ndarray:
    """The fitness of each row of `genomes` (one genome per row), splitting the work
    across `pool` if given.
    """
    global _generation_id
    table = _writable_table(pool)
    table[: len(genomes)] = genomes
    if champions:
        table[_CHAMPION_ROWS : _CHAMPION_ROWS + len(champions)] = champions
    _generation_id += 1
    if pool is None:
        return np.array([score_network(_generation_id, len(champions), row) for row in range(len(genomes))])
    assert _next_row is not None
    with _next_row.get_lock():
        _next_row.value = 0
    scores = np.empty(len(genomes))
    task = (_generation_id, len(champions), len(genomes))
    for part in pool.starmap(score_networks, [task] * _pool_size, chunksize=1):
        for row, score in part:
            scores[row] = score
    return scores


def evaluate_population(
    population: list[Individual], champions: list[np.ndarray], pool: Pool | None = None
) -> None:
    """Set every individual's fitness, splitting the work across `pool` if given.

    `pool` must come from worker_pool(), which shares the genome table with the workers.
    """
    scores = score_genomes(np.array(population, dtype=np.float64), champions, pool)
    for individual, score in zip(population, scores.tolist()):
        individual.fitness.values = (score,)


# ---- Benchmark: the best network against fixed opponents only ---------------------
# Fitness mixes in opponents from the population, which change every generation.
# These opponents never change, so the best network's win rate against them shows
# whether training is actually producing a better player.

BENCHMARK_OPPONENTS: dict[str, Player] = {"random": random_player, "blocker": blocking_player}
_BENCHMARK_TASKS_PER_MATCHUP = 8  # with workers, each opponent and side is split into this many tasks


def win_count(network: Player, opponent: Player, network_first: bool, games: int) -> int:
    wins = 0
    for _ in range(games):
        if network_first:
            wins += play_match(network, opponent)[0] == PLAYER1
        else:
            wins += play_match(opponent, network)[0] == PLAYER2
    return wins


def win_rate(network: Player, opponent: Player, network_first: bool) -> float:
    return win_count(network, opponent, network_first, BENCHMARK_GAMES) / BENCHMARK_GAMES


def benchmark_wins(opponent: str, network_first: bool, games: int) -> int:
    """Worker task: wins of the network in the table's benchmark row in `games` games."""
    assert _table is not None
    network = network_player(decode(_table[_BENCHMARK_ROW].copy()))
    return win_count(network, BENCHMARK_OPPONENTS[opponent], network_first, games)


def benchmark(genome: list[float] | np.ndarray, pool: Pool | None = None) -> str:
    """The benchmark line for one network, playing the games across `pool` if given."""
    matchups = [(name, first) for name in BENCHMARK_OPPONENTS for first in (True, False)]
    if pool is None:
        network = network_player(decode(genome))
        wins = [win_count(network, BENCHMARK_OPPONENTS[name], first, BENCHMARK_GAMES) for name, first in matchups]
    else:
        _writable_table(pool)[_BENCHMARK_ROW] = genome
        split = _BENCHMARK_TASKS_PER_MATCHUP
        sizes = [BENCHMARK_GAMES // split + (part < BENCHMARK_GAMES % split) for part in range(split)]
        tasks = [(name, first, size) for name, first in matchups for size in sizes if size]
        counts = pool.starmap(benchmark_wins, tasks, chunksize=1)
        per_matchup = len(counts) // len(matchups)
        wins = [sum(counts[i : i + per_matchup]) for i in range(0, len(counts), per_matchup)]
    rates = iter(count / BENCHMARK_GAMES for count in wins)
    results = [f"vs {name}: {next(rates):4.0%} first, {next(rates):4.0%} second" for name in BENCHMARK_OPPONENTS]
    return "  Best network wins  " + "  |  ".join(results)


def print_benchmark(population: list[Individual], pool: Pool | None = None) -> None:
    print(benchmark(best_of(population), pool))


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


def select_tournament(fitness: np.ndarray, count: int, size: int) -> np.ndarray:
    """Rows of `count` tournament winners, like tools.selTournament: each tournament
    draws `size` genomes with replacement and picks the fittest (ties: first drawn).
    """
    aspirants = _rng.integers(0, len(fitness), (count, size))
    return aspirants[np.arange(count), np.argmax(fitness[aspirants], axis=1)]


def crossover_two_point(genomes: np.ndarray, probability: float) -> None:
    """Pair rows 0-1, 2-3, ... and with `probability` swap a segment between the two,
    in place, like tools.cxTwoPoint.
    """
    pairs = np.flatnonzero(_rng.random(len(genomes) // 2) < probability)
    size = genomes.shape[1]
    point1 = _rng.integers(1, size + 1, len(pairs))  # random.randint(1, size)
    point2 = _rng.integers(1, size, len(pairs))  # random.randint(1, size - 1)
    point2 += point2 >= point1  # so the points differ
    start, stop = np.minimum(point1, point2), np.maximum(point1, point2)
    columns = np.arange(size)
    swap = (columns >= start[:, None]) & (columns < stop[:, None])
    first, second = genomes[2 * pairs], genomes[2 * pairs + 1]
    genomes[2 * pairs] = np.where(swap, second, first)
    genomes[2 * pairs + 1] = np.where(swap, first, second)


def mutate(genomes: np.ndarray, probability: float) -> None:
    """With `probability`, mutate each row in place: add Gaussian noise
    (MUTATION_SIGMA) to each gene with probability MUTATION_GENE_PROBABILITY, like tools.mutGaussian.
    """
    mutants = np.flatnonzero(_rng.random(len(genomes)) < probability)
    rows = genomes[mutants]
    changed = _rng.random(rows.shape) < MUTATION_GENE_PROBABILITY
    rows[changed] += _rng.normal(0.0, MUTATION_SIGMA, int(changed.sum()))
    genomes[mutants] = rows


def next_generation(genomes: np.ndarray, fitness: np.ndarray) -> np.ndarray:
    """The elites unchanged, then tournament winners with crossover and mutation applied."""
    elites = genomes[select_best(fitness, ELITE_COUNT)]
    offspring = genomes[select_tournament(fitness, POPULATION_SIZE - ELITE_COUNT, TOURNAMENT_SIZE)]
    crossover_two_point(offspring, CROSSOVER_PROBABILITY)
    mutate(offspring, MUTATION_PROBABILITY)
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
    with worker_pool() as pool:
        evolve(pool)


def evolve(pool: Pool | None) -> None:
    genomes = random_genomes(POPULATION_SIZE)
    champions: list[np.ndarray] = []  # each generation's best genome, most recent last
    fitness = score_genomes(genomes, champions, pool)
    print("Generation 0 (random networks)")
    print(benchmark(genomes[np.argmax(fitness)], pool))

    for generation in range(1, GENERATIONS + 1):
        champions.append(genomes[np.argmax(fitness)].astype(np.float32))
        del champions[:-CHAMPIONS_KEPT]

        # Opponents change every generation, so everyone (elites included) is re-scored.
        genomes = next_generation(genomes, fitness)
        fitness = score_genomes(genomes, champions, pool)

        print(f"Generation {generation}/{GENERATIONS}  best {fitness.max():.3f}  mean {fitness.mean():.3f}")
        if generation % BENCHMARK_EVERY == 0:
            print(benchmark(genomes[np.argmax(fitness)], pool))

    with open("population.pkl", "wb") as f:
        pickle.dump(to_population(genomes, fitness), f)
    print("Saved the final population to population.pkl")


if __name__ == "__main__":
    main()
