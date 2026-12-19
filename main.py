"""Evolve neural networks that play Connect 4, using a genetic algorithm (DEAP)."""

import copy
import multiprocessing
import os
import pickle
import random
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from multiprocessing.pool import Pool
from multiprocessing.shared_memory import SharedMemory
from typing import TYPE_CHECKING

import numpy as np
from deap import base, creator, tools
from torch import from_numpy
from torch.nn import Module

import fast_eval
from game import COLUMNS, PLAYER1, PLAYER2, ROWS, Game, MoveResult
from neural_net import YourNetwork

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

net_sample = YourNetwork()

# Shapes of the network's weights and biases, in the order a genome stores them.
PARAM_SHAPES = [tuple(p.shape) for p in net_sample.parameters()]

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


def random_individual() -> Individual:
    return Individual(random.uniform(-1, 1) for _ in range(net_sample.num_params()))


def fitness_of(individual: Individual) -> float:
    return individual.fitness.values[0]


def best_of(population: list[Individual]) -> Individual:
    return max(population, key=fitness_of)


def clone(individual: Individual) -> Individual:
    """A copy of an individual (much faster than copy.deepcopy for a list of floats)."""
    child = Individual(individual)
    if individual.fitness.valid:
        child.fitness.values = individual.fitness.values
    return child


_mutation_rng = np.random.default_rng()


def mutate(individual: Individual) -> None:
    """Add Gaussian noise to each gene with probability MUTATION_GENE_PROBABILITY.

    Same as DEAP's mutGaussian, but done with numpy instead of a Python loop over every gene.
    """
    genes = np.asarray(individual, dtype=np.float64)
    changed = _mutation_rng.random(genes.size) < MUTATION_GENE_PROBABILITY
    genes[changed] += _mutation_rng.normal(0.0, MUTATION_SIGMA, int(changed.sum()))
    individual[:] = genes.tolist()


# ---- The network -------------------------------------------------------------


def decode(vector: list[float] | np.ndarray) -> Params:
    """Split a genome into the network's weight matrices and bias vectors."""
    flat = np.asarray(vector, dtype=np.float32)
    params, start = [], 0
    for shape in PARAM_SHAPES:
        size = int(np.prod(shape))
        params.append(flat[start : start + size].reshape(shape))
        start += size
    return params


def genotype_to_phenotype(vector: list[float]) -> Module:
    """Build a PyTorch network from a genome, e.g. to use a trained individual elsewhere.

    Feed it encode(game). It picks the top column even if that column is full.
    """
    net = copy.deepcopy(net_sample)
    for param, values in zip(net.parameters(), decode(vector)):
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
# the rows after it hold the champions. With worker processes, the table is in shared
# memory, so each generation's genomes are written once and every worker reads them
# without a copy. Each task scores one network; workers build only the networks they
# play, and keep them until the next generation.

_TABLE_ROWS = POPULATION_SIZE + CHAMPIONS_KEPT
_table: np.ndarray | None = None
_shared_memory: SharedMemory | None = None  # kept so the table's buffer stays open
_generation_id = 0
_networks: dict[int, Player] = {}  # this process's built networks, by table row
_networks_generation = -1


def _table_shape() -> tuple[int, int]:
    return (_TABLE_ROWS, net_sample.num_params())


def _attach_table(name: str) -> None:
    """Worker start-up: open the shared genome table created by the main process."""
    global _shared_memory, _table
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
    champion_rows = range(POPULATION_SIZE, POPULATION_SIZE + champion_count)
    past = random.sample(champion_rows, min(CHAMPION_OPPONENTS, champion_count))
    if COMPILED:
        return _evaluate_compiled(index, peers + past)
    opponents = [_network(row, generation_id) for row in peers + past]
    return evaluate(_network(index, generation_id), opponents)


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
    global _table, _shared_memory
    if WORKERS == 1:
        yield None
        return
    rows, genes = _table_shape()
    shared = SharedMemory(create=True, size=rows * genes * np.dtype(np.float32).itemsize)
    try:
        _shared_memory = shared
        _table = np.ndarray((rows, genes), dtype=np.float32, buffer=shared.buf)
        # "spawn" starts clean processes (forking a process that has loaded PyTorch is
        # unreliable on macOS). They're started once and reused every generation.
        context = multiprocessing.get_context("spawn")
        with context.Pool(WORKERS, initializer=_attach_table, initargs=(shared.name,)) as pool:
            yield pool
    finally:
        _table = None  # release the buffer before closing it
        _shared_memory = None
        shared.close()
        shared.unlink()


def evaluate_population(
    population: list[Individual], champions: list[np.ndarray], pool: Pool | None = None
) -> None:
    """Set every individual's fitness, splitting the work across `pool` if given.

    `pool` must come from worker_pool(), which shares the genome table with the workers.
    """
    global _table, _generation_id
    if pool is not None and _shared_memory is None:
        raise ValueError("evaluate_population needs a pool from worker_pool()")
    if _table is None:  # no shared table (no workers): use a private one
        _table = np.zeros(_table_shape(), dtype=np.float32)
    _table[: len(population)] = population
    if champions:
        _table[POPULATION_SIZE : POPULATION_SIZE + len(champions)] = champions
    _generation_id += 1
    tasks = [(_generation_id, len(champions), index) for index in range(len(population))]
    if pool is None:
        scores = [score_network(*task) for task in tasks]
    else:
        # One network per task, so faster cores simply take more of them.
        scores = pool.starmap(score_network, tasks, chunksize=1)
    for individual, score in zip(population, scores):
        individual.fitness.values = (score,)


# ---- Benchmark: the best network against fixed opponents only ---------------------
# Fitness mixes in opponents from the population, which change every generation.
# These opponents never change, so the best network's win rate against them shows
# whether training is actually producing a better player.


def win_rate(network: Player, opponent: Player, network_first: bool) -> float:
    wins = 0
    for _ in range(BENCHMARK_GAMES):
        if network_first:
            wins += play_match(network, opponent)[0] == PLAYER1
        else:
            wins += play_match(opponent, network)[0] == PLAYER2
    return wins / BENCHMARK_GAMES


def print_benchmark(population: list[Individual]) -> None:
    network = network_player(decode(best_of(population)))
    results = []
    for name, opponent in (("random", random_player), ("blocker", blocking_player)):
        first = win_rate(network, opponent, network_first=True)
        second = win_rate(network, opponent, network_first=False)
        results.append(f"vs {name}: {first:4.0%} first, {second:4.0%} second")
    print("  Best network wins  " + "  |  ".join(results))


# ---- Evolution -------------------------------------------------------------------


def main() -> None:
    with worker_pool() as pool:
        evolve(pool)


def evolve(pool: Pool | None) -> None:
    population = [random_individual() for _ in range(POPULATION_SIZE)]
    champions: list[np.ndarray] = []  # each generation's best genome, most recent last
    evaluate_population(population, champions, pool)
    print("Generation 0 (random networks)")
    print_benchmark(population)

    for generation in range(1, GENERATIONS + 1):
        champions.append(np.array(best_of(population), dtype=np.float32))
        del champions[:-CHAMPIONS_KEPT]

        elites = [clone(ind) for ind in tools.selBest(population, ELITE_COUNT)]
        winners = tools.selTournament(population, POPULATION_SIZE - ELITE_COUNT, tournsize=TOURNAMENT_SIZE)
        offspring = [clone(ind) for ind in winners]

        for child1, child2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < CROSSOVER_PROBABILITY:
                tools.cxTwoPoint(child1, child2)

        for mutant in offspring:
            if random.random() < MUTATION_PROBABILITY:
                mutate(mutant)

        # Opponents change every generation, so everyone (elites included) is re-scored.
        population = elites + offspring
        evaluate_population(population, champions, pool)

        scores = [fitness_of(ind) for ind in population]
        print(f"Generation {generation}/{GENERATIONS}  best {max(scores):.3f}  mean {np.mean(scores):.3f}")
        if generation % BENCHMARK_EVERY == 0:
            print_benchmark(population)

    with open("population.pkl", "wb") as f:
        pickle.dump(population, f)
    print("Saved the final population to population.pkl")


if __name__ == "__main__":
    main()
