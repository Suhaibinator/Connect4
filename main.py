"""Evolve neural networks that play Connect 4, using a genetic algorithm (DEAP)."""

import copy
import pickle
import random
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING

import numpy as np
from deap import base, creator, tools
from torch import from_numpy
from torch.nn import Module

from game import PLAYER1, PLAYER2, Game, MoveResult
from neural_net import YourNetwork

POPULATION_SIZE = 100
GENERATIONS = 1000
GAMES_PER_EVALUATION = 50
CROSSOVER_PROBABILITY = 0.5
MUTATION_PROBABILITY = 0.2
MUTATION_SIGMA = 0.2  # standard deviation of the Gaussian noise added to a gene
MUTATION_GENE_PROBABILITY = 0.1  # chance each gene of a mutant is changed
TOURNAMENT_SIZE = 3
BENCHMARK_EVERY = 25  # generations
BENCHMARK_GAMES = 200  # per opponent, per side

GAME_OVER = {
    MoveResult.PLAYER1_WON,
    MoveResult.PLAYER2_WON,
    MoveResult.DRAW,
    MoveResult.INVALID_MOVE,
}

net_sample = YourNetwork()

# Shapes of the network's weights and biases, in the order a genome stores them.
PARAM_SHAPES = [tuple(p.shape) for p in net_sample.parameters()]

Params = list[np.ndarray]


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


def decode(vector: list[float]) -> Params:
    """Split a genome into the network's weight matrices and bias vectors."""
    flat = np.asarray(vector, dtype=np.float32)
    params, start = [], 0
    for shape in PARAM_SHAPES:
        size = int(np.prod(shape))
        params.append(flat[start : start + size].reshape(shape))
        start += size
    return params


def genotype_to_phenotype(vector: list[float]) -> Module:
    """Build a PyTorch network from a genome, e.g. to use a trained individual elsewhere."""
    net = copy.deepcopy(net_sample)
    for param, values in zip(net.parameters(), decode(vector)):
        param.data = from_numpy(values.copy())
    return net


def column_scores(params: Params, board: np.ndarray) -> np.ndarray:
    """The network's score for each column, computed in numpy.

    For a network this small, numpy is many times faster than PyTorch.
    """
    w1, b1, w2, b2, w3, b3 = params
    hidden = np.tanh(w1 @ board + b1)
    hidden = np.tanh(w2 @ hidden + b2)
    return w3 @ hidden + b3


def choose_column(params: Params, board: np.ndarray) -> int:
    """The move YourNetwork.forward would pick: the highest-scoring column."""
    return int(np.argmax(column_scores(params, board)))


def load_best(path: str = "population.pkl") -> Params:
    """The highest-fitness network from a population saved by a training run."""
    with open(path, "rb") as f:
        population: list[Individual] = pickle.load(f)
    return decode(max(population, key=lambda individual: individual.fitness.values[0]))


def play_game(player1: Params, player2: Params) -> tuple[MoveResult, int]:
    """Play one game; a move into a full column ends it. Returns the result and moves played."""
    game = Game()
    players = {1: player1, 2: player2}
    result = MoveResult.MOVE_MADE
    while result not in GAME_OVER:
        params = players[game.current_player]
        result = game.play(choose_column(params, game.vectorize_board()))
    return result, game.num_moves


def evaluate(individual: Params, opponents: list[Params]) -> tuple[int]:
    """Fitness: play GAMES_PER_EVALUATION games as player 1 against random opponents."""
    score = 0
    for _ in range(GAMES_PER_EVALUATION):
        result, num_moves = play_game(individual, random.choice(opponents))
        score += num_moves * 2
        if result == MoveResult.PLAYER1_WON:
            score += 100
        elif result == MoveResult.PLAYER2_WON:
            score -= 10
        elif result == MoveResult.INVALID_MOVE:
            score -= 70
    return (score,)


def evaluate_population(population: list[Individual]) -> None:
    """Score every individual against opponents drawn from this same population."""
    decoded = [decode(individual) for individual in population]
    for individual, params in zip(population, decoded):
        individual.fitness.values = evaluate(params, decoded)


# ---- Benchmark: the best network against fixed opponents ---------------------
# Fitness only compares networks with their own generation, so it can't show
# whether the population as a whole is getting better. These opponents never
# change, so the best network's win rate against them can.

Player = Callable[[Game], int]  # picks a column for the player to move


def network_player(params: Params) -> Player:
    return lambda game: choose_column(params, game.vectorize_board())


def random_player(game: Game) -> int:
    return random.choice(game.valid_moves())


def blocking_player(game: Game) -> int:
    """Win if possible, otherwise block the opponent's winning move, otherwise play randomly."""
    me = game.current_player
    opponent = PLAYER2 if me == PLAYER1 else PLAYER1
    moves = game.valid_moves()
    for player in (me, opponent):
        for column in moves:
            if game.would_win(column, player):
                return column
    return random.choice(moves)


def play_match(first: Player, second: Player) -> int:
    """Play one game and return the winner (PLAYER1 or PLAYER2), or 0 for a draw.

    A move into a full column loses the game.
    """
    game = Game()
    players = {PLAYER1: first, PLAYER2: second}
    while True:
        mover = game.current_player
        result = game.play(players[mover](game))
        if result == MoveResult.INVALID_MOVE:
            return PLAYER2 if mover == PLAYER1 else PLAYER1
        if result == MoveResult.PLAYER1_WON:
            return PLAYER1
        if result == MoveResult.PLAYER2_WON:
            return PLAYER2
        if result == MoveResult.DRAW:
            return 0


def win_rate(network: Player, opponent: Player, network_first: bool) -> float:
    wins = 0
    for _ in range(BENCHMARK_GAMES):
        if network_first:
            wins += play_match(network, opponent) == PLAYER1
        else:
            wins += play_match(opponent, network) == PLAYER2
    return wins / BENCHMARK_GAMES


def print_benchmark(population: list[Individual]) -> None:
    best = max(population, key=lambda individual: individual.fitness.values[0])
    network = network_player(decode(best))
    results = []
    for name, opponent in (("random", random_player), ("blocker", blocking_player)):
        first = win_rate(network, opponent, network_first=True)
        second = win_rate(network, opponent, network_first=False)
        results.append(f"vs {name}: {first:4.0%} first, {second:4.0%} second")
    print("  Best network wins  " + "  |  ".join(results))


def main() -> None:
    population = [random_individual() for _ in range(POPULATION_SIZE)]
    evaluate_population(population)
    print("Generation 0 (random networks)")
    print_benchmark(population)

    for generation in range(1, GENERATIONS + 1):
        winners = tools.selTournament(population, len(population), tournsize=TOURNAMENT_SIZE)
        offspring: list[Individual] = [copy.deepcopy(ind) for ind in winners]

        for child1, child2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < CROSSOVER_PROBABILITY:
                tools.cxTwoPoint(child1, child2)

        for mutant in offspring:
            if random.random() < MUTATION_PROBABILITY:
                tools.mutGaussian(mutant, mu=0, sigma=MUTATION_SIGMA, indpb=MUTATION_GENE_PROBABILITY)

        # Fitness depends on who you play, so everyone is re-scored against the new generation.
        evaluate_population(offspring)
        population[:] = offspring

        scores = [ind.fitness.values[0] for ind in population]
        print(f"Generation {generation}/{GENERATIONS}  best {max(scores):.0f}  mean {np.mean(scores):.0f}")
        if generation % BENCHMARK_EVERY == 0:
            print_benchmark(population)

    with open("population.pkl", "wb") as f:
        pickle.dump(population, f)
    print("Saved the final population to population.pkl")


if __name__ == "__main__":
    main()
