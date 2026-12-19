"""Evolve neural networks that play Connect 4, using a genetic algorithm (DEAP)."""

import copy
import pickle
import random

import numpy as np
from deap import base, creator, tools
from torch import from_numpy
from torch.nn import Module

from game import Game, MoveResult
from neural_net import YourNetwork

POPULATION_SIZE = 100
GENERATIONS = 1000
GAMES_PER_EVALUATION = 50
CROSSOVER_PROBABILITY = 0.5
MUTATION_PROBABILITY = 0.2

GAME_OVER = {
    MoveResult.PLAYER1_WON,
    MoveResult.PLAYER2_WON,
    MoveResult.DRAW,
    MoveResult.INVALID_MOVE,
}

net_sample: Module = YourNetwork().float()

# Shapes of the network's weights and biases, in the order a genome stores them.
PARAM_SHAPES = [tuple(p.shape) for p in net_sample.parameters()]

Params = list[np.ndarray]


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


def choose_column(params: Params, board: np.ndarray) -> int:
    """The move YourNetwork.forward would pick, computed in numpy.

    For a network this small, numpy is many times faster than PyTorch.
    """
    w1, b1, w2, b2, w3, b3 = params
    hidden = np.tanh(w1 @ board + b1)
    hidden = np.tanh(w2 @ hidden + b2)
    return int(np.argmax(w3 @ hidden + b3))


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


def evaluate_population(population: list) -> None:
    """Score every individual against opponents drawn from this same population."""
    decoded = [decode(individual) for individual in population]
    for individual, params in zip(population, decoded):
        individual.fitness.values = evaluate(params, decoded)


creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", list, fitness=creator.FitnessMax)

toolbox = base.Toolbox()
toolbox.register("attr_float", lambda: np.float32(random.uniform(-1, 1)))
toolbox.register(
    "individual",
    tools.initRepeat,
    creator.Individual,
    toolbox.attr_float,
    n=net_sample.num_params(),
)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)
toolbox.register("mate", tools.cxTwoPoint)
toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=0.2, indpb=0.1)
toolbox.register("select", tools.selTournament, tournsize=3)


def main() -> None:
    population = toolbox.population(n=POPULATION_SIZE)
    evaluate_population(population)

    for generation in range(1, GENERATIONS + 1):
        offspring = [toolbox.clone(ind) for ind in toolbox.select(population, len(population))]

        for child1, child2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < CROSSOVER_PROBABILITY:
                toolbox.mate(child1, child2)

        for mutant in offspring:
            if random.random() < MUTATION_PROBABILITY:
                toolbox.mutate(mutant)

        # Fitness depends on who you play, so everyone is re-scored against the new generation.
        evaluate_population(offspring)
        population[:] = offspring

        scores = [ind.fitness.values[0] for ind in population]
        print(f"Generation {generation}/{GENERATIONS}  best {max(scores):.0f}  mean {np.mean(scores):.0f}")

    with open("population.pkl", "wb") as f:
        pickle.dump(population, f)
    print("Saved the final population to population.pkl")


if __name__ == "__main__":
    main()
