import os
import random
import numpy as np
import matplotlib.pyplot as plt

from typing import List, Tuple
import genetic_algorithm as ga

from desdeo_tools.scalarization import SimpleASF
from desdeo_problem import Variable, ScalarObjective, MOProblem, ScalarConstraint

########################################
#            CONTAINER CLASS           #
########################################
class Container():
    '''
    Defines a container, with the weight attached to it
    '''
    def __init__(self, name, weight, harbor):
        self.n = name
        self.w = weight
        self.h = harbor

########################################
#          OBJECTIVE FUNCTIONS         #
########################################
def longitudinal_objective(plan):
    total = 0
    weighted = 0
    plan = np.reshape(plan, (bays, tiers, rows))
    for bay in range(plan.shape[0]):
        for tier in range(plan.shape[1]):
            for row in range(plan.shape[2]):
                total += plan[bay, tier, row].w
                weighted += plan[bay, tier, row].w * (bay+1)
    return abs(weighted/total-4.5)

def latitudinal_objective(plan):
    total = 0
    weighted = 0
    plan = np.reshape(plan, (bays, tiers, rows))
    for bay in range(plan.shape[0]):
        for tier in range(plan.shape[1]):
            for row in range(plan.shape[2]):
                total += plan[bay, tier, row].w
                weighted += plan[bay, tier, row].w * (row+1)
    return abs(weighted/total-2.5)

########################################
#         CONSTRAINT FUNCTIONS         #
########################################
def unloading_constraint(plan, obj):
    violations = 0
    plan = np.reshape(plan, (bays, tiers, rows))
    for bay in range(plan.shape[0]):
        for tier in range(plan.shape[1] - 1):
            for row in range(plan.shape[2]):
                if plan[bay, tier, row].h < plan[bay, tier+1, row].h:
                    violations += 1
    return violations

def loading_constraint(plan, obj):
    violations = 0
    plan = np.reshape(plan, (bays, tiers, rows))
    for bay in range(plan.shape[0]):
        for tier in range(plan.shape[1]):
            for row in range(plan.shape[2]-1):
                if (plan[bay][tier][row].w - plan[bay, tier, row+1].w > delta_w) or \
                   (plan[bay][tier][row].w == 0 and plan[bay, tier, row+1].w > 0):
                    violations += 1
    return violations

########################################
#         CARGO SHIP MOPROBLEM         #
########################################
def initialise_cargo_ship_problem(num_containers):
    csObjectives = [
        ScalarObjective(name="Longitudinal center of gravity", evaluator=longitudinal_objective, maximize=False),
        ScalarObjective(name="Latitudinal center of gravity", evaluator=latitudinal_objective, maximize=False)
    ]
    csVariables = np.ndarray(num_containers, dtype=Variable)
    for i in range(num_containers):
        csVariables[i] = Variable(name=f"Container {i+1}", initial_value=0)
    csConstraints = [
        ScalarConstraint(name="Unloading constraint", n_decision_vars=num_containers, n_objective_funs=2, evaluator=unloading_constraint),
        ScalarConstraint(name="Loading constraint", n_decision_vars=num_containers, n_objective_funs=2, evaluator=loading_constraint)
    ]
    return MOProblem(csObjectives, csVariables, csConstraints)

########################################
#          SOLVING THE PROBLEM         #
########################################
bays = 8
tiers = 3
rows = 4
num_containers = bays * tiers * rows
harbors = ["Hamburg", "Aarhus", "Copenhagen"]

# Ensure folders exist
dest_folder = os.path.join("data", "destinations")
weights_folder = os.path.join("data", "weights")
os.makedirs(dest_folder, exist_ok=True)
os.makedirs(weights_folder, exist_ok=True)

# File paths
dest_file = os.path.join(dest_folder, "destinations10.npy")
weights_file = os.path.join(weights_folder, "weights10.npy")

# Initialise container harbors
if not os.path.exists(dest_file):
    destinations = np.random.randint(0, len(harbors), size=(bays, tiers, rows))
    np.save(dest_file, destinations)
else:
    destinations = np.load(dest_file)

# Initialise container weights
empty = 1
delta_w = 20
if not os.path.exists(weights_file):
    weights = np.random.lognormal(2.5, 0.5, size=(bays, tiers, rows))
    for _ in range(empty):
        weights[random.randint(0, bays-1), random.randint(0, tiers-1), random.randint(0, rows-1)] = 0
    np.save(weights_file, weights)
else:
    weights = np.load(weights_file)

print('Weights(tn): ' + str(weights))

# Initialise Containers
i = 0
cargo_ship = np.ndarray((bays, tiers, rows), dtype=Container)
for bay in range(bays):
    for tier in range(tiers):
        for row in range(rows):
            i += 1
            cargo_ship[bay, tier, row] = Container(name=f'Container {i}',
                                                   weight=weights[bay, tier, row],
                                                   harbor=destinations[bay, tier, row])

# Initialise Genetic Algorithm
mu_ = 20
lambda_ = 40
budget = 5000
recomb_type = 3
evolAlgo = ga.GeneticAlgorithm(mu_, lambda_, budget, recomb_type)

# Set Cargo Ship problem as MOProblem
cargoShipMO = initialise_cargo_ship_problem(num_containers)

# Genetic Algorithm
optPlans, optPlans_gravF, optPlans_unloadF = evolAlgo.geneticAlgorithm(cargo_ship, cargoShipMO, num_containers)
print(f'Gravitational Fitness of Optimal Population: {optPlans_gravF}')
print(f'Unloading Fitness of Optimal Population: {optPlans_unloadF}')
print(f'Final Solution: {optPlans.shape}')

# Plot Pareto Region Comparison with Random Population
rndPlans = evolAlgo.initialize_population(cargo_ship, num_containers)
rndPlans_gravF, rndPlans_unloadF = evolAlgo.evaluate_population(cargoShipMO, rndPlans)

plt.figure()
plt.scatter(optPlans_gravF, optPlans_unloadF, c='red')
plt.scatter(rndPlans_gravF, rndPlans_unloadF, c='blue')
plt.title('Cargo Ship Problem - Pareto Region (red) and Random Region (blue)')
plt.xlabel('Gravitational center optimization')
plt.ylabel('Unloading plan Optimization')
plt.show()
