"""
voiceguard/evo.py
=================
IS-2 Unit 3 - Evolutionary intelligence.

Contents
--------
    GeneticAlgorithm   binary GA - used in train.py to choose which feature
                       blocks to use and how many Gaussians the GMMs get
    ParticleSwarm      PSO - used in train.py to tune the fuzzy breakpoints
                       and the decision threshold
"""
import numpy as np


# =============================================================================
# Genetic algorithm
# =============================================================================
class GeneticAlgorithm:
    """Binary genetic algorithm that MAXIMISES `fitness_fn(chromosome)`.

    How train.py uses it
    --------------------
    Chromosome (9 genes, binary encoding)
        genes 0-6 : use feature block?  MFCC, dMFCC, LFCC, dLFCC, ddLFCC, SPEC, PHASE
        genes 7-8 : number of Gaussians, 2-bit code -> 8, 16, 32 or 64
    Fitness       : 1 - average error - 0.01 x (number of blocks)   (smaller = better)

    GA ingredients
    --------------
    Constraint  : at least one of the first 6 genes must be 1 (repair operator)
    Selection   : tournament of 3
    Crossover   : single point, probability pc
    Mutation    : flip each bit with probability pm (default 1 / number of genes)
    Elitism     : the best `elite` chromosomes survive unchanged
    Stopping    : `gens` generations, or `patience` generations without improvement
    """

    def __init__(self, fitness_fn, n_genes=8, pop=12, gens=12, pc=0.8, pm=None,
                 elite=2, patience=4, seed=0):
        self.f = fitness_fn          # fitness function (higher = better)
        self.L = n_genes             # chromosome length
        self.P = pop                 # population size
        self.G = gens                # maximum number of generations
        self.pc = pc                 # crossover probability
        self.pm = pm or 1.0 / n_genes   # mutation probability per gene
        self.elite = elite
        self.patience = patience
        self.rng = np.random.default_rng(seed)
        self.cache = {}              # chromosome -> fitness (never evaluate twice)
        self.log = []                # best / mean fitness of every generation

    # ------------------------------------------------------------ operators
    def repair(self, c):
        """Constraint handling: switch one block on if none of genes 0-5 is on."""
        if c[:6].sum() == 0:
            c[self.rng.integers(6)] = 1
        return c

    def fitness(self, c):
        """Fitness with caching (training GMMs is slow)."""
        key = tuple(c)
        if key not in self.cache:
            self.cache[key] = self.f(c)
        return self.cache[key]

    def select(self, pop, fit):
        """Tournament selection: the fittest of 3 random chromosomes."""
        idx = self.rng.choice(len(pop), 3, replace=False)
        return pop[idx[np.argmax(fit[idx])]].copy()

    # ------------------------------------------------------------ main loop
    def run(self):
        """Evolve the population. Returns (best chromosome, its fitness)."""
        pop = np.array([self.repair(self.rng.integers(0, 2, self.L)) for _ in range(self.P)])
        best, best_f, stall = None, -np.inf, 0

        for g in range(self.G):
            # ---- evaluate and record
            fit = np.array([self.fitness(c) for c in pop])
            order = np.argsort(-fit)
            self.log.append(dict(gen=g, best=float(fit[order[0]]), mean=float(fit.mean()),
                                 chromosome="".join(map(str, pop[order[0]]))))

            # ---- stopping condition
            if fit[order[0]] > best_f + 1e-9:
                best, best_f, stall = pop[order[0]].copy(), fit[order[0]], 0
            else:
                stall += 1
            if stall >= self.patience:
                break

            # ---- next generation: elites first, then children
            new = [pop[i].copy() for i in order[: self.elite]]
            while len(new) < self.P:
                p1, p2 = self.select(pop, fit), self.select(pop, fit)

                # crossover
                if self.rng.random() < self.pc:
                    cut = self.rng.integers(1, self.L)
                    p1, p2 = np.r_[p1[:cut], p2[cut:]], np.r_[p2[:cut], p1[cut:]]

                # mutation + repair
                for child in (p1, p2):
                    flip = self.rng.random(self.L) < self.pm
                    child[flip] = 1 - child[flip]
                    new.append(self.repair(child))

            pop = np.array(new[: self.P])

        return best, best_f


# =============================================================================
# Particle swarm optimisation
# =============================================================================
class ParticleSwarm:
    """Particle swarm that MINIMISES `cost_fn(x)` inside the box [lower, upper].

    Every particle i has a position x_i and a velocity v_i. Each iteration:

        v_i <- w v_i + c1 r1 (pbest_i - x_i) + c2 r2 (gbest - x_i)
        x_i <- clip(x_i + v_i, lower, upper)

        w      inertia (keep moving the same way)
        c1     pull towards the particle's own best position (pbest)
        c2     pull towards the best position of the whole swarm (gbest)
        r1, r2 random numbers between 0 and 1
    """

    def __init__(self, cost_fn, lower, upper, n=20, iters=30, w=0.72, c1=1.49, c2=1.49, seed=0):
        self.f = cost_fn
        self.lo = np.asarray(lower, float)
        self.hi = np.asarray(upper, float)
        self.n = n                  # number of particles
        self.iters = iters          # number of iterations
        self.w, self.c1, self.c2 = w, c1, c2
        self.rng = np.random.default_rng(seed)
        self.log = []               # global best and swarm mean per iteration

    def run(self, x0=None):
        """Returns (best position, its cost). x0 = optional starting guess."""
        d = len(self.lo)

        # ---- start: random positions and small random velocities
        X = self.rng.uniform(self.lo, self.hi, (self.n, d))
        if x0 is not None:
            X[0] = x0                               # one particle starts at the intuition values
        V = self.rng.uniform(-1, 1, (self.n, d)) * (self.hi - self.lo) * 0.1

        pbest, pbest_cost = X.copy(), np.array([self.f(x) for x in X])
        gbest = pbest[np.argmin(pbest_cost)].copy()
        gbest_cost = pbest_cost.min()

        # ---- fly
        for it in range(self.iters):
            r1, r2 = self.rng.random((self.n, d)), self.rng.random((self.n, d))
            V = self.w * V + self.c1 * r1 * (pbest - X) + self.c2 * r2 * (gbest - X)
            X = np.clip(X + V, self.lo, self.hi)

            cost = np.array([self.f(x) for x in X])
            improved = cost < pbest_cost
            pbest[improved], pbest_cost[improved] = X[improved], cost[improved]
            if pbest_cost.min() < gbest_cost:
                gbest = pbest[np.argmin(pbest_cost)].copy()
                gbest_cost = pbest_cost.min()

            self.log.append(dict(iter=it, gbest=float(gbest_cost), mean=float(cost.mean())))

        return gbest, gbest_cost
