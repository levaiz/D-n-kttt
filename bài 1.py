import numpy as np
import matplotlib.pyplot as plt
from typing import Callable, Tuple

class Particle:
    def __init__(self, dim: int, bounds: np.ndarray, rng: np.random.Generator):
        self.dim = dim
        self.position = rng.uniform(bounds[:,0], bounds[:,1])
        self.velocity = rng.uniform(-(bounds[:,1]-bounds[:,0]), (bounds[:,1]-bounds[:,0])) * 0.1
        self.best_position = self.position.copy()
        self.best_score = np.inf

def pso(objective: Callable[[np.ndarray], float],
        dim: int,
        bounds: np.ndarray,
        num_particles: int = 30,
        max_iter: int = 200,
        w: float = 0.729,        # inertia weight (Common default)
        c1: float = 1.49445,     # cognitive coefficient
        c2: float = 1.49445,     # social coefficient
        seed: int = None) -> Tuple[np.ndarray, float, list]:

    rng = np.random.default_rng(seed)
    swarm = [Particle(dim, bounds, rng) for _ in range(num_particles)]
    global_best_pos = np.zeros(dim)
    global_best_score = np.inf
    history = []

    # initialize personal bests and global best
    for p in swarm:
        score = objective(p.position)
        p.best_score = score
        p.best_position = p.position.copy()
        if score < global_best_score:
            global_best_score = score
            global_best_pos = p.position.copy()

    for it in range(max_iter):
        for p in swarm:
            # update velocity
            r1 = rng.random(p.dim)
            r2 = rng.random(p.dim)
            cognitive = c1 * r1 * (p.best_position - p.position)
            social = c2 * r2 * (global_best_pos - p.position)
            p.velocity = w * p.velocity + cognitive + social

            # update position
            p.position = p.position + p.velocity

            # enforce bounds
            lower = bounds[:,0]
            upper = bounds[:,1]
            p.position = np.minimum(np.maximum(p.position, lower), upper)

            # evaluate
            score = objective(p.position)
            if score < p.best_score:
                p.best_score = score
                p.best_position = p.position.copy()
                # update global best if needed
                if score < global_best_score:
                    global_best_score = score
                    global_best_pos = p.position.copy()

        history.append(global_best_score)
        # optional: print progress
        if (it+1) % (max_iter//10 if max_iter>=10 else 1) == 0 or it==0:
            print(f"Iter {it+1}/{max_iter} — best score: {global_best_score:.6e}")

    return global_best_pos, global_best_score, history

# Example objective functions
def sphere(x: np.ndarray) -> float:
    return np.sum(x**2)

def rastrigin(x: np.ndarray) -> float:
    # global minimum at 0 with value 0
    A = 10
    return A * x.size + np.sum(x**2 - A * np.cos(2 * np.pi * x))

# Example run
if __name__ == "__main__":
    # choose problem
    problem = "rastrigin"   # "sphere" or "rastrigin"

    if problem == "sphere":
        dim = 10
        bounds = np.array([[-5.0, 5.0]] * dim)
        obj = sphere
    else:
        dim = 10
        bounds = np.array([[-5.12, 5.12]] * dim)
        obj = rastrigin

    best_pos, best_score, history = pso(
        objective=obj,
        dim=dim,
        bounds=bounds,
        num_particles=50,
        max_iter=300,
        w=0.729,
        c1=1.49445,
        c2=1.49445,
        seed=42
    )

    print("\n=== RESULT ===")
    print("Best score:", best_score)
    print("Best position:", best_pos)

    # Plot convergence
    plt.figure(figsize=(8,4))
    plt.plot(history, label="Global best")
    plt.yscale("log")
    plt.xlabel("Iteration")
    plt.ylabel("Best objective (log scale)")
    plt.title(f"PSO convergence on {problem}")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()
