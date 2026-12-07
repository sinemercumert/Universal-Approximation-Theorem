import numpy as np
import matplotlib.pyplot as plt
from scipy.special import expit, logit
from sklearn.neural_network import MLPRegressor


# Target function
def f(x):
    return 0.2 + 0.4 * x**2 + 0.3 * x * np.sin(15 * x) + 0.05 * np.cos(50 * x)


# Bump network
class BumpNetwork:
    def __init__(self, f, N, domain=(0.0, 1.0)):
        self.a, self.b = domain
        grid = np.linspace(self.a, self.b, 10000)
        vals = f(grid)
        self.y_min = np.min(vals)
        self.y_max = np.max(vals)
        span = self.y_max - self.y_min if self.y_max > self.y_min else 1.0

        self.w = 200.0 * N / (self.b - self.a)
        edges = np.linspace(self.a, self.b, N + 1)
        mid = (edges[:-1] + edges[1:]) / 2
        edges[0] -= 10 / self.w
        edges[-1] += 10 / self.w

        f_scaled = np.clip((f(mid) - self.y_min) / span, 1e-6, 1 - 1e-6)
        h = logit(f_scaled)

        self.b1 = -self.w * np.concatenate([edges[:-1], edges[1:]])
        self.w2 = np.concatenate([h, -h])
        self.neurons = 2 * N
        self.params = 6 * N + 1

    def __call__(self, x):
        hidden = expit(self.w * np.asarray(x)[:, None] + self.b1)
        out_scaled = expit(hidden @ self.w2)
        span = self.y_max - self.y_min if self.y_max > self.y_min else 1.0
        return out_scaled * span + self.y_min


# Trained network
def train(f, neurons):
    x = np.random.default_rng(0).uniform(0, 1, 1000)
    best = None
    for seed in range(5):
        net = MLPRegressor(hidden_layer_sizes=(neurons,), activation="logistic",
                           solver="lbfgs", max_iter=5000, tol=1e-12,
                           random_state=seed).fit(x[:, None], f(x))
        loss = np.mean((net.predict(x[:, None]) - f(x)) ** 2)
        if best is None or loss < best[0]:
            best = (loss, net)
    return lambda t: best[1].predict(np.asarray(t)[:, None])


# Average and max deviation
def deviation(model, f):
    x = np.linspace(0, 1, 10001)
    e = np.abs(model(x) - f(x))
    return e.mean(), e.max()


# Run
def main():
    print("Bump network (w = 1000 for N = 5)")
    print(f"{'N':>5} {'neurons':>8} {'params':>7} {'avg dev':>9} {'max dev':>9}")
    for N in [5, 10, 20, 50, 100, 200, 500]:
        net = BumpNetwork(f, N)
        avg, mx = deviation(net, f)
        print(f"{N:>5} {net.neurons:>8} {net.params:>7} {avg:>9.4f} {mx:>9.4f}")

    print("\nBump network vs trained network (same size)")
    print(f"{'neurons':>8} {'bump avg':>9} {'bump max':>9} {'train avg':>10} {'train max':>10}")
    for N in [5, 10, 20, 50]:
        bump = BumpNetwork(f, N)
        trained = train(f, 2 * N)
        a1, m1 = deviation(bump, f)
        a2, m2 = deviation(trained, f)
        print(f"{2 * N:>8} {a1:>9.4f} {m1:>9.4f} {a2:>10.4f} {m2:>10.4f}")

    x = np.linspace(0, 1, 2000)
    plt.figure(figsize=(8, 4.5))
    plt.plot(x, f(x), "k", lw=2, label="f(x)")
    for N in [5, 20, 100]:
        plt.plot(x, BumpNetwork(f, N)(x), label=f"N = {N}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("approximations.png", dpi=120)


if __name__ == "__main__":
    main()