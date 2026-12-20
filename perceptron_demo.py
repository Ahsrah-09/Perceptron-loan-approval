"""Perceptron loan-approval demo.

Part 1 reproduces the notebook's hand-set perceptron and shows its behaviour.
Part 2 (extra, not in the notebook) trains a perceptron with the learning rule on
SYNTHETIC loan data, to show what a perceptron is meant to do.

Usage:  python perceptron_demo.py
"""
import numpy as np


class Perceptron:
    """Same class as the notebook: fixed weights and bias, threshold 0.5."""

    def __init__(self, weights, bias):
        self.weights = np.array(weights)
        self.bias = bias

    def predict(self, inputs):
        z = np.dot(self.weights, np.array(inputs)) + self.bias  # w1*x1 + w2*x2 + b
        return 1 if z > 0.5 else 0


class TrainablePerceptron:
    """Perceptron learning rule: w <- w + lr * (target - prediction) * x."""

    def __init__(self, n_features, lr=0.1, epochs=100):
        self.w = np.zeros(n_features)
        self.b = 0.0
        self.lr, self.epochs = lr, epochs

    def predict(self, X):
        return (np.asarray(X) @ self.w + self.b > 0).astype(int)

    def fit(self, X, y):
        for epoch in range(self.epochs):
            errors = 0
            for xi, target in zip(X, y):
                update = self.lr * (target - self.predict(xi))
                self.w += update * xi
                self.b += update
                errors += int(update != 0)
            if errors == 0:
                return epoch + 1  # epochs needed to converge
        return self.epochs


if __name__ == "__main__":
    print("PART 1: notebook perceptron (weights 0.6, 0.4; bias 1; threshold 0.5)")
    p = Perceptron([0.6, 0.4], 1)
    for case in ([80000, 8000], [10000, 50000], [0, 0], [-100, -100]):
        print(f"  inputs {case} -> {p.predict(case)}")

    print("\nPART 2 (extra): learning on synthetic data")
    rng = np.random.default_rng(0)
    income = rng.uniform(20, 150, 400)   # thousands per year
    loan = rng.uniform(1, 50, 400)       # thousands requested
    X = np.column_stack([income, loan])
    y = (income > 4 * loan).astype(int)  # rule: approve if income is over 4 times the loan
    keep = np.abs(income - 4 * loan) > 5  # keep a margin so the classes are separable
    X, y = X[keep], y[keep]
    mean, std = X.mean(0), X.std(0)
    Xs = (X - mean) / std
    model = TrainablePerceptron(2, lr=0.1, epochs=100)
    epochs = model.fit(Xs, y)
    acc = (model.predict(Xs) == y).mean()
    print(f"  samples: {len(y)} | approve share: {y.mean():.1%}")
    print(f"  converged in {epochs} epochs | accuracy: {acc:.1%}")
    print(f"  learned weights {model.w.round(3)}, bias {model.b:.3f}")
    old = np.array([p.predict(r) for r in X])
    print(f"  notebook perceptron accuracy on the same data: {(old == y).mean():.1%}")
