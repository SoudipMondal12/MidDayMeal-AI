"""AHP (Analytic Hierarchy Process) weights for the four plate-score parameters.

Fill in the six pairwise judgments below, then run `python ahp.py` to see the weights and
the consistency ratio. The app reads the same numbers, so no other file needs changing.

How to fill PAIRWISE (Saaty scale): each value says how much MORE important the first
parameter is than the second.
    1 = equally important   3 = moderately more   5 = strongly more
    7 = very strongly more  9 = extremely more    (2, 4, 6, 8 = in-between)
    1/3, 1/5, 1/7, 1/9 = the second parameter is more important than the first.
Example: ("P2", "P1"): 3 means Protein Sources is moderately more important than Food Diversity.

With n = 4 parameters, n(n-1)/2 = 6 comparisons are needed. The placeholder below sets every
judgment to 1 (all equal), so every weight is 0.25 until real judgments are entered.
"""

from __future__ import annotations

CODES: tuple[str, ...] = ("P1", "P2", "P3", "P4")

PAIRWISE: dict[tuple[str, str], float] = {
    ("P1", "P2"): 1,
    ("P1", "P3"): 1,
    ("P1", "P4"): 1,
    ("P2", "P3"): 1,
    ("P2", "P4"): 1,
    ("P3", "P4"): 1,
}

# Saaty's random consistency index, by matrix size.
RANDOM_INDEX = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24}
CONSISTENT_BELOW = 0.10


def build_matrix(pairwise: dict[tuple[str, str], float] = PAIRWISE) -> list[list[float]]:
    n = len(CODES)
    matrix = [[1.0] * n for _ in range(n)]
    for (a, b), value in pairwise.items():
        if value <= 0:
            raise ValueError(f"AHP judgment for {a} vs {b} must be positive")
        i, j = CODES.index(a), CODES.index(b)
        matrix[i][j] = float(value)
        matrix[j][i] = 1.0 / float(value)
    return matrix


def compute_weights(pairwise: dict[tuple[str, str], float] = PAIRWISE) -> dict[str, object]:
    """Principal-eigenvector weights, lambda_max, consistency index and ratio."""
    matrix = build_matrix(pairwise)
    n = len(matrix)
    w = [1.0 / n] * n
    for _ in range(200):  # power iteration
        product = [sum(matrix[i][j] * w[j] for j in range(n)) for i in range(n)]
        total = sum(product)
        new_w = [p / total for p in product]
        if max(abs(a - b) for a, b in zip(new_w, w)) < 1e-12:
            w = new_w
            break
        w = new_w
    lambda_max = sum(sum(matrix[i][j] * w[j] for j in range(n)) / w[i] for i in range(n)) / n
    ci = (lambda_max - n) / (n - 1)
    ri = RANDOM_INDEX[n]
    cr = ci / ri if ri else 0.0
    return {
        "weights": dict(zip(CODES, w)),
        "lambda_max": lambda_max,
        "ci": ci,
        "cr": cr,
        "consistent": cr < CONSISTENT_BELOW,
        "placeholder": all(abs(v - 1) < 1e-9 for v in pairwise.values()),
    }


if __name__ == "__main__":
    info = compute_weights()
    for code, weight in info["weights"].items():
        print(f"{code}: {weight:.4f}")
    print(f"lambda_max = {info['lambda_max']:.4f}  CI = {info['ci']:.4f}  CR = {info['cr']:.4f}")
    print("Consistent (CR < 0.10)" if info["consistent"] else "NOT consistent: revise the judgments")
    if info["placeholder"]:
        print("Placeholder judgments (all 1): weights are equal until real AHP judgments are entered.")
