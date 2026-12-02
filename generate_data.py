from pathlib import Path
import matplotlib.pyplot as plt 

import numpy as np


def save_round(datasets, x, functions, number, noise, rng):
    for name, y in functions.items():
        if noise > 0:
            y = y + rng.normal(0, noise * np.std(y), len(x))

        path = datasets / f"{name}_{number}.csv"
        if not path.exists():
            np.savetxt(path, np.column_stack((x, y)), delimiter=",") 
        

def main():
    datasets = Path(__file__).resolve().parent / "datasets"
    datasets.mkdir(exist_ok=True)
    x = np.linspace(-5, 5, 100)
    rng = np.random.default_rng(0)

    # Round 1
    functions = {
        "linear": 2*x + 1,
        "quadratic": x**2,
        "cubic": x**3,
        "sine": np.sin(x),
        "exponential": np.exp(x),
        "gaussian": np.exp(-x**2),
    }
    save_round(datasets, x, functions, 1, 0, rng)

    # Round 2
    functions = {
        "linear": -3*x + 4,
        "quadratic": 2*x**2 + 3*x - 1,
        "cubic": x**3 - 4*x,
        "sine": 2*np.sin(2*x),
        "exponential": 2*np.exp(0.5*x),
        "gaussian": 2*np.exp(-(x - 1)**2),
    }
    save_round(datasets, x, functions, 2, 0.1, rng)

    # Round 3
    functions = {
        "linear": 0.5*x - 3,
        "quadratic": -2*x**2 + 4*x + 3,
        "cubic": -0.5*x**3 + 2*x**2 - 3*x + 1,
        "sine": 3*np.sin(3*x + 1) + 2,
        "exponential": 3*np.exp(-0.8*x) + 1,
        "gaussian": 3*np.exp(-2*(x + 1)**2) + 1,
    }
    save_round(datasets, x, functions, 3, 0.2, rng)

    # Rounds 4 through 10
    for number, offset in enumerate(np.linspace(-0.9, 0.9, 7), start=4):
        z = x - offset
        functions = {
            "linear": (1.5 + offset) * x + offset,
            "quadratic": (1 + abs(offset)) * z**2 - offset,
            "cubic": z**3 + 6 * offset * z,
            "sine": np.sin((1.4 + offset) * x + 2 * offset),
            "exponential": np.exp((0.65 + 0.35 * offset) * x),
            "gaussian": np.exp(-(z / (1.3 + 0.5 * offset))**2),
        }
        save_round(datasets, x, functions, number, 0, rng)

    print(f"All 60 curves are ready in {datasets}")


if __name__ == "__main__":
    main()
