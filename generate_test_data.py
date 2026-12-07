from pathlib import Path

import matplotlib.pyplot as plt 

import numpy as np

# Use the same x-values as the training curves.
x = np.linspace(-5, 5, 100)


# USER INPUT ---------------------------------------------------------
family = "Gaussian"  # Change only this line to change function type 
equations = {
    "Linear": -0.8 * x + 1,
    "Quadratic": -1.2 * (x + 1)**2 + 5,
    "Cubic": 0.4 * x**3 - 3 * x,
    "Sine": 1.8 * np.sin(2.4 * x + 0.7),
    "Exponential": 2 * np.exp(-0.7 * x) + 3,
    "Gaussian": 2.5 * np.exp(-((x - 1.4) / 0.7)**2),
}
y = equations[family]

# Add noise using the same method as the training data.
noise = 0.1
# --------------------------------------------------------------------

rng = np.random.default_rng(0)
y = y + rng.normal(0, noise * np.std(y), len(x))

# Save the test graph beside this script.
output = Path(__file__).resolve().parent / "test_graph.csv"
np.savetxt(output, np.column_stack((x, y)), delimiter=",")

print(f"Saved {output}")

plt.scatter(x,y)
plt.xlabel("x")
plt.ylabel("y")
plt.show()
