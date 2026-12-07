# FinalProject_COMP255 — Curve Guessing with PyTorch

This project trains a feedforward neural network (multilayer perceptron, or MLP) to guess the family of a graph. It recognizes six families: Linear, Quadratic, Cubic, Sine, Exponential, and Gaussian. Given a graph, the model prints its best guess and a percentage score for each family.

## How to Run It

1. Install the required packages:

   ```bash
   python -m pip install numpy matplotlib torch notebook
   ```

2. Put `generate_data.py`, `generate_test_data.py`, and `NeuralNetwork_CurveGuessing.ipynb` in the same folder. Generate the CSV files using:

   ```bash
   python generate_data.py
   ```

   The `datasets/` folder must contain all ten rounds for each of the six families, named `linear_1.csv` through `linear_10.csv`, and similarly for the other families (60 files total). If the generator produces one round at a time, generate all ten rounds before running the notebook.

3. Open `NeuralNetwork_CurveGuessing.ipynb` in Jupyter and run the cells from top to bottom.

## How the Model Learns

Each CSV contains one graph with 100 x-y points. Every graph uses the same x-values from -5 to 5, so the model uses the 100 y-values to recognize its shape. Before training or prediction, each curve's y-values are centered and scaled using its mean and standard deviation. Each graph has one family label, such as Cubic.

Rounds 1, 2, 4, 5, 6, 7, 8, and 9 are used for training. Rounds 3 and 10 are kept separate for testing.

The notebook makes three copies of each original training curve:

- A left-to-right flip
- An upside-down flip
- A flip in both directions

Each copy keeps the original family label. For example, flipping a parabola upside down still gives a quadratic. The 48 original training curves and their 144 flipped copies give the model 192 training examples. The 12 test curves remain separate and are not augmented.

The model has 100 input features, two hidden layers with 16 and 8 neurons, ReLU activation functions, and six output scores. It uses cross-entropy loss and the Adam optimizer with a learning rate of 0.001. The training loop runs from epoch 0 through epoch 200. The notebook plots the training loss and reports training and testing accuracy.

## Results

In the saved notebook run, the model achieved 90.1% training accuracy and 91.7% testing accuracy, correctly classifying 11 of the 12 held-out graphs. One cubic graph was incorrectly classified as exponential. These results describe the saved run, not a guarantee of performance on new graphs.

## Test Your Own Graph

Change the selected `family` in `generate_test_data.py` and rerun the final notebook cell. The cell runs the script using `%run generate_test_data.py`, loads `test_graph.csv`, and prints the model's guess, the percentage scores for all six families, and the actual family. These scores are softmax outputs and are not necessarily calibrated probabilities.

The custom graph must use the same 100 x-values from -5 to 5 and contain finite, nonconstant y-values.

## Sources

- Mark LeBlanc — `13M_hello_pytorch.ipynb`
- [10 PyTorch Optimizers You Must Know](https://medium.com/@benjybo7/10-pytorch-optimizers-you-must-know-c99cf3390899)
- [PyTorch — Optimizing Model Parameters](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html)
- ChatGPT 6.2
