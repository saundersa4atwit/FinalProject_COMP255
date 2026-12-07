# FinalProject_COMP255 — Curve Guessing with PyTorch

This project trains a neural network to guess the family of a graph. It recognizes six families: Linear, Quadratic, Cubic, Sine, Exponential, and Gaussian. For each graph, it prints its best guess and a percentage score for each family.

## How to Run It

1. Install the required packages:

   ```bash
   python -m pip install numpy matplotlib torch notebook
   ```

2. Put `generate_data.py`, `generate_test_data.py`, and `Graph_Type_Classifier.ipynb` in the same folder. Run the following command to create the CSV files in `datasets/`:

   ```bash
   python generate_data.py
   ```

   For a repeatable run from scratch, start with an empty `datasets/` folder.

3. Open `Graph_Type_Classifier.ipynb` in Jupyter and run the cells from top to bottom.

## How the Model Learns

Each CSV contains one graph with 100 x-y points. Every graph uses the same x-values from −5 to 5, so the model uses the 100 y-values to recognize the shape. Each graph has one label, such as Cubic.

The notebook makes three copies of each original training curve:

- A left-to-right flip
- An upside-down flip
- A flip in both directions

Each copy keeps the original family label. For example, flipping a parabola upside down still gives a quadratic.

The 32 original training curves and their 96 flipped copies give the model 128 training examples. The test curves are kept separate and used to check how well the model guesses on graphs it hasn't trained on.

## Test Your Own Graph

Change `family` in `generate_test_data.py` and run the script:

```bash
python generate_test_data.py
```

The script saves the chosen graph as `test_graph.csv`. Rerun the final notebook cell to see the model's guess and the actual family.

## Sources

- Mark LeBlanc — `13M_hello_pytorch.ipynb`
- [10 PyTorch Optimizers You Must Know](https://medium.com/@benjybo7/10-pytorch-optimizers-you-must-know-c99cf3390899)
- [PyTorch — Optimizing Model Parameters](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html)
- ChatGPT 6.2
