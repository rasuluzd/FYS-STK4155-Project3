# FYS-STK4155 Project 3 — How much does pixel layout matter on Fashion-MNIST?

Rasul Ruslanovitsj Øzdber, University of Oslo

I compare logistic regression, a feed-forward neural network, a random forest, gradient boosting and a convolutional neural network on Fashion-MNIST. To see how much neighbouring pixels matter, I shuffle individual pixels or whole squares in the same way across images, retrain the models and compare their validation accuracies.

## What's in the repository

- [report/](report/) contains the [PDF](report/report.pdf), LaTeX source, references, figures and tables.
- [Code/](Code/) contains the models, experiment scripts, tests and the [Fashion-MNIST notebook](Code/fashion_mnist.ipynb). The notebook uses the saved results to reproduce the figures, tables and paired comparisons.
- [results/](results/) contains the training and validation results in JSON files and the final test labels and probabilities in NPZ files.

## How to run

Run these commands from the root of the repository. I tested the code with Python 3.13.

```sh
python -m pip install -r requirements.txt
python -m pytest Code/tests -q
jupyter notebook Code/fashion_mnist.ipynb
```

Run all cells to reproduce the analysis without retraining. Fashion-MNIST downloads to `data/` on first use. The loader checks each file against its published checksum.

To repeat the training, use a separate copy with an empty `results/` folder. Run the stages in order. The final stage evaluates each model once on the test set and refuses to overwrite saved predictions.

```sh
python Code/experiments.py search
python Code/experiments.py history
python Code/experiments.py curves
python Code/experiments.py final
python Code/tree_checks.py
python Code/layouts.py
```

The additional layout experiments use training and validation images only. I examined the test errors before studying shirt recall, so that comparison is exploratory.

## Use of LLMs

I used Claude Code and OpenAI Codex for language editing, LaTeX formatting, coding and testing. Appendix B of the report describes their contributions by section and file. Assisted functions have an `LLM-assisted` tag, and the notebook includes notes above assisted cells.

