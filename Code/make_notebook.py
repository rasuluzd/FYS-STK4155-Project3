"""Build the read-only analysis notebook.

LLM-assisted
------------
Code level 3. Claude Code and Codex supplied the generator structure and the section
scaffolding.
"""

import json
from pathlib import Path

cells = []


def section(title, source):
    """LLM-assisted: Codex wrote this function."""
    note = "> **LLM-assisted (level 4)**. Claude Code and OpenAI Codex generated this cell."
    cells.append({"cell_type": "markdown", "metadata": {}, "source": title + "\n\n" + note})
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": source})


section("""# How much does pixel layout matter on Fashion-MNIST?

Run all cells from the Code folder to reproduce the report from the saved runs.
The notebook writes figures and tables without fitting any models. Raw images are
used to show examples. The README gives training instructions for a fresh copy.""",
'''import os
from IPython.display import Image, display
import figures
import evaluation
import tables
from plot_style import set_style

os.environ["PREVIEW_DIR"] = "notebook_figures"
set_style()


def show(name):
    """LLM-assisted: Claude Code and Codex wrote this function."""
    getattr(figures, name)()
    display(Image(filename=f"notebook_figures/{name}.png"))''')

section("## Check the saved predictions and paired comparisons", "evaluation.analyse()")
section("""## How consistent was the small change at depth six?

These rates were close in the original grid. We repeated those two cells on the
same folds to recover paired differences. The original boosting choice stays fixed.""",
        "evaluation.compare_boosting_folds()")
section("""## First comparison on the original training hardware

Within each row we changed the feature order and trained again. The three seeds
use a single common permutation. The difference in the CNN lead compares the
two models on exactly the same validation images.""", "evaluation.original_shuffle()")
section("""## Does the result hold for other shuffles?

Width 1 moves individual pixels and width 28 leaves the image intact. We first
count the original right and down neighbours that keep their direction. Tiles can
move to a different position and still preserve internal neighbours. Each accuracy
row averages three model seeds. The final three numbers subtract the corresponding
intact validation accuracy for each seed. Shirts gives validation recall in percent.
The two searches below use the fitting pool only. These follow-ups do not change
the test results.""", "evaluation.analyse_layouts()")
for name in ["data_examples", "search_maps", "training_history", "tree_curves", "learning_curves",
             "pixel_shuffle", "ranking_and_cost", "confusion_matrices", "error_blocks", "per_class_f1",
             "roc_curves", "error_overlap", "hard_images", "inner_workings"]:
    command = f'show("{name}")'
    if name == "confusion_matrices":
        command += '\ndisplay(Image(filename="notebook_figures/other_matrices.png"))'
    section("## " + name.replace("_", " ").capitalize(), command)
section("## LaTeX tables", "tables.selection()\ntables.layouts()\ntables.results()\ntables.differences()\ntables.classes()")

for index, cell in enumerate(cells):
    cell["id"] = f"fashion-{index:02d}"
notebook = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}}}
Path(__file__).with_name("fashion_mnist.ipynb").write_text(json.dumps(notebook, indent=1), encoding="utf-8")
