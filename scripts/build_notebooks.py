#!/usr/bin/env python
"""Execute a script as a notebook with its figures shown inline.

The notebooks in notebooks/ let a reader browse code and figures on GitHub.
The scripts remain the source: `make all` does not use the notebooks.

Usage: python scripts/build_notebooks.py <script.py> <out.ipynb>
"""
import os
import sys
import tempfile

import jupytext
import nbformat
from nbclient import NotebookClient

BANNER = ("*Generated from `{script}` by `make notebooks`, with figures shown inline. "
          "`make all` writes the manuscript figures from the script itself.*")

SETUP = """# Notebook setup: find the shared modules and show figures inline
import sys
sys.path.insert(0, "scripts")
%matplotlib inline
import matplotlib
matplotlib.use = lambda *args, **kwargs: None  # keep the inline backend"""


def normalize(nb):
    """Drop run-dependent ids and timings and merge split output streams, so a
    rebuild gives the same file."""
    for i, cell in enumerate(nb.cells):
        cell["id"] = f"cell-{i}"
        cell.metadata.pop("execution", None)
        merged = []
        for out in cell.get("outputs", []):
            if (out.output_type == "stream" and merged and merged[-1].output_type == "stream"
                    and merged[-1].name == out.name):
                merged[-1].text += out.text
            else:
                merged.append(out)
        if "outputs" in cell:
            cell.outputs = merged


def main(script, out):
    nb = jupytext.read(script)
    nb.cells[:0] = [nbformat.v4.new_markdown_cell(BANNER.format(script=script)),
                    nbformat.v4.new_code_cell(SETUP)]
    # Files the notebook run writes go to a temporary directory.
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(CAPSULE_FIGURES_DIR=f"{tmp}/figures", CAPSULE_VALUES_DIR=f"{tmp}/values")
        NotebookClient(nb, timeout=1800, kernel_name="python3").execute()
    normalize(nb)
    nbformat.write(nb, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
