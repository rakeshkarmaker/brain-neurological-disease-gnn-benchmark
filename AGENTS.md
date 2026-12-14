# Repository Guidelines

## Project Structure

Experiment code lives in `notebooks/`. Start with `00_setup.ipynb`, then run `01_Data_Exploration.ipynb` and `02_Graph_Construction.ipynb` to prepare OASIS metadata and build graphs. Use `02b_Graph_Visualization.ipynb` to inspect the graphs, `03_Baseline_Models.ipynb` for baselines, and the `04a`, `04b`, and `5a`/`5b` notebooks for GCN, GAT, and hybrid experiments.

Shared paths live in `config/paths.py`. Saved models and experiment outputs live in `models/`, `results/`, `notebooks/models_gnn/`, and `notebooks/results_gnn/`. Reports and slides live in `docs/`.

## Local Setup and Development

- `conda env create -f environment.yml` creates the pinned Python 3.12 environment for Windows and CUDA. On other platforms, adapt the platform-specific package pins.
- `conda activate gnn_benchmark` activates the experiment environment. Select its Python kernel in your Jupyter frontend.
- Set `BASE_DIR` in `config/paths.py` to your checkout and review notebook-local paths before running cells. Place OASIS inputs in `data/oasis1/`, including `oasis_cross-sectional.csv`. Keep datasets and machine-specific paths out of commits.

## Coding Style

Use four-space indentation, `snake_case` for Python functions and variables, and uppercase names for path constants such as `PROCESSED_DIR`. Follow the numbered filenames for new workflow notebooks and use descriptive headings for each stage. The repository has no configured formatter or linter.

## Testing and Reproducibility

Use `notebooks/00_setup.ipynb` for environment checks and a small PyTorch Geometric smoke test. Restart the kernel and run the affected notebook from top to bottom after preparing its upstream inputs. For model changes, record the seed, data split, and comparable metrics. There is no automated test suite or coverage threshold.

## Commits and Pull Requests

Git history uses short, plain-language subjects such as “Readme Updated”. Keep subjects brief and name the affected notebook or experiment. Work on a focused branch. In the pull request, summarize the change, list the notebooks run, report relevant metric or plot changes, and link any related issue.
