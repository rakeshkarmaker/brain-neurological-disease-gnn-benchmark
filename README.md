# Brain Neurological Disease GNN Benchmark

This repository compares classifiers for CDR-defined dementia status in OASIS-1. The experiment uses regional gray-matter measurements from preprocessed structural T1 MRI. All sessions share a graph whose edges are based on distances between regions of the AAL SPM12 atlas.

## Setup

The Conda environment uses Python 3.12 and pins the libraries used by the notebooks. On Windows and Linux it installs the CPU build of PyTorch 2.12.1 by default.

```powershell
conda env create -f environment.yml
conda activate gnn_benchmark
```

To keep an existing environment, create the new one with `conda env create -f environment.yml -n gnn_benchmark_updated`. Select the new environment as your Jupyter kernel in VS Code or another frontend.

For an NVIDIA GPU that supports the CUDA 12.6 build, install it from the official PyTorch wheel index in the activated environment.

```powershell
python -m pip install "torch==2.12.1+cu126" --index-url https://download.pytorch.org/whl/cu126
```

### Download the OASIS-1 data

- **Clinical metadata.** Download [`oasis_cross-sectional.csv`](https://www.nitrc.org/frs/download.php/6348/oasis_cross-sectional.csv). It provides the session IDs and Clinical Dementia Rating (CDR) labels. If you already have the main cross-sectional workbook, export its worksheet as `oasis_cross-sectional.csv`. [Official OASIS-1 download page](https://sites.wustl.edu/oasisbrains/home/oasis-1/)
- **Preprocessed MRI maps.** Download [`archive_dartel.tgz`](https://www.nitrc.org/frs/download.php/6364/archive_dartel.tgz), listed as **Oasis cross-sectional: BET + SPM8 segment + DARTEL normalization**. Extract it and keep the `mwrc1*.nii.gz` gray-matter map for each session. The raw MRI discs, FreeSurfer archives, and reliability spreadsheet are optional for this workflow. [NITRC file list](https://www.nitrc.org/frs/?group_id=728)

Place the extracted subject folders directly beside the CSV. Each subject folder must match a CSV session ID and contain one gray-matter map.

```text
data/oasis1/
├── oasis_cross-sectional.csv
└── OAS1_0001_MR1/
    └── mwrc1OAS1_0001_MR1_mpr_anon_fslswapdim_bet.nii.gz
```

For Colab or a custom data location, set `OASIS_DATA_ROOT` to the absolute path of the parent of `oasis1/` before running the project notebooks.

### Google Colab

Select a **GPU** under **Runtime → Change runtime type** for neural training. The first cell of `00_setup.ipynb` clones or fast-forwards the `redemption` branch, mounts Drive, and checks the data layout. For manual setup in a fresh runtime, use the cell below. Adjust the Drive data path to the folder that contains your `oasis1/` directory.

```python
import os
from pathlib import Path
import subprocess
from google.colab import drive

drive.mount("/content/drive")
repo = Path("/content/brain-neurological-disease-gnn-benchmark-redemption")
if not repo.exists():
    subprocess.run([
        "git", "clone", "--depth", "1", "--single-branch", "--branch", "redemption",
        "https://github.com/rakeshkarmaker/brain-neurological-disease-gnn-benchmark.git",
        str(repo),
    ], check=True)
if not (repo / "benchmark" / "runs.py").is_file():
    raise FileNotFoundError(f"Missing benchmark/runs.py in the redemption checkout at {repo}")
os.chdir(repo)
os.environ["OASIS_DATA_ROOT"] = "/content/drive/MyDrive/oasis-benchmark/data"
os.environ["OASIS_RUNS_ROOT"] = "/content/drive/MyDrive/oasis-benchmark/runs"
```

Run `00_setup.ipynb` to install the additional Colab dependencies and check the device. Keep Colab's PyTorch installation. The local Conda setup installs a CPU wheel by default. A build ending in `+cpu` cannot use an NVIDIA GPU. If you already replaced PyTorch, reconnect to a fresh GPU runtime and rerun the preparation and setup cells. Expect `CUDA Available: True` before GPU training.

If Colab opens a separate runtime for another notebook, repeat the preparation cell and the dependency install cell from `00_setup`. The Drive runs directory lets that notebook continue the existing run. Use `START_NEW_RUN = False` if you rerun all setup cells to resume.

Open the notebook and check out the Python modules from the same revision. If Colab already imported benchmark modules before a checkout update, restart the session and rerun setup from the top so Python loads the updated files.

To run an unpublished revision in Colab, extract the matching notebooks, `benchmark/`, `config/`, and `environment.yml` into one directory under `/content`. Set `OASIS_REPO_ROOT` to that directory before running the first setup cell. The dataset and output directories continue to use the existing Drive paths.

## Run the notebooks

1. Run `notebooks/00_setup.ipynb` to check the environment and start a numbered run. Leave `START_NEW_RUN = True` for a new run or set it to `False` to resume the latest open run.
2. Run `01_Data_Exploration.ipynb` to prepare metadata. The target uses CDR 0 as the negative class and valid CDR values above 0 as the positive class. Sessions with missing or invalid CDR are excluded.
3. Run `02_Graph_Construction.ipynb` to extract regional means and build graphs. The first run may download the AAL atlas. Run `02b_Graph_Visualization.ipynb` to inspect the shared atlas adjacency.
4. Run the model notebooks listed below. Start each from a fresh kernel and run all cells. They use the latest run folder by default.

| Notebook | Models |
| --- | --- |
| `03_Baseline_Models.ipynb` | Majority class, SVM, random forest, logistic regression, and MLP on the regional MRI measurements |
| `04a_GNN_MODEL_GCN.ipynb`, `04b_GNN_MODEL_GAT.ipynb` | Weighted GCN, matched GCN with self-loops only, and GAT with distance as an edge feature |
| `5a_HybridModel.ipynb` | Summaries-only MLP and GCN with a second branch for the same regional intensity summaries |
| `5b_HybridModel.ipynb` | Age-only, demographics-only, morphometry-only, and combined logistic regressions, plus the GCN with the combined features |

Run `06_Model_Comparison.ipynb` after training to generate the main comparison table and figures. It finalizes a baseline-only run once the required artifacts are in place. New runs include the TERM and HACL continuation by default and stay open until the `08` comparison. To run only the original benchmark, set `INCLUDE_TERM_HACL = False` in `00_setup.ipynb`.

## OASIS-1 TERM and HACL continuation

Run `07_a_GCN_Reference.ipynb`, `07_b_GCN_TERM.ipynb`, `07_c_GCN_HACL.ipynb`, and `07_d_GCN_TERM_HACL.ipynb` after `06` in the same run. They share the OASIS-1 atlas graphs, participant split, GCN backbone, and training protocol. Notebook 07b runs TERM and a control with one learned scale for all atlas edges. Notebook 08 records whether the held-out predictions of the 04a GCN and 07a reference agree within tolerance.

TERM learns symmetric, positive multipliers on the existing atlas-distance edges. HACL adds a supervised, CDR-conditioned auxiliary loss with weight 0.3. It compares homologous left and right AAL regions before the final activation and dropout. A norm penalty discourages collapsed embeddings, and the reports record cosine similarity and low-norm pair counts by CDR class. This adapts the hypotheses in `research_assumption.md` to structural MRI with a shared atlas topology. The ablations evaluate predictive performance and learned representations. The edge weights represent atlas geometry and provide no measurement of individual brain connectivity.

Run `08_TERM_HACL_Comparison.ipynb` to export the ablation CSV, PNG, and PDF into the same run folder. The reports include paired differences from the matched GCN, TERM versus the shared scaling control, the combined model versus each component, and the TERM–HACL interaction. Notebook 08 finalizes the run when the main comparison and all five 07 variants have their required outputs.

## Evaluation and artifacts

The models use the same seeded, stratified participant splits. Twenty percent of participants are held out for testing. Validation uses twenty percent of the remaining participants. Sessions from the same participant stay in the same split. Scaling and imputation are fitted on training data. Neural models select checkpoints by validation macro F1. To assess training variability, create a new run with the same `SPLIT_SEED` and a different `TRAIN_SEED` in 00. To assess split sensitivity, preselect different split seeds and run the same comparisons for each. Report each run and its seeds because these internal splits can reuse participants.

Graph construction requires every atlas-region voxel center to fall inside the scan's field of view. It records missing scans and incomplete coverage in the run's `data/graph_exclusions.csv`. This checks spatial coverage using the NIfTI affines. Check anatomical registration separately by overlaying the atlas on representative input scans.

Each run gets its own folder under `runs/`, named with a counter and the local date and time. The folder also contains an environment snapshot and timestamps with the time zone offset.

```text
runs/0001_2026-12-14_15-30-00/
├── run.json
├── completed.json
├── environment.yml
├── data/         # Processed metadata, atlas, graphs, and QC exclusions
├── figures/      # Images, interactive HTML, and comparison PDF
├── reports/      # Split manifest, predictions, metrics, and comparison CSV
├── models/       # Classical models and fitted preprocessing
└── checkpoints/  # Best neural weights selected on validation data
```

Set `OASIS_RUNS_ROOT` before opening the notebooks to save runs somewhere else. To revisit a particular run or work on more than one open run, set `OASIS_RUN_ID` in the kernel environment to its exact folder name. Clear that variable to return to the latest run. Completed runs are read-only through the notebook workflow. The original OASIS scans remain in the shared input directory.

Notebook 06 also exports `model_contrasts.csv` and `age_matched_sensitivity.csv`. The latter reuses the fitted models and matches opposite CDR labels within three years of age, using at most one age-observed holdout session per participant. Interpret those results alongside the matched pair count and the primary full-holdout results.

Balanced accuracy, macro F1, and ROC AUC include 95% percentile bootstrap intervals from 2,000 draws. Each draw resamples participants within label groups and retains all their test sessions together. Paired comparisons reuse those draws across models. The intervals describe holdout sampling variation for fixed fitted models. Start a new run in 00 to use this protocol with updated graphs and controls. Existing completed runs retain their original reports.

The evaluation is exploratory on the internal OASIS-1 holdout because these controls were added after reviewing earlier results from it. Existing plots, checkpoints, and reports elsewhere in the repository were produced by earlier experiments.

The comparison workflow and graph training updates used guidance from [Kassis, Agarwal, He, Patel, and Brueckner, *Scientific Agent Skills* (2026)](https://arxiv.org/abs/2609.00065).

## Contributing

Open a focused pull request that describes the affected experiment and the notebooks you ran. Include the run ID when reporting metrics and keep OASIS data and subject-level outputs out of commits.

Run the benchmark regression tests with `python -m unittest discover -s tests`.
