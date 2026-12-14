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

Put the OASIS-1 metadata at `data/oasis1/oasis_cross-sectional.csv` and each prepared gray-matter NIfTI volume at `data/oasis1/<session-id>/mwrc1*.nii.gz`. The session folder must match the CSV ID, such as `OAS1_0001_MR1`. The workflow expects one spatially prepared gray-matter volume per included session. To use another data directory, set `OASIS_DATA_ROOT` to the absolute path of the directory containing `oasis1/` before starting the kernel.

## Run the notebooks

1. Open `notebooks/00_setup.ipynb` to check imports, hardware, and input locations.
2. Run `01_Data_Exploration.ipynb` to prepare metadata. The target uses CDR 0 as the negative class and valid CDR values above 0 as the positive class. Sessions with missing or invalid CDR are excluded.
3. Run `02_Graph_Construction.ipynb` to extract regional means and build graphs. The first run may download the AAL atlas. Run `02b_Graph_Visualization.ipynb` to inspect the shared atlas adjacency.
4. Run the comparison notebooks listed below. Start each from a fresh kernel and run all cells.

| Notebook | Models |
| --- | --- |
| `03_Baseline_Models.ipynb` | Majority class, SVM, random forest, logistic regression, and MLP on the regional MRI measurements |
| `04a_GNN_MODEL_GCN.ipynb`, `04b_GNN_MODEL_GAT.ipynb` | GCN with distance weights and GAT with distance as an edge feature |
| `5a_HybridModel.ipynb` | GCN with a second branch for regional intensity summaries |
| `5b_HybridModel.ipynb` | Clinical-only logistic regression and GCN with a separate branch for demographics and morphometry |

Run `06_Model_Comparison.ipynb` after training to generate the comparison table and figures.

## Evaluation and artifacts

The models use the same seeded, stratified participant splits. Twenty percent of participants are held out for testing. Validation uses twenty percent of the remaining participants. Sessions from the same participant stay in the same split. Fits for scaling and imputation use the training split. Neural models select checkpoints by validation macro F1.

Graph construction requires every atlas-region voxel center to fall inside the scan's field of view. It records missing scans and incomplete coverage in `data/processed/graph_exclusions.csv` or the corresponding directory under `OASIS_DATA_ROOT`. This checks spatial coverage using the NIfTI affines. Check anatomical registration separately by overlaying the atlas on representative input scans.

Find the split manifest and per-model accuracy, balanced accuracy, macro F1, ROC AUC, average precision, and confusion matrix in `results/benchmark/<cohort-id>/`. Model reports include held-out predictions, package versions, and validation history for neural models. Model files and fitted preprocessing are in `models/benchmark/<cohort-id>/`.

The comparison notebook exports `model_comparison.csv`, `model_comparison.png`, and `model_comparison.pdf`. Balanced accuracy and macro F1 include 95% percentile bootstrap intervals from 2,000 draws. Each draw resamples participants within label groups and retains all their test sessions together. The intervals describe holdout sampling variation for the fitted models. Changed graphs, clinical metadata, or recorded package versions create a new cohort folder. After upgrading from older reports, rerun graph construction and the model notebooks, then select the new cohort in the comparison notebook.

The evaluation is an internal OASIS-1 holdout. Existing plots, checkpoints, and reports elsewhere in the repository were produced by earlier experiments.

The comparison workflow and graph training updates used guidance from [Kassis, Agarwal, He, Patel, and Brueckner, *Scientific Agent Skills* (2026)](https://arxiv.org/abs/2609.00065).

## Contributing

Open a focused pull request that describes the affected experiment and the notebooks you ran. Include the cohort ID when reporting metrics and keep OASIS data and subject-level outputs out of commits.

Run the reporting regression test with `python -m unittest discover -s tests`.
