# Agent Notes

## Workspace

- Current working directory: `/root/VIAL`
- Captured at: `2026-04-09` (UTC)

## Python / Virtual Environment

- `python --version`: `Python 3.12.3`
- `which python`: `/root/miniconda3/bin/python`
- `VIRTUAL_ENV`: not set
- `CONDA_PREFIX`: not set
- `CONDA_DEFAULT_ENV`: not set

Current shell is using the Miniconda base Python binary path, but no virtual environment or Conda environment is activated in this shell.

## Available Conda Environments

From `conda env list`:

- `base` -> `/root/miniconda3`
- `llama_factory` -> `/root/miniconda3/envs/llama_factory`
- `skythought` -> `/root/miniconda3/envs/skythought`

## Repo Environment Helper

File: `activate_envs.sh`

Key points:

- Sets `HOME=/root/VIAL`
- Sets `MAMBA_ROOT_PREFIX=/root/VIAL/.miniforge3`
- Expects `micromamba` at `/root/VIAL/.miniforge3/micromamba`
- Initializes micromamba shell hook
- Declares available envs: `bootstrap`, `llama_factory`, `skythought`
- Suggested activation command: `micromamba activate llama_factory`

Note: this helper script refers to a repo-local micromamba setup, which is separate from the currently resolved `python` binary under `/root/miniconda3`.

## Dataset Directory

- Dataset path: `/autodl-fs/data`

Directory contents currently in use:

- `/autodl-fs/data/BreakHis_data`
- `/autodl-fs/data/Bespoke-Stratos-17k-Reasoning`
- `/autodl-fs/data/Bespoke-Stratos-17k-Reasoning-4096`
- `/autodl-fs/data/Bespoke-Stratos-17k-Reformatted`
- `/autodl-fs/data/Bespoke-Stratos-17k-Reformatted-4096`
- `/autodl-fs/data/Bespoke-Stratos-17k-Train-Posterior-PB`
- `/autodl-fs/data/Bespoke-Stratos-17k-Train-Posterior-PB-4096`
- `/autodl-fs/data/dataset_info.json`

Notes:

- `BreakHis_data` is available at `/root/autodl-fs/BreakHis_data`; this resolves to `/autodl-fs/data/BreakHis_data`
- The `*-4096` datasets are the filtered/local variants intended for the 4096-token workflow
- The posterior-training dataset to pair with `Bespoke-Stratos-17k-Reasoning-4096` is `Bespoke-Stratos-17k-Train-Posterior-PB-4096`
- The reformatted dataset to pair with the 4096 workflow is `Bespoke-Stratos-17k-Reformatted-4096`
