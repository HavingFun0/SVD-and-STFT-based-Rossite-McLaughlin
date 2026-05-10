# Spectroscopic Transit Obliquity Analysis

This repository contains a Python workflow for simulating and analyzing high-resolution spectroscopic transit observations. The project focuses on estimating RV and R of transit spectroscopy time series given stellar rotation (vsini), center-to-limb variation, transit geometry (impact parameter and projected obliquity), using short-time Fourier transform (STFT) and singular value decomposition (SVD) methods.

The code is designed for exploratory scientific analysis in Jupyter notebooks while keeping the core numerical routines organized in reusable Python modules.

## Overview

The repository provides tools to:

- simulate disk-integrated and planet-blocked stellar spectra during transit;
- model rotational and instrumental spectral broadening;
- apply velocity shifts in Fourier spacex
- build STFT representations of observed spectra and model components;
- estimate RV and R of the transiting planet with SVD-based methods.

## Repository Structure

```text
.
├── SVD_obliquean.ipynb      # M ed notebook for SVD-based obliquity analysis  
├── stft_routi.an.py         # STFT data structures, scoring, kernel recovery, and SVD utilities
├── transit_simulation.py    # Transit geometry and synthetic spectral transit simulation routines
├── utils.py                 # Spectral broadening and velocity-shift helper functions
└── data/                          # Input data direct
```

## Main Components

### `utils.py`

General spectral utilities, including:

- rotational broadening kernels;
- Gaussian instrumental broadening kernels;
- Fourier-domain velocity shifts.

### `transit_simulation.py`

Simulation routines for generating synthetic transit spectra. This module includes functions for:

- constructing planetary transit paths for a given obliquity and impact parameter;
- preparing stellar flux models from center-to-limb intensity profiles;
- evaluating disk-integrated and planet-blocked spectra on multi-resolution spatial grids;
- generating normalized time-series spectra during transit.

### `stft_routines.py`

STFT-based analysis tools, including:

- construction of STFT data and model blocks;
- velocity-dependent scoring against model components;
- truncated SVD decomposition of spectral blocks.

### `SVD_obliquity.ipynb`

The main analysis notebook. It demonstrates the workflow for simulating or loading transit spectra, organizing the data, applying SVD-based analysis, and presenting the RV and R estimation for transiting planet.

## Requirements

The code uses the following main Python packages:

- `numpy<2.0`
- `scipy`
- `astropy`
- `numba`
- `tqdm`
- `matplotlib`
- `spectres`
- `jupyter`

A minimal installation command is:

```bash
pip install "numpy<2.0" scipy astropy numba tqdm matplotlib spectres jupyter
```

## Data

The notebook expects external spectral input data, for example:

```text
./data/CLV_atlas.pkl
```

Large data files are not included by default. Place required input files in a local `data/` directory before running the notebook.








