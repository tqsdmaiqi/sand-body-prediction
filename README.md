# Sand body thickness prediction code

Code accompanying _Reliable virtual sample augmentation with geological constraints for seismic prediction of sand body thickness_.

## Data availability

The data repository is available at [sand-body-data](https://github.com/tqsdmaiqi/sand-body-data). Place the seismic attribute file at `data/seismic_grid.csv` before running the prediction workflow.

The original study data are subject to confidentiality restrictions. Numerical values in the publicly released dataset have therefore been obfuscated to protect confidential information. Predictions, evaluation metrics and visualizations generated using this dataset are not guaranteed to match the results reported in the paper. The released data are intended to support workflow execution and methodological understanding rather than exact numerical reproduction of the original study.

## Prediction workflow

The verified compact workflow fits a boosted regression tree (BRT) to measured well data, predicts sand body thickness on a target grid, applies geological channel constraints and exports two Petrel scattered-data files. This workflow does not include virtual sample augmentation or independent validation and therefore does not reproduce the complete experimental protocol of the paper.

The verified Python interpreter is `D:\Users\users\miniconda3\envs\DP-learn\python.exe`. Package dependencies are listed in `requirements.txt`. Run the following command from the project directory in PowerShell:

```powershell
& 'D:\Users\users\miniconda3\envs\DP-learn\python.exe' scripts/predict.py
```

The workflow uses the following inputs:

- `data/integrated_raw.csv`: measured well coordinates, seismic attributes and observed sand body thickness.
- `data/seismic_grid.csv`: seismic attributes converted from the original Petrel exports. This project-relative path is the default input; an alternative file can be supplied using `--attributes PATH`.
- `data/prediction_grid_template.txt`: target coordinates and grid indices. Thickness values in this template are ignored.
- `data/gis/research.gpkg`: channel geometries; the layer name is specified in `configs/config.toml`.

The model uses total energy, average energy, minimum amplitude, RMS amplitude and amplitude standard deviation. Seismic CSV coordinates must be named `X` and `Y`. All spatial inputs must use a consistent coordinate reference system with coordinates expressed in metres. BRT hyperparameters are specified in the `[brt]` section of `configs/config.toml`.

Existing finite attribute values, including zeros, are retained at coincident locations. Missing target attributes are estimated separately using inverse-distance-squared weighting of the eight nearest valid observations. The workflow reports interpolation counts and maximum nearest-neighbour distances. All 38,609 template points are retained; some locations in the current dataset require estimates from observations approximately 2 km away.

The following files are written to `outputs`, replacing existing files with the same names:

- `coarse_grid_sand_thickness_scattered_data`: unconstrained BRT predictions.
- `scattered_sand_thickness_channel_constrained`: predictions after channel soft constraints.

Both files retain the Petrel scattered-data header and five data fields: `x`, `y`, `z`, `column` and `row`, where `z` denotes thickness in metres. The generated files have been checked for matching coordinates and grid indices, unique grid indices, finite values and non-negative thicknesses. These checks establish output integrity rather than predictive accuracy.

## Visualization

```powershell
& 'D:\Users\users\miniconda3\envs\DP-learn\python.exe' scripts/visualize_results.py
```

The script exports a side-by-side comparison to `figures/prediction_comparison.png`. Add `--show` to open the figure window. Both panels use a common colour scale of 4–18 m. Values below 4 m are displayed as zero in white, and values above 18 m are capped at 18 m. Grey indicates locations absent from the target grid. Axis coordinates are expressed in kilometres. These transformations affect visualization only; the prediction files remain unchanged.

## Petrel conversion

Existing seismic CSV data can be used directly. To regenerate a CSV from the original attribute exports:

```powershell
& 'D:\Users\users\miniconda3\envs\DP-learn\python.exe' scripts/petrel_to_csv.py '<Petrel attribute directory>' 'data\seismic_grid.csv'
```

Supply the resulting file using `scripts/predict.py --attributes 'data\seismic_grid.csv'`. The conversion step was not rerun during verification of the current prediction outputs.

## Project structure

```text
sand body prediction/
├── sandbody/                    # Main Python package
│   ├── models/
│   │   ├── train.py             # BRT fitting and evaluation
│   │   └── channel.py           # Channel features and geological constraints
│   ├── core/
│   │   ├── config.py            # Configuration loading and project paths
│   │   ├── predict.py           # Compact prediction workflow
│   │   ├── metrics.py           # Regression metrics
│   │   ├── evaluate.py          # Predictive evaluation
│   │   ├── structure.py         # Structural evaluation
│   │   ├── ablation.py          # Cross-validation experiments
│   │   ├── uncertainty.py       # Uncertainty statistics
│   │   ├── reproduce.py         # Raw-well-data trial
│   │   ├── sample_statistics.py # Sample statistics
│   │   ├── plotting.py          # Shared plotting functions
│   │   ├── plot_map.py          # Map generation
│   │   ├── plot_validation.py   # Validation plots
│   │   └── visualize_results.py # Comparison of prediction maps
│   ├── data/
│   │   ├── dataset.py           # CSV loading
│   │   ├── sampling.py          # Sample preparation and virtual samples
│   │   ├── features.py          # Feature ranking
│   │   ├── petrel.py            # Configured Petrel conversion
│   │   └── petrel_to_csv.py     # Standalone Petrel converter
│   ├── main.py                 # Task dispatcher
│   └── __main__.py             # python -m sandbody <task>
├── configs/
│   └── config.toml
├── notebooks/                  # Reserved for inference notebooks
├── scripts/
│   ├── main.py                 # Configured task entry point
│   ├── predict.py              # Compact inference entry point
│   ├── visualize_results.py    # Comparison plot entry point
│   └── petrel_to_csv.py         # Conversion entry point
├── checkpoints/                # Model files (gitignored)
├── data/                       # Input data (gitignored)
├── outputs/                    # Workflow outputs (gitignored)
├── figures/                    # Exported figures
└── requirements.txt
```

The organization follows the package/configs/notebooks/scripts/checkpoints layout of DiffSim. This project uses BRT and geological constraints; model code is in `sandbody/models`. Checkpoints and notebooks are reserved directories; current training does not save serialized models.

Run from the project directory:

```powershell
python scripts/predict.py
python scripts/visualize_results.py
python scripts/main.py train
# Equivalent configured task entry point:
python -m sandbody train
```

The previous root-level commands now live under `scripts/`. Script entry points also work when invoked by absolute path from another directory. Relative paths in `configs/config.toml` resolve against the project root; explicitly supplied CLI paths (for example `--attributes`) resolve against the current working directory. Python 3.11 or newer is required for `tomllib`.

Tasks dispatched through `scripts/main.py` require their respective configured input and intermediate files. They are separate from the compact workflow verified above.

## Reorganization changes

- Moved 21 root-level modules into the `sandbody` package, grouped into `models`, `core` and `data`.
- Moved configuration to `configs/config.toml` and updated all internal imports.
- Added four runnable entry points under `scripts/` and the `python -m sandbody` task dispatcher.
- Resolved configured relative paths against the project directory and ensured prediction output directories are created automatically.
- Reserved `notebooks/` and `checkpoints/`; checkpoint files are ignored by Git.
- Scoped the input-data ignore rule to `/data/` so `sandbody/data/` source code is versioned.
- Validation: syntax compilation, all package imports, configuration loading for 13 tasks, four CLI help checks and invocation from another working directory passed. Training and prediction were not rerun for this reorganization.
