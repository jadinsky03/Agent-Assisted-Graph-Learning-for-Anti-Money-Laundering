# Data Directory

This directory contains datasets and model artifacts for the AML ML/DL foundational layer.

## Structure

```
data/
├── datasets/
│   ├── amlworld/          # AMLWorld dataset
│   │   ├── raw/           # Original downloaded files
│   │   └── processed/     # Preprocessed/feature-engineered data
│   ├── synthaml/          # SynthAML dataset
│   │   ├── raw/
│   │   └── processed/
│   ├── amlsim/            # AMLsim dataset
│   │   ├── raw/
│   │   └── processed/
│   └── saml-d/            # SAML-D dataset
│       ├── raw/
│       └── processed/
├── models/
│   ├── checkpoints/       # Training checkpoints
│   └── exported/          # Production-ready models
└── experiments/           # Experiment logs, metrics, configs
```

## Datasets

| Dataset  | Description | Source |
|----------|-------------|--------|
| AMLWorld | Large-scale synthetic AML benchmark | [GitHub](https://github.com/IBM/AMLworld) |
| AMLsim   | Multi-agent AML simulator | [GitHub](https://github.com/IBM/AMLSim) |
| SAML-D   | Synthetic AML detection dataset | Academic / Kaggle |
| SynthAML | Synthetic AML transaction data | Kaggle |

## Usage

1. Download raw data into `datasets/<name>/raw/`
2. Run preprocessing scripts to generate `datasets/<name>/processed/`
3. Training scripts will save checkpoints to `models/checkpoints/`
4. Export final models to `models/exported/`

## Notes

- All data files are excluded from version control (only `.gitkeep` files are tracked)
- For large datasets, consider using symlinks to external storage
