# MSR-IVA

**Masked Structural Residual Independent Vector Analysis for State-Aware Fusion of Structural MRI and Dynamic Functional Network Connectivity**

Official implementation of **MSR-IVA**, a state-aware multimodal fusion method for jointly modeling structural MRI (sMRI) and dynamic functional network connectivity (dFNC).

MSR-IVA introduces soft structural sharing across dynamic states. A shared structural representation captures information common across states, while state-specific residuals allow controlled adaptation for each functional state. Subject-level state masks allow the model to account for states that are not expressed by all subjects.

## Method

The repository implements three structural configurations:

- **Soft sharing:** the proposed MSR-IVA model, where structural information is shared across states while allowing state-specific adaptation.
- **No sharing:** an ablation in which each state learns an independent structural representation.
- **Hard sharing:** an ablation in which all states use the same structural representation.

The current implementation uses two dFNC states and jointly optimizes the structural and functional representations using a masked IVA objective.

## Repository Structure

```text
MSRIVA/
├── msriva/
│   ├── __init__.py
│   ├── data.py
│   ├── kotz.py
│   ├── metrics_msr.py
│   ├── metrics_pairwise.py
│   ├── msr_iva.py
│   └── pairwise_iva.py
├── scripts/
│   ├── train_msriva.py
│   └── train_pairwise_iva.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Data

The neuroimaging data used in the associated study are not distributed with this repository.

Users must provide model-ready arrays containing:

```text
sMRI feature matrix
dFNC State 1 feature matrix
dFNC State 2 feature matrix
State 1 subject mask
State 2 subject mask
```

The study configuration uses:

```text
sMRI features:       66
dFNC State 1:      1378
dFNC State 2:      1378
model order K:       20
```

All modalities must use the same subject ordering.

A model-ready directory can follow this structure:

```text
model_ready/
├── X_smri.npy
├── X_dfnc_state1.npy
├── X_dfnc_state2.npy
├── mask_state1.npy
└── mask_state2.npy
```

Individual input files can also be supplied explicitly through the command-line arguments.

## Running MSR-IVA

Run all commands from the repository root.

### Soft structural sharing

```bash
PYTHONPATH=. python scripts/train_msriva.py \
    --case soft \
    --data_dir /path/to/model_ready \
    --out_dir outputs/msriva_soft \
    --k 20 \
    --alpha_struct 0.1 \
    --epochs 500 \
    --lr 1e-4 \
    --seed 42
```

### No-sharing ablation

```bash
PYTHONPATH=. python scripts/train_msriva.py \
    --case alpha0 \
    --data_dir /path/to/model_ready \
    --out_dir outputs/msriva_no_sharing \
    --k 20 \
    --epochs 500 \
    --lr 1e-4 \
    --seed 42
```

### Hard-sharing ablation

```bash
PYTHONPATH=. python scripts/train_msriva.py \
    --case hard \
    --data_dir /path/to/model_ready \
    --out_dir outputs/msriva_hard_sharing \
    --k 20 \
    --epochs 500 \
    --lr 1e-4 \
    --seed 42
```

## Pairwise IVA Baseline

State 1:

```bash
PYTHONPATH=. python scripts/train_pairwise_iva.py \
    --state 1 \
    --data_dir /path/to/model_ready \
    --out_dir outputs/pairwise_state1 \
    --k 20 \
    --epochs 500 \
    --lr 1e-4 \
    --seed 42
```

State 2:

```bash
PYTHONPATH=. python scripts/train_pairwise_iva.py \
    --state 2 \
    --data_dir /path/to/model_ready \
    --out_dir outputs/pairwise_state2 \
    --k 20 \
    --epochs 500 \
    --lr 1e-4 \
    --seed 42
```

## Important Arguments

```text
--case           soft, alpha0, or hard
--data_dir       directory containing model-ready arrays
--out_dir        output directory
--k              number of source component vectors
--alpha_struct   structural residual penalty for soft sharing
--epochs         maximum number of training epochs
--lr             Adam learning rate
--seed           random seed
--device         cpu, cuda, cuda:0, etc.
--patience       early-stopping patience
```

View all available options with:

```bash
PYTHONPATH=. python scripts/train_msriva.py --help
```

or:

```bash
PYTHONPATH=. python scripts/train_pairwise_iva.py --help
```

## Outputs

MSR-IVA runs save model parameters, source estimates, training history, and evaluation metrics. Depending on the selected configuration, outputs can include:

```text
checkpoint.pt
metrics.json
history.json
Wg0_shared_structural_prototype.npy
Delta_smri_state1.npy
Delta_smri_state2.npy
W_smri_state1_effective.npy
W_smri_state2_effective.npy
W_dfnc_state1.npy
W_dfnc_state2.npy
Y_smri_state1.npy
Y_smri_state2.npy
Y_dfnc_state1.npy
Y_dfnc_state2.npy
```

## Evaluation

The implementation reports:

- matched sMRI-dFNC source dependence;
- unmatched cross-component dependence;
- correlation contrast between matched and unmatched dependence;
- structural similarity between the effective State 1 and State 2 structural representations.

These metrics are used to assess whether multimodal coupling is strong for corresponding components while remaining selective across nonmatching components.

## Software

The implementation uses:

```text
Python
NumPy
PyTorch
```

## Data Availability

Participant-level neuroimaging data, identifiers, derived subject-level arrays, and trained checkpoints used in the study are not redistributed in this repository.

Users seeking to reproduce the experiments must obtain authorized access to the underlying neuroimaging data and generate the required model-ready features independently.

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{solomon2026msriva,
  title     = {MSR-IVA: Masked Structural Residual Independent Vector Analysis for State-Aware Fusion of Structural MRI and Dynamic Functional Network Connectivity},
  author    = {Solomon, Victor and Fu, Zening and Angryk, Rafal and Calhoun, Vince D. and Liu, Jingyu},
  booktitle = {IEEE International Workshop on Machine Learning for Signal Processing},
  year      = {2026}
}
```

## License

License information will be added with the public release.
