from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch


STATE_IDS = (1, 2)

@dataclass(frozen=True)
class MSRDataS2:
    x_by_modality: Dict[str, torch.Tensor]
    masks_by_state: Dict[int, torch.Tensor]
    paths: Dict[str, Path]
    n_subjects: int
    feature_dims: Dict[str, int]


def resolve_one_file(
    directory: Path,
    patterns: list[str],
    label: str,
    explicit_path: Optional[str | Path] = None,
) -> Path:
    if explicit_path is not None:
        path = Path(explicit_path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"{label} path does not exist: {path}")
        return path

    hits: list[Path] = []
    for pattern in patterns:
        hits.extend(sorted(directory.glob(pattern)))

    hits = list(dict.fromkeys(hits))

    if len(hits) == 0:
        raise FileNotFoundError(
            f"Could not find {label} in {directory} using patterns: {patterns}"
        )

    if len(hits) > 1:
        print(f"[data] Multiple candidates for {label}; using first:")
        for h in hits[:8]:
            print("  ", h)

    return hits[0]


def _as_2d_array(path: Path) -> np.ndarray:
    arr = np.load(path)
    arr = np.asarray(arr, dtype=np.float32)

    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array at {path}, got shape {arr.shape}")

    return arr


def load_feature_matrix(
    path: Path,
    *,
    expected_features: int,
    mask: Optional[np.ndarray] = None,
    fill_invalid_columns: bool = True,
) -> np.ndarray:
    arr = _as_2d_array(path)

    if arr.shape[0] == expected_features:
        x = arr.copy()
    elif arr.shape[1] == expected_features:
        x = arr.T.copy()
    else:
        raise ValueError(
            f"{path} does not contain expected feature dimension "
            f"{expected_features}. Got shape {arr.shape}."
        )

    if mask is None:
        if not np.all(np.isfinite(x)):
            raise ValueError(f"Non-finite values detected in {path}")
        return x.astype(np.float32, copy=False)

    mask = np.asarray(mask).astype(bool).reshape(-1)

    if x.shape[1] != mask.shape[0]:
        raise ValueError(
            f"Subject mismatch for {path}: "
            f"matrix has {x.shape[1]} subjects, mask has {mask.shape[0]}"
        )

    if mask.sum() < 2:
        raise ValueError(f"Mask for {path} has fewer than 2 valid subjects.")

    if not np.all(np.isfinite(x[:, mask])):
        raise ValueError(f"Valid columns contain NaN/Inf in {path}")

    if fill_invalid_columns and (~mask).any():
        x[:, ~mask] = 0.0

    return x.astype(np.float32, copy=False)


def load_mask(path: Path, *, n_subjects: int) -> np.ndarray:
    mask = np.load(path)
    mask = np.asarray(mask).reshape(-1).astype(bool)

    if mask.shape[0] != n_subjects:
        raise ValueError(
            f"Mask length mismatch at {path}: expected {n_subjects}, got {mask.shape[0]}"
        )

    if mask.sum() < 2:
        raise ValueError(f"Mask at {path} has fewer than 2 valid subjects.")

    return mask


def load_msr_s2_data(
    *,
    data_dir: str | Path,
    smri_path: Optional[str | Path] = None,
    dfnc_state1_path: Optional[str | Path] = None,
    dfnc_state2_path: Optional[str | Path] = None,
    mask_state1_path: Optional[str | Path] = None,
    mask_state2_path: Optional[str | Path] = None,
    device: str | torch.device = "cpu",
) -> MSRDataS2:
    data_dir = Path(data_dir).expanduser()

    if not data_dir.exists():
        raise FileNotFoundError(f"Model-ready data directory not found: {data_dir}")

    resolved: Dict[str, Path] = {}

    resolved["smri"] = resolve_one_file(
        data_dir,
        [
            "*X_smri*model_ready*.npy",
            "*X_smri*.npy",
            "*smri*features*.npy",
        ],
        "sMRI matrix",
        smri_path,
    )

    x_smri = load_feature_matrix(
        resolved["smri"],
        expected_features=66,
        mask=None,
    )

    n_subjects = int(x_smri.shape[1])

    explicit_masks = {
        1: mask_state1_path,
        2: mask_state2_path,
    }

    explicit_dfnc = {
        1: dfnc_state1_path,
        2: dfnc_state2_path,
    }

    for state in STATE_IDS:
        resolved[f"mask_state{state}"] = resolve_one_file(
            data_dir,
            [
                f"*mask_state{state}*model_ready*.npy",
                f"*mask_state{state}*.npy",
                f"*state{state}*mask*.npy",
            ],
            f"State {state} mask",
            explicit_masks[state],
        )

    masks_np = {
        state: load_mask(resolved[f"mask_state{state}"], n_subjects=n_subjects)
        for state in STATE_IDS
    }

    for state in STATE_IDS:
        resolved[f"dfnc_state{state}"] = resolve_one_file(
            data_dir,
            [
                f"*X_dfnc_state{state}*model_ready*.npy",
                f"*X_dfnc_state{state}*.npy",
                f"*dfnc*state{state}*.npy",
            ],
            f"dFNC State {state} matrix",
            explicit_dfnc[state],
        )

    x_np: Dict[str, np.ndarray] = {"smri": x_smri}

    for state in STATE_IDS:
        x_np[f"dfnc_state{state}"] = load_feature_matrix(
            resolved[f"dfnc_state{state}"],
            expected_features=1378,
            mask=masks_np[state],
            fill_invalid_columns=True,
        )

    subject_counts = {name: int(x.shape[1]) for name, x in x_np.items()}
    if len(set(subject_counts.values())) != 1:
        raise ValueError(f"Subject counts do not match: {subject_counts}")

    x_by_modality = {
        name: torch.as_tensor(x, dtype=torch.float32, device=device)
        for name, x in x_np.items()
    }

    masks_by_state = {
        state: torch.as_tensor(masks_np[state], dtype=torch.bool, device=device)
        for state in STATE_IDS
    }

    feature_dims = {name: int(x.shape[0]) for name, x in x_np.items()}

    print("\nLoaded 2-state model-ready MSR data:")
    for name, x in x_by_modality.items():
        print(f"  {name}: {tuple(x.shape)}")

    print("\nState masks:")
    for state, mask in masks_by_state.items():
        print(
            f"  State {state}: valid={int(mask.sum().item())}, "
            f"missing={int((~mask).sum().item())}"
        )

    print("\nResolved paths:")
    for name, path in resolved.items():
        print(f"  {name}: {path}")

    return MSRDataS2(
        x_by_modality=x_by_modality,
        masks_by_state=masks_by_state,
        paths=resolved,
        n_subjects=n_subjects,
        feature_dims=feature_dims,
    )