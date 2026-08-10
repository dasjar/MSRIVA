from __future__ import annotations

from typing import Dict

import numpy as np
import torch


def _pearson_abs(
    a: torch.Tensor,
    b: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    a = a.flatten()
    b = b.flatten()

    if a.numel() != b.numel():
        raise ValueError("Pearson inputs must have the same length.")

    if a.numel() < 2:
        return a.new_tensor(float("nan"))

    a = a - a.mean()
    b = b - b.mean()

    denom = torch.linalg.norm(a) * torch.linalg.norm(b)
    denom = denom.clamp_min(eps)

    return torch.abs(torch.dot(a, b) / denom)


def _select_masked(
    y_a: torch.Tensor,
    y_b: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if y_a.shape != y_b.shape:
        raise ValueError(f"Source shape mismatch: {tuple(y_a.shape)} vs {tuple(y_b.shape)}")

    mask = mask.to(device=y_a.device, dtype=torch.bool).flatten()

    if mask.numel() != y_a.shape[1]:
        raise ValueError(f"Mask length {mask.numel()} does not match subjects {y_a.shape[1]}")

    if int(mask.sum().item()) < 2:
        raise ValueError("Need at least two valid subjects for masked metrics.")

    ya = y_a[:, mask]
    yb = y_b[:, mask]

    if not torch.isfinite(ya).all():
        raise ValueError("Non-finite values found in masked y_a.")
    if not torch.isfinite(yb).all():
        raise ValueError("Non-finite values found in masked y_b.")

    return ya, yb


def within_scv_corr_abs_mean_masked(
    y_a: torch.Tensor,
    y_b: torch.Tensor,
    mask: torch.Tensor,
) -> float:
    ya, yb = _select_masked(y_a, y_b, mask)

    values = [_pearson_abs(ya[k], yb[k]) for k in range(int(ya.shape[0]))]

    return float(torch.stack(values).mean().detach().cpu())


def cross_scv_corr_abs_mean_masked(
    y_a: torch.Tensor,
    y_b: torch.Tensor,
    mask: torch.Tensor,
) -> float:
    ya, yb = _select_masked(y_a, y_b, mask)

    k_total = int(ya.shape[0])

    if k_total < 2:
        return 0.0

    values = []

    for k in range(k_total):
        for ell in range(k_total):
            if k == ell:
                continue
            values.append(_pearson_abs(ya[k], yb[ell]))

    return float(torch.stack(values).mean().detach().cpu())


def shuffled_within_corr_abs_mean_masked(
    y_a: torch.Tensor,
    y_b: torch.Tensor,
    mask: torch.Tensor,
    *,
    repeats: int,
    seed: int,
) -> float:
    if repeats <= 0:
        return float("nan")

    ya, yb = _select_masked(y_a, y_b, mask)

    ya_cpu = ya.detach().cpu()
    yb_cpu = yb.detach().cpu()

    rng = np.random.default_rng(seed)
    values = []

    for _ in range(repeats):
        perm = torch.as_tensor(
            rng.permutation(yb_cpu.shape[1]),
            dtype=torch.long,
        )

        yb_perm = yb_cpu.index_select(dim=1, index=perm)

        values.append(
            within_scv_corr_abs_mean_masked(
                ya_cpu,
                yb_perm,
                torch.ones(ya_cpu.shape[1], dtype=torch.bool),
            )
        )

    return float(np.mean(values))


def pairwise_corr_summary_masked(
    sources: Dict[str, torch.Tensor],
    modality_a: str,
    modality_b: str,
    mask: torch.Tensor,
    prefix: str,
    *,
    shuffle_repeats: int = 0,
    shuffle_seed: int = 42,
) -> Dict[str, float]:
    y_a = sources[modality_a]
    y_b = sources[modality_b]

    within = within_scv_corr_abs_mean_masked(y_a, y_b, mask)
    cross = cross_scv_corr_abs_mean_masked(y_a, y_b, mask)
    contrast = within - cross

    shuffled = shuffled_within_corr_abs_mean_masked(
        y_a,
        y_b,
        mask,
        repeats=shuffle_repeats,
        seed=shuffle_seed,
    )

    adjusted = within - shuffled if np.isfinite(shuffled) else float("nan")

    return {
        f"{prefix}_{modality_a}_{modality_b}_within_scv_corr_abs_mean": within,
        f"{prefix}_{modality_a}_{modality_b}_cross_scv_corr_abs_mean": cross,
        f"{prefix}_{modality_a}_{modality_b}_corr_contrast": contrast,
        f"{prefix}_{modality_a}_{modality_b}_shuffled_within_corr_abs_mean": shuffled,
        f"{prefix}_{modality_a}_{modality_b}_shuffle_adjusted_within_corr": adjusted,
    }


def _row_cosine_abs_mean(
    w_a: torch.Tensor,
    w_b: torch.Tensor,
    eps: float = 1e-8,
) -> float:
    if w_a.shape != w_b.shape:
        raise ValueError(f"W shape mismatch: {tuple(w_a.shape)} vs {tuple(w_b.shape)}")

    a = w_a / torch.linalg.norm(w_a, dim=1, keepdim=True).clamp_min(eps)
    b = w_b / torch.linalg.norm(w_b, dim=1, keepdim=True).clamp_min(eps)

    return float(torch.abs((a * b).sum(dim=1)).mean().detach().cpu())


def state_aware_corr_summary_masked(
    sources: Dict[str, torch.Tensor],
    masks_by_state: Dict[int, torch.Tensor],
    prefix: str,
    *,
    effective_wg_by_state: Dict[int, torch.Tensor] | None = None,
    shuffle_repeats: int = 0,
    shuffle_seed: int = 42,
) -> Dict[str, float]:
    out: Dict[str, float] = {}

    within_values = []
    cross_values = []
    contrast_values = []
    shuffled_values = []
    adjusted_values = []

    for state in [1, 2, 3]:
        modality_a = f"smri_state{state}"
        modality_b = f"dfnc_state{state}"

        state_prefix = f"{prefix}_state{state}"

        state_metrics = pairwise_corr_summary_masked(
            sources=sources,
            modality_a=modality_a,
            modality_b=modality_b,
            mask=masks_by_state[state],
            prefix=state_prefix,
            shuffle_repeats=shuffle_repeats,
            shuffle_seed=shuffle_seed + 31 * state,
        )

        out.update(state_metrics)

        within = state_metrics[
            f"{state_prefix}_{modality_a}_{modality_b}_within_scv_corr_abs_mean"
        ]
        cross = state_metrics[
            f"{state_prefix}_{modality_a}_{modality_b}_cross_scv_corr_abs_mean"
        ]
        contrast = state_metrics[
            f"{state_prefix}_{modality_a}_{modality_b}_corr_contrast"
        ]
        shuffled = state_metrics[
            f"{state_prefix}_{modality_a}_{modality_b}_shuffled_within_corr_abs_mean"
        ]
        adjusted = state_metrics[
            f"{state_prefix}_{modality_a}_{modality_b}_shuffle_adjusted_within_corr"
        ]

        within_values.append(within)
        cross_values.append(cross)
        contrast_values.append(contrast)

        if np.isfinite(shuffled):
            shuffled_values.append(shuffled)

        if np.isfinite(adjusted):
            adjusted_values.append(adjusted)

    out[f"{prefix}_mean_within_scv_corr_abs_mean"] = float(np.mean(within_values))
    out[f"{prefix}_mean_cross_scv_corr_abs_mean"] = float(np.mean(cross_values))
    out[f"{prefix}_mean_corr_contrast"] = float(np.mean(contrast_values))

    out[f"{prefix}_mean_shuffled_within_corr_abs_mean"] = (
        float(np.mean(shuffled_values)) if len(shuffled_values) > 0 else float("nan")
    )

    out[f"{prefix}_mean_shuffle_adjusted_within_corr"] = (
        float(np.mean(adjusted_values)) if len(adjusted_values) > 0 else float("nan")
    )

    if effective_wg_by_state is not None:
        out[f"{prefix}_smri_row_cosine_12_abs_mean"] = _row_cosine_abs_mean(
            effective_wg_by_state[1],
            effective_wg_by_state[2],
        )
        out[f"{prefix}_smri_row_cosine_13_abs_mean"] = _row_cosine_abs_mean(
            effective_wg_by_state[1],
            effective_wg_by_state[3],
        )
        out[f"{prefix}_smri_row_cosine_23_abs_mean"] = _row_cosine_abs_mean(
            effective_wg_by_state[2],
            effective_wg_by_state[3],
        )
        out[f"{prefix}_smri_row_cosine_mean_abs_mean"] = float(
            np.mean(
                [
                    out[f"{prefix}_smri_row_cosine_12_abs_mean"],
                    out[f"{prefix}_smri_row_cosine_13_abs_mean"],
                    out[f"{prefix}_smri_row_cosine_23_abs_mean"],
                ]
            )
        )

    return out