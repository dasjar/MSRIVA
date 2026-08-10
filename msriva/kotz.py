from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch


@dataclass(frozen=True)
class KotzParams:
    beta: float = 0.5
    eta: float = 1.0
    lambda_: float = 1.0
    eps: float = 1e-6
    include_constants: bool = True


def _kotz_log_constant(
    d: int,
    params: KotzParams,
) -> float:
    beta = float(params.beta)
    eta = float(params.eta)
    lam = float(params.lambda_)

    if beta <= 0:
        raise ValueError("Kotz beta must be > 0.")
    if lam <= 0:
        raise ValueError("Kotz lambda must be > 0.")

    nu = (2.0 * eta + d - 2.0) / (2.0 * beta)

    if nu <= 0:
        raise ValueError("Kotz nu must be > 0.")

    return (
        math.log(beta)
        + nu * math.log(lam)
        + math.lgamma(d / 2.0)
        - (d / 2.0) * math.log(math.pi)
        - math.lgamma(nu)
    )


def scale_controlled_kotz_nll(
    y: torch.Tensor,
    params: KotzParams,
) -> torch.Tensor:
    """Scale-controlled Kotz negative log-likelihood for one SCV.

    y shape:
        [subjects, SCV_dimension]

    For this project, SCV_dimension is 2:
        [sMRI source, dFNC source]
    """
    if y.ndim != 2:
        raise ValueError(f"Expected y with shape [subjects, dims], got {tuple(y.shape)}")

    if not torch.isfinite(y).all():
        raise ValueError("Non-finite values found inside Kotz likelihood input.")

    eps = float(params.eps)
    n = int(y.shape[0])
    d = int(y.shape[1])

    if n < 2:
        raise ValueError("Need at least two subjects for Kotz likelihood.")

    y0 = y - y.mean(dim=0, keepdim=True)

    sigma = (y0.T @ y0) / max(n - 1, 1)
    sigma = 0.5 * (sigma + sigma.T)

    variances = torch.diagonal(sigma).clamp_min(eps)
    gamma = torch.diag(torch.rsqrt(variances))

    rmat = gamma @ sigma @ gamma
    rmat = 0.5 * (rmat + rmat.T)

    eye = torch.eye(d, dtype=y.dtype, device=y.device)
    rmat = rmat + eps * eye

    chol = torch.linalg.cholesky(rmat)
    logdet_r = 2.0 * torch.diagonal(chol).log().sum()

    solved = torch.cholesky_solve(y0.T, chol).T
    delta = (y0 * solved).sum(dim=1).clamp_min(eps)

    nll = 0.5 * logdet_r
    nll = nll - (params.eta - 1.0) * torch.log(delta).mean()
    nll = nll + params.lambda_ * torch.pow(delta, params.beta).mean()

    if params.include_constants:
        nll = nll - y.new_tensor(_kotz_log_constant(d=d, params=params))

    return nll


def masked_pairwise_iva_nll(
    sources: Dict[str, torch.Tensor],
    modality_a: str,
    modality_b: str,
    mask: torch.Tensor,
    params: KotzParams,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Masked IVA NLL over K two-dimensional SCVs.

    sources[modality_a] shape:
        [K, subjects]

    sources[modality_b] shape:
        [K, subjects]

    mask shape:
        [subjects]
    """
    if modality_a not in sources:
        raise KeyError(f"Missing source '{modality_a}'.")
    if modality_b not in sources:
        raise KeyError(f"Missing source '{modality_b}'.")

    y_a = sources[modality_a]
    y_b = sources[modality_b]

    if y_a.ndim != 2 or y_b.ndim != 2:
        raise ValueError("Expected source matrices with shape [K, subjects].")

    if y_a.shape != y_b.shape:
        raise ValueError(
            f"Source shape mismatch: {modality_a}={tuple(y_a.shape)}, "
            f"{modality_b}={tuple(y_b.shape)}"
        )

    mask = mask.to(device=y_a.device, dtype=torch.bool).flatten()

    if mask.numel() != y_a.shape[1]:
        raise ValueError(
            f"Mask length {mask.numel()} does not match subjects {y_a.shape[1]}."
        )

    if int(mask.sum().item()) < 2:
        raise ValueError("Masked pairwise IVA needs at least two valid subjects.")

    ya = y_a[:, mask]
    yb = y_b[:, mask]

    if not torch.isfinite(ya).all():
        raise ValueError(f"Non-finite valid source values in {modality_a}.")
    if not torch.isfinite(yb).all():
        raise ValueError(f"Non-finite valid source values in {modality_b}.")

    losses: List[torch.Tensor] = []

    for k in range(int(ya.shape[0])):
        z = torch.stack([ya[k], yb[k]], dim=1)
        losses.append(scale_controlled_kotz_nll(z, params))

    loss_vec = torch.stack(losses)

    return loss_vec.sum(), loss_vec.mean()


def rectangular_log_volume(
    w: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    singular_values = torch.linalg.svdvals(w)
    return torch.log(singular_values.clamp_min(eps)).sum()