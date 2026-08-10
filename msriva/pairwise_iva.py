from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch
from torch import nn

from .kotz import KotzParams, masked_pairwise_iva_nll, rectangular_log_volume
from .metrics_pairwise import pairwise_corr_summary_masked


@dataclass
class PairwiseIVAResult:
    history: List[Dict[str, float]]
    best_state_dict: Dict[str, torch.Tensor]
    best_epoch: int
    best_score: float
    final_metrics: Dict[str, float]


def row_normalize_matrix(
    w: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    return w / torch.linalg.norm(w, dim=1, keepdim=True).clamp_min(eps)


class PairwiseIVAModel(nn.Module):
    def __init__(
        self,
        feature_dims: Dict[str, int],
        modalities: Sequence[str],
        k: int,
        *,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()

        self.modalities = list(modalities)

        if len(self.modalities) != 2:
            raise ValueError("Pairwise IVA requires exactly two modalities.")

        if "smri" not in self.modalities:
            raise ValueError("Pairwise IVA baseline must include 'smri'.")

        dfnc_modalities = [m for m in self.modalities if m.startswith("dfnc_state")]
        if len(dfnc_modalities) != 1:
            raise ValueError("Pairwise IVA must include exactly one dFNC state.")

        self.k = int(k)

        if self.k <= 0:
            raise ValueError("k must be positive.")

        self.W = nn.ParameterDict()

        for name in self.modalities:
            if name not in feature_dims:
                raise KeyError(f"Missing feature dimension for {name}.")

            n_features = int(feature_dims[name])

            if self.k > n_features:
                raise ValueError(
                    f"k={self.k} cannot exceed feature dimension "
                    f"{n_features} for modality {name}."
                )

            init = torch.randn(self.k, n_features, dtype=dtype, device=device)
            q, _ = torch.linalg.qr(init.T, mode="reduced")
            self.W[name] = nn.Parameter(q.T.contiguous())

    def forward_sources(
        self,
        x_by_modality: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        return {
            name: self.W[name] @ x_by_modality[name]
            for name in self.modalities
        }

    @torch.no_grad()
    def normalize_w_rows_(
        self,
        eps: float = 1e-8,
    ) -> None:
        for name in self.modalities:
            self.W[name].data.copy_(row_normalize_matrix(self.W[name].data, eps=eps))


def pairwise_iva_loss(
    model: PairwiseIVAModel,
    x_by_modality: Dict[str, torch.Tensor],
    mask: torch.Tensor,
    kotz_params: KotzParams,
    *,
    rho_volume: float = 1.0,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    sources = model.forward_sources(x_by_modality)

    modality_a, modality_b = model.modalities

    nll_sum, nll_mean = masked_pairwise_iva_nll(
        sources=sources,
        modality_a=modality_a,
        modality_b=modality_b,
        mask=mask,
        params=kotz_params,
    )

    log_volume = torch.stack(
        [rectangular_log_volume(model.W[name]) for name in model.modalities]
    ).sum()

    k = float(model.k)

    total_loss = nll_mean - rho_volume * (log_volume / k)

    parts = {
        "total_loss": total_loss.detach(),
        "source_nll_sum": nll_sum.detach(),
        "source_nll_mean": nll_mean.detach(),
        "log_volume": log_volume.detach(),
        "log_volume_per_component": (log_volume / k).detach(),
    }

    return total_loss, parts


def _copy_state_dict(
    model: nn.Module,
) -> Dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


def _to_device_state_dict(
    state_dict: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    return {key: value.to(device=device) for key, value in state_dict.items()}


def train_pairwise_iva(
    model: PairwiseIVAModel,
    x_by_modality: Dict[str, torch.Tensor],
    mask: torch.Tensor,
    *,
    kotz_params: KotzParams,
    rho_volume: float = 1.0,
    epochs: int = 500,
    lr: float = 1e-4,
    grad_clip: Optional[float] = 10.0,
    patience: Optional[int] = 50,
    log_every: int = 25,
    eval_every: int = 1,
    normalize_rows: bool = True,
    shuffle_repeats: int = 0,
    shuffle_seed: int = 42,
) -> PairwiseIVAResult:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    if normalize_rows:
        model.normalize_w_rows_()

    best_state = _copy_state_dict(model)
    best_epoch = 0
    best_score = float("inf")
    epochs_without_improvement = 0
    history: List[Dict[str, float]] = []

    modality_a, modality_b = model.modalities
    pathway_name = f"{modality_a}_{modality_b}"

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        loss, train_parts = pairwise_iva_loss(
            model=model,
            x_by_modality=x_by_modality,
            mask=mask,
            kotz_params=kotz_params,
            rho_volume=rho_volume,
        )

        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite pairwise loss at epoch {epoch}")

        loss.backward()

        if grad_clip is not None and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()

        if normalize_rows:
            model.normalize_w_rows_()

        do_eval = epoch == 1 or epoch % eval_every == 0 or epoch == epochs
        do_log = log_every > 0 and (epoch == 1 or epoch % log_every == 0 or epoch == epochs)

        if do_eval or do_log:
            model.eval()
            with torch.no_grad():
                eval_loss, eval_parts = pairwise_iva_loss(
                    model=model,
                    x_by_modality=x_by_modality,
                    mask=mask,
                    kotz_params=kotz_params,
                    rho_volume=rho_volume,
                )

                sources = model.forward_sources(x_by_modality)

                metrics = pairwise_corr_summary_masked(
                    sources=sources,
                    modality_a=modality_a,
                    modality_b=modality_b,
                    mask=mask,
                    prefix="full",
                    shuffle_repeats=0,
                    shuffle_seed=shuffle_seed,
                )

                score = float(eval_loss.detach().cpu())
                parts = eval_parts
        else:
            score = float(loss.detach().cpu())
            parts = train_parts
            metrics = {}

        if do_eval:
            if score < best_score:
                best_score = score
                best_epoch = epoch
                best_state = _copy_state_dict(model)
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

        if do_log:
            record: Dict[str, float] = {
                "epoch": float(epoch),
                "total_loss": float(score),
                "source_nll_mean": float(parts["source_nll_mean"].detach().cpu()),
                "log_volume": float(parts["log_volume"].detach().cpu()),
                "log_volume_per_component": float(
                    parts["log_volume_per_component"].detach().cpu()
                ),
                "elapsed_seconds": float(time.time() - start_time),
            }

            record.update(metrics)
            history.append(record)

            within_key = f"full_{modality_a}_{modality_b}_within_scv_corr_abs_mean"
            cross_key = f"full_{modality_a}_{modality_b}_cross_scv_corr_abs_mean"
            contrast_key = f"full_{modality_a}_{modality_b}_corr_contrast"

            print(
                f"epoch={epoch:05d} "
                f"pathway={pathway_name} "
                f"loss={record['total_loss']:.6f} "
                f"nll_mean={record['source_nll_mean']:.6f} "
                f"logvol_pc={record['log_volume_per_component']:.6f} "
                f"within={record.get(within_key, float('nan')):.6f} "
                f"cross={record.get(cross_key, float('nan')):.6f} "
                f"contrast={record.get(contrast_key, float('nan')):.6f}"
            )

        if patience is not None and patience > 0:
            if epochs_without_improvement >= patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    device = next(model.parameters()).device
    model.load_state_dict(_to_device_state_dict(best_state, device))
    model.eval()

    with torch.no_grad():
        final_loss, final_parts = pairwise_iva_loss(
            model=model,
            x_by_modality=x_by_modality,
            mask=mask,
            kotz_params=kotz_params,
            rho_volume=rho_volume,
        )

        sources = model.forward_sources(x_by_modality)

        final_metrics: Dict[str, float] = {
            "best_epoch": float(best_epoch),
            "best_selection_score": float(best_score),
            "selection_metric": "loss",
            "final_total_loss": float(final_loss.detach().cpu()),
            "final_source_nll_sum": float(final_parts["source_nll_sum"].detach().cpu()),
            "final_source_nll_mean": float(final_parts["source_nll_mean"].detach().cpu()),
            "final_log_volume": float(final_parts["log_volume"].detach().cpu()),
            "final_log_volume_per_component": float(
                final_parts["log_volume_per_component"].detach().cpu()
            ),
        }

        final_metrics.update(
            pairwise_corr_summary_masked(
                sources=sources,
                modality_a=modality_a,
                modality_b=modality_b,
                mask=mask,
                prefix="full",
                shuffle_repeats=shuffle_repeats,
                shuffle_seed=shuffle_seed,
            )
        )

    return PairwiseIVAResult(
        history=history,
        best_state_dict=best_state,
        best_epoch=best_epoch,
        best_score=best_score,
        final_metrics=final_metrics,
    )