from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
from torch import nn

from .kotz import KotzParams, masked_pairwise_iva_nll, rectangular_log_volume
from .metrics_msr import state_aware_corr_summary_masked_s2


STATE_IDS = (1, 2)
STRUCTURAL_MODES = ("independent", "soft", "hard")


@dataclass
class MSRIVAS2Result:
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


def _orthonormal_init(
    k: int,
    n_features: int,
    *,
    dtype: torch.dtype,
    device: str | torch.device,
) -> torch.Tensor:
    init = torch.randn(k, n_features, dtype=dtype, device=device)
    q, _ = torch.linalg.qr(init.T, mode="reduced")
    return q.T.contiguous()


class MaskedStructuralResidualIVAS2Model(nn.Module):
    """
    Two-state masked IVA model with three structural modes.

    structural_mode="independent":
        alpha0 ablation. Uses independent Wg_state1 and Wg_state2.
        No shared structural prototype and no residual penalty.

    structural_mode="soft":
        Proposed MSR-IVA. Uses Wg_state_r = Wg0 + Delta_state_r.
        A residual penalty controls the magnitude of Delta_state_r.

    structural_mode="hard":
        Hard shared ablation. Uses the same Wg0 for State 1 and State 2.
    """

    def __init__(
        self,
        feature_dims: Dict[str, int],
        k: int,
        *,
        structural_mode: str = "soft",
        hard_shared: Optional[bool] = None,
        normalize_effective_structural: bool = True,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()

        required = ["smri", "dfnc_state1", "dfnc_state2"]
        missing = [name for name in required if name not in feature_dims]

        if missing:
            raise ValueError(f"Missing feature dimensions: {missing}")

        if hard_shared is not None:
            structural_mode = "hard" if hard_shared else structural_mode

        if structural_mode not in STRUCTURAL_MODES:
            raise ValueError(
                f"Unknown structural_mode={structural_mode}. "
                f"Expected one of {STRUCTURAL_MODES}."
            )

        self.k = int(k)

        if self.k <= 0:
            raise ValueError("k must be positive.")

        self.structural_mode = structural_mode
        self.hard_shared = structural_mode == "hard"
        self.normalize_effective_structural = bool(normalize_effective_structural)

        self.Dg = int(feature_dims["smri"])

        if self.k > self.Dg:
            raise ValueError(
                f"k={self.k} cannot exceed sMRI feature dimension {self.Dg}."
            )

        # Independent structural branches for the alpha0 ablation.
        self.Wg = nn.ParameterDict()

        if self.structural_mode == "independent":
            for state in STATE_IDS:
                self.Wg[f"state{state}"] = nn.Parameter(
                    _orthonormal_init(
                        self.k,
                        self.Dg,
                        dtype=dtype,
                        device=device,
                    )
                )

            # Empty placeholders so downstream code can safely check attributes.
            self.Wg0 = None
            self.Delta = nn.ParameterDict()

        # Shared prototype for soft and hard structural models.
        else:
            self.Wg0 = nn.Parameter(
                _orthonormal_init(
                    self.k,
                    self.Dg,
                    dtype=dtype,
                    device=device,
                )
            )

            self.Delta = nn.ParameterDict()

            if self.structural_mode == "soft":
                for state in STATE_IDS:
                    self.Delta[f"state{state}"] = nn.Parameter(
                        torch.zeros(
                            self.k,
                            self.Dg,
                            dtype=dtype,
                            device=device,
                        )
                    )

        # State-specific dFNC unmixing matrices are always separate.
        self.Wf = nn.ParameterDict()

        for state in STATE_IDS:
            name = f"dfnc_state{state}"
            df = int(feature_dims[name])

            if self.k > df:
                raise ValueError(
                    f"k={self.k} cannot exceed dFNC State {state} feature dimension {df}."
                )

            self.Wf[f"state{state}"] = nn.Parameter(
                _orthonormal_init(
                    self.k,
                    df,
                    dtype=dtype,
                    device=device,
                )
            )

    def effective_wg(
        self,
        state: int,
    ) -> torch.Tensor:
        if state not in STATE_IDS:
            raise ValueError(f"Unknown state={state}. Expected one of {STATE_IDS}.")

        if self.structural_mode == "independent":
            w = self.Wg[f"state{state}"]

        elif self.structural_mode == "hard":
            if self.Wg0 is None:
                raise RuntimeError("Wg0 is missing for hard structural mode.")
            w = self.Wg0

        elif self.structural_mode == "soft":
            if self.Wg0 is None:
                raise RuntimeError("Wg0 is missing for soft structural mode.")
            w = self.Wg0 + self.Delta[f"state{state}"]

        else:
            raise RuntimeError(f"Unsupported structural mode: {self.structural_mode}")

        if self.normalize_effective_structural:
            return row_normalize_matrix(w)

        return w

    def effective_wg_by_state(self) -> Dict[int, torch.Tensor]:
        return {state: self.effective_wg(state) for state in STATE_IDS}

    def forward_sources(
        self,
        x_by_modality: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        if "smri" not in x_by_modality:
            raise KeyError("Missing sMRI input.")

        out: Dict[str, torch.Tensor] = {}

        for state in STATE_IDS:
            dfnc_name = f"dfnc_state{state}"

            if dfnc_name not in x_by_modality:
                raise KeyError(f"Missing input {dfnc_name}.")

            wg = self.effective_wg(state)
            wf = self.Wf[f"state{state}"]

            out[f"smri_state{state}"] = wg @ x_by_modality["smri"]
            out[f"dfnc_state{state}"] = wf @ x_by_modality[dfnc_name]

        return out

    def residual_penalty(self) -> torch.Tensor:
        """
        Row-level residual penalty for the proposed soft model.

        Option B:
            penalty = mean_r [ ||Delta_r||_F^2 / K ]

        This is much stronger than dividing by K * Dg and makes alpha values
        such as 1, 5, 10, 25, ... visibly affect training.
        """
        if self.structural_mode != "soft":
            ref = next(self.parameters())
            return ref.new_tensor(0.0)

        vals = []

        for state in STATE_IDS:
            delta = self.Delta[f"state{state}"]
            val = torch.sum(delta ** 2) / float(self.k)
            vals.append(val)

        return torch.stack(vals).mean()

    @torch.no_grad()
    def normalize_w_rows_(
        self,
        eps: float = 1e-8,
    ) -> None:
        if self.structural_mode == "independent":
            for state in STATE_IDS:
                key = f"state{state}"
                self.Wg[key].data.copy_(row_normalize_matrix(self.Wg[key].data, eps=eps))
        else:
            if self.Wg0 is not None:
                self.Wg0.data.copy_(row_normalize_matrix(self.Wg0.data, eps=eps))

        for state in STATE_IDS:
            key = f"state{state}"
            self.Wf[key].data.copy_(row_normalize_matrix(self.Wf[key].data, eps=eps))


def msr_s2_iva_loss(
    model: MaskedStructuralResidualIVAS2Model,
    x_by_modality: Dict[str, torch.Tensor],
    masks_by_state: Dict[int, torch.Tensor],
    kotz_params: KotzParams,
    *,
    alpha_struct: float = 0.0,
    rho_g: float = 1.0,
    rho_f: float = 1.0,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    if alpha_struct < 0:
        raise ValueError("alpha_struct must be non-negative.")

    sources = model.forward_sources(x_by_modality)

    state_losses = []
    state_nll_means = []
    state_nll_sums = []
    state_logvols = []

    k_float = float(model.k)

    for state in STATE_IDS:
        modality_a = f"smri_state{state}"
        modality_b = f"dfnc_state{state}"

        nll_sum, nll_mean = masked_pairwise_iva_nll(
            sources=sources,
            modality_a=modality_a,
            modality_b=modality_b,
            mask=masks_by_state[state],
            params=kotz_params,
        )

        wg = model.effective_wg(state)
        wf = model.Wf[f"state{state}"]

        logvol_g = rectangular_log_volume(wg)
        logvol_f = rectangular_log_volume(wf)

        logvol_per_component = (rho_g * logvol_g + rho_f * logvol_f) / k_float

        state_loss = nll_mean - logvol_per_component

        state_losses.append(state_loss)
        state_nll_means.append(nll_mean)
        state_nll_sums.append(nll_sum)
        state_logvols.append(logvol_g + logvol_f)

    iva_loss = torch.stack(state_losses).mean()

    residual_penalty = model.residual_penalty()
    weighted_residual_penalty = alpha_struct * residual_penalty

    total_loss = iva_loss + weighted_residual_penalty

    parts: Dict[str, torch.Tensor] = {
        "total_loss": total_loss.detach(),
        "iva_loss": iva_loss.detach(),
        "residual_penalty": residual_penalty.detach(),
        "weighted_residual_penalty": weighted_residual_penalty.detach(),
        "mean_state_nll": torch.stack(state_nll_means).mean().detach(),
        "mean_state_log_volume": torch.stack(state_logvols).mean().detach(),
    }

    for idx, state in enumerate(STATE_IDS):
        parts[f"state{state}_loss"] = state_losses[idx].detach()
        parts[f"state{state}_nll_sum"] = state_nll_sums[idx].detach()
        parts[f"state{state}_nll_mean"] = state_nll_means[idx].detach()
        parts[f"state{state}_log_volume"] = state_logvols[idx].detach()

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


def train_msr_s2_iva(
    model: MaskedStructuralResidualIVAS2Model,
    x_by_modality: Dict[str, torch.Tensor],
    masks_by_state: Dict[int, torch.Tensor],
    *,
    kotz_params: KotzParams,
    alpha_struct: float = 0.0,
    rho_g: float = 1.0,
    rho_f: float = 1.0,
    epochs: int = 500,
    lr: float = 1e-4,
    grad_clip: Optional[float] = 10.0,
    patience: Optional[int] = 50,
    log_every: int = 25,
    eval_every: int = 1,
    normalize_rows: bool = True,
) -> MSRIVAS2Result:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    if normalize_rows:
        model.normalize_w_rows_()

    best_state = _copy_state_dict(model)
    best_epoch = 0
    best_score = float("inf")
    epochs_without_improvement = 0
    history: List[Dict[str, float]] = []

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        loss, train_parts = msr_s2_iva_loss(
            model=model,
            x_by_modality=x_by_modality,
            masks_by_state=masks_by_state,
            kotz_params=kotz_params,
            alpha_struct=alpha_struct,
            rho_g=rho_g,
            rho_f=rho_f,
        )

        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite MSR-S2 loss at epoch {epoch}")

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
                eval_loss, eval_parts = msr_s2_iva_loss(
                    model=model,
                    x_by_modality=x_by_modality,
                    masks_by_state=masks_by_state,
                    kotz_params=kotz_params,
                    alpha_struct=alpha_struct,
                    rho_g=rho_g,
                    rho_f=rho_f,
                )

                sources = model.forward_sources(x_by_modality)

                metrics = state_aware_corr_summary_masked_s2(
                    sources=sources,
                    masks_by_state=masks_by_state,
                    prefix="full",
                    effective_wg_by_state=model.effective_wg_by_state(),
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
                "alpha_struct": float(alpha_struct),
                "structural_mode": model.structural_mode,
                "total_loss": float(score),
                "iva_loss": float(parts["iva_loss"].detach().cpu()),
                "residual_penalty": float(parts["residual_penalty"].detach().cpu()),
                "weighted_residual_penalty": float(
                    parts["weighted_residual_penalty"].detach().cpu()
                ),
                "mean_state_nll": float(parts["mean_state_nll"].detach().cpu()),
                "mean_state_log_volume": float(
                    parts["mean_state_log_volume"].detach().cpu()
                ),
                "state1_nll_mean": float(parts["state1_nll_mean"].detach().cpu()),
                "state2_nll_mean": float(parts["state2_nll_mean"].detach().cpu()),
                "elapsed_seconds": float(time.time() - start_time),
            }

            record.update(metrics)
            history.append(record)

            print(
                f"epoch={epoch:05d} "
                f"mode={model.structural_mode} "
                f"alpha={alpha_struct:.6f} "
                f"loss={record['total_loss']:.6f} "
                f"iva={record['iva_loss']:.6f} "
                f"res={record['residual_penalty']:.6f} "
                f"weighted_res={record['weighted_residual_penalty']:.6f} "
                f"within={record.get('full_mean_within_scv_corr_abs_mean', float('nan')):.6f} "
                f"cross={record.get('full_mean_cross_scv_corr_abs_mean', float('nan')):.6f} "
                f"contrast={record.get('full_mean_corr_contrast', float('nan')):.6f} "
                f"smri_cos={record.get('full_smri_row_cosine_12_abs_mean', float('nan')):.6f}"
            )

        if patience is not None and patience > 0:
            if epochs_without_improvement >= patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    device = next(model.parameters()).device
    model.load_state_dict(_to_device_state_dict(best_state, device))
    model.eval()

    with torch.no_grad():
        final_loss, final_parts = msr_s2_iva_loss(
            model=model,
            x_by_modality=x_by_modality,
            masks_by_state=masks_by_state,
            kotz_params=kotz_params,
            alpha_struct=alpha_struct,
            rho_g=rho_g,
            rho_f=rho_f,
        )

        sources = model.forward_sources(x_by_modality)

        final_metrics: Dict[str, float] = {
            "alpha_struct": float(alpha_struct),
            "structural_mode": model.structural_mode,
            "hard_shared": float(model.hard_shared),
            "best_epoch": float(best_epoch),
            "best_selection_score": float(best_score),
            "selection_metric": "loss",
            "final_total_loss": float(final_loss.detach().cpu()),
            "final_iva_loss": float(final_parts["iva_loss"].detach().cpu()),
            "final_residual_penalty": float(
                final_parts["residual_penalty"].detach().cpu()
            ),
            "final_weighted_residual_penalty": float(
                final_parts["weighted_residual_penalty"].detach().cpu()
            ),
            "final_mean_state_nll": float(final_parts["mean_state_nll"].detach().cpu()),
            "final_mean_state_log_volume": float(
                final_parts["mean_state_log_volume"].detach().cpu()
            ),
        }

        final_metrics.update(
            state_aware_corr_summary_masked_s2(
                sources=sources,
                masks_by_state=masks_by_state,
                prefix="full",
                effective_wg_by_state=model.effective_wg_by_state(),
            )
        )

    return MSRIVAS2Result(
        history=history,
        best_state_dict=best_state,
        best_epoch=best_epoch,
        best_score=best_score,
        final_metrics=final_metrics,
    )