from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from msriva.data import load_msr_s2_data
from msriva.kotz import KotzParams
from msriva.msr_iva import MaskedStructuralResidualIVAS2Model, train_msr_s2_iva


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train 2-state masked structural-residual IVA using State 1 and State 2 only."
    )

    parser.add_argument(
        "--case",
        choices=["alpha0", "soft", "hard"],
        required=True,
    )

    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="Directory containing the model-ready sMRI, dFNC, and state-mask arrays.",
    )
    parser.add_argument("--smri_path", type=str, default=None)
    parser.add_argument("--dfnc_state1_path", type=str, default=None)
    parser.add_argument("--dfnc_state2_path", type=str, default=None)
    parser.add_argument("--mask_state1_path", type=str, default=None)
    parser.add_argument("--mask_state2_path", type=str, default=None)

    parser.add_argument("--out_dir", type=str, required=True)

    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")

    parser.add_argument("--alpha_struct", type=float, default=0.1)

    parser.add_argument("--rho_g", type=float, default=1.0)
    parser.add_argument("--rho_f", type=float, default=1.0)

    parser.add_argument("--grad_clip", type=float, default=10.0)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--log_every", type=int, default=25)
    parser.add_argument("--eval_every", type=int, default=1)

    parser.add_argument("--kotz_beta", type=float, default=0.5)
    parser.add_argument("--kotz_eta", type=float, default=1.0)
    parser.add_argument("--kotz_lambda", type=float, default=1.0)
    parser.add_argument("--density_eps", type=float, default=1e-6)
    parser.add_argument("--no_constants", action="store_true")

    parser.add_argument("--no_row_normalize", action="store_true")

    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def write_json(path: Path, payload: dict) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def save_numpy_outputs(
    out_dir: Path,
    model: MaskedStructuralResidualIVAS2Model,
    x_by_modality: Dict[str, torch.Tensor],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        sources = model.forward_sources(x_by_modality)

    if model.structural_mode in {"soft", "hard"}:
        if model.Wg0 is not None:
            np.save(
                out_dir / "Wg0_shared_structural_prototype.npy",
                model.Wg0.detach().cpu().numpy(),
            )

    if model.structural_mode == "independent":
        for state in [1, 2]:
            np.save(
                out_dir / f"W_smri_state{state}_independent_raw.npy",
                model.Wg[f"state{state}"].detach().cpu().numpy(),
            )

    if model.structural_mode == "soft":
        for state in [1, 2]:
            np.save(
                out_dir / f"Delta_smri_state{state}.npy",
                model.Delta[f"state{state}"].detach().cpu().numpy(),
            )

    for state in [1, 2]:
        wg_eff = model.effective_wg(state)
        wf = model.Wf[f"state{state}"]

        np.save(
            out_dir / f"W_smri_state{state}_effective.npy",
            wg_eff.detach().cpu().numpy(),
        )

        np.save(
            out_dir / f"W_dfnc_state{state}.npy",
            wf.detach().cpu().numpy(),
        )

    for name, y in sources.items():
        np.save(out_dir / f"Y_{name}.npy", y.detach().cpu().numpy())


def main() -> None:
    args = parse_args()

    if args.k <= 0:
        raise ValueError("--k must be positive.")

    if args.epochs <= 0:
        raise ValueError("--epochs must be positive.")

    if args.lr <= 0:
        raise ValueError("--lr must be positive.")

    if args.alpha_struct < 0:
        raise ValueError("--alpha_struct must be non-negative.")

    set_seed(args.seed)

    if args.case == "alpha0":
        structural_mode = "independent"
        alpha_struct = 0.0

    elif args.case == "soft":
        structural_mode = "soft"
        alpha_struct = args.alpha_struct

        if alpha_struct <= 0:
            raise ValueError(
                "--case soft requires --alpha_struct > 0. "
                "Use --case alpha0 for the no-sharing ablation."
            )

    elif args.case == "hard":
        structural_mode = "hard"
        alpha_struct = 0.0

    else:
        raise ValueError(f"Unknown case: {args.case}")

    device = torch.device(args.device)

    data = load_msr_s2_data(
        data_dir=args.data_dir,
        smri_path=args.smri_path,
        dfnc_state1_path=args.dfnc_state1_path,
        dfnc_state2_path=args.dfnc_state2_path,
        mask_state1_path=args.mask_state1_path,
        mask_state2_path=args.mask_state2_path,
        device=device,
    )

    model = MaskedStructuralResidualIVAS2Model(
        feature_dims=data.feature_dims,
        k=args.k,
        structural_mode=structural_mode,
        normalize_effective_structural=True,
        device=device,
    )

    if not args.no_row_normalize:
        model.normalize_w_rows_()

    kotz_params = KotzParams(
        beta=args.kotz_beta,
        eta=args.kotz_eta,
        lambda_=args.kotz_lambda,
        eps=args.density_eps,
        include_constants=not args.no_constants,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    result = train_msr_s2_iva(
        model=model,
        x_by_modality=data.x_by_modality,
        masks_by_state=data.masks_by_state,
        kotz_params=kotz_params,
        alpha_struct=alpha_struct,
        rho_g=args.rho_g,
        rho_f=args.rho_f,
        epochs=args.epochs,
        lr=args.lr,
        grad_clip=args.grad_clip,
        patience=None if args.patience <= 0 else args.patience,
        log_every=args.log_every,
        eval_every=args.eval_every,
        normalize_rows=not args.no_row_normalize,
    )

    checkpoint = {
        "method": "Masked Structural-Residual IVA, 2-state setup",
        "case": args.case,
        "structural_mode": structural_mode,
        "states_used": [1, 2],
        "hard_shared": structural_mode == "hard",
        "alpha_struct": alpha_struct,
        "feature_dims": data.feature_dims,
        "n_subjects": data.n_subjects,
        "n_valid_state_subjects": {
            state: int(mask.sum().item())
            for state, mask in data.masks_by_state.items()
        },
        "k": args.k,
        "args": vars(args),
        "state_dict": result.best_state_dict,
        "metrics": result.final_metrics,
    }

    torch.save(checkpoint, out_dir / "checkpoint.pt")
    save_numpy_outputs(out_dir, model, data.x_by_modality)

    write_json(out_dir / "metrics.json", result.final_metrics)
    write_json(out_dir / "history.json", {"history": result.history})

    print("\nFinal metrics:")
    print(json.dumps(result.final_metrics, indent=2))

    print("\nSaved to:")
    print(out_dir)


if __name__ == "__main__":
    main()