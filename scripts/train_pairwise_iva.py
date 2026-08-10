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
from msriva.pairwise_iva import PairwiseIVAModel, train_pairwise_iva


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train independent masked pairwise IVA baseline for State 1 or State 2."
    )

    parser.add_argument("--state", type=int, choices=[1, 2], required=True)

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

    parser.add_argument("--rho_volume", type=float, default=1.0)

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


def save_numpy_outputs(
    out_dir: Path,
    model: PairwiseIVAModel,
    x_by_modality: Dict[str, torch.Tensor],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        sources = model.forward_sources(x_by_modality)

    for name, w in model.W.items():
        np.save(out_dir / f"W_{name}.npy", w.detach().cpu().numpy())

    for name, y in sources.items():
        np.save(out_dir / f"Y_{name}.npy", y.detach().cpu().numpy())


def write_json(path: Path, payload: dict) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    args = parse_args()

    set_seed(args.seed)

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

    dfnc_name = f"dfnc_state{args.state}"
    modalities = ["smri", dfnc_name]

    feature_dims = {
        "smri": data.feature_dims["smri"],
        dfnc_name: data.feature_dims[dfnc_name],
    }

    x_pair = {
        "smri": data.x_by_modality["smri"],
        dfnc_name: data.x_by_modality[dfnc_name],
    }

    mask = data.masks_by_state[args.state]

    model = PairwiseIVAModel(
        feature_dims=feature_dims,
        modalities=modalities,
        k=args.k,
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

    result = train_pairwise_iva(
        model=model,
        x_by_modality=x_pair,
        mask=mask,
        kotz_params=kotz_params,
        rho_volume=args.rho_volume,
        epochs=args.epochs,
        lr=args.lr,
        grad_clip=args.grad_clip,
        patience=None if args.patience <= 0 else args.patience,
        log_every=args.log_every,
        eval_every=args.eval_every,
        normalize_rows=not args.no_row_normalize,
        shuffle_repeats=0,
        shuffle_seed=args.seed,
    )

    checkpoint = {
        "method": "Independent masked pairwise IVA baseline, 2-state setup",
        "state": args.state,
        "modalities": modalities,
        "feature_dims": feature_dims,
        "n_subjects": data.n_subjects,
        "n_valid_state_subjects": int(mask.sum().item()),
        "k": args.k,
        "args": vars(args),
        "state_dict": result.best_state_dict,
        "metrics": result.final_metrics,
    }

    torch.save(checkpoint, out_dir / "checkpoint.pt")
    save_numpy_outputs(out_dir, model, x_pair)

    write_json(out_dir / "metrics.json", result.final_metrics)
    write_json(out_dir / "history.json", {"history": result.history})

    print("\nFinal metrics:")
    print(json.dumps(result.final_metrics, indent=2))

    print("\nSaved to:")
    print(out_dir)


if __name__ == "__main__":
    main()