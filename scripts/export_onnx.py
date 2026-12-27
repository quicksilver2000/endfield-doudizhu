"""Export DouZero PyTorch checkpoint profiles (adp/wp/sl) to ONNX format."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ("adp", "wp", "sl")


def _build_model(name: str):
    import torch
    from torch import nn

    x_dim = 373 if name == "landlord" else 484

    class DouZeroLstmModel(nn.Module):
        """DouZero LSTM+MLP value network matching ``kwai/DouZero`` checkpoints."""

        def __init__(self) -> None:
            super().__init__()
            self.lstm = nn.LSTM(162, 128, batch_first=True)
            self.dense1 = nn.Linear(x_dim + 128, 512)
            self.dense2 = nn.Linear(512, 512)
            self.dense3 = nn.Linear(512, 512)
            self.dense4 = nn.Linear(512, 512)
            self.dense5 = nn.Linear(512, 512)
            self.dense6 = nn.Linear(512, 1)

        def forward(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            lstm_out, _ = self.lstm(z)
            h = torch.cat([lstm_out[:, -1, :], x], dim=-1)
            h = torch.relu(self.dense1(h))
            h = torch.relu(self.dense2(h))
            h = torch.relu(self.dense3(h))
            h = torch.relu(self.dense4(h))
            h = torch.relu(self.dense5(h))
            return self.dense6(h)

    return DouZeroLstmModel(), x_dim


def main() -> None:
    parser = argparse.ArgumentParser(description="Export DouZero .ckpt checkpoints to ONNX models")
    parser.add_argument(
        "--src-models",
        default=os.environ.get("DOUZERO_CKPT_DIR", ""),
        help="Directory containing {adp,wp,sl}/{landlord,landlord_up,landlord_down}.ckpt (or set DOUZERO_CKPT_DIR)",
    )
    parser.add_argument(
        "--out-models",
        default=str(ROOT / "models"),
        help="Output directory for exported .onnx models (default: ./models)",
    )
    parser.add_argument(
        "--profiles",
        nargs="+",
        default=list(PROFILES),
        choices=list(PROFILES),
        help="Profiles to export",
    )
    args = parser.parse_args()

    if not args.src_models:
        raise SystemExit("Please pass --src-models <path> or set DOUZERO_CKPT_DIR.")

    import torch

    src_root = Path(args.src_models)
    out_root = Path(args.out_models)
    out_root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    for profile in args.profiles:
        src_dir = src_root / profile
        dst_dir = out_root / profile
        dst_dir.mkdir(parents=True, exist_ok=True)

        for name in ("landlord", "landlord_up", "landlord_down"):
            ckpt_path = src_dir / f"{name}.ckpt"
            onnx_path = dst_dir / f"{name}.onnx"
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

            model, x_dim = _build_model(name)
            state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state_dict, strict=True)
            model.eval()

            dummy_z = torch.randn(1, 5, 162, dtype=torch.float32)
            dummy_x = torch.randn(1, x_dim, dtype=torch.float32)

            torch.onnx.export(
                model,
                (dummy_z, dummy_x),
                str(onnx_path),
                export_params=True,
                opset_version=17,
                do_constant_folding=True,
                input_names=["z", "x"],
                output_names=["value"],
                dynamic_axes={
                    "z": {0: "batch"},
                    "x": {0: "batch"},
                    "value": {0: "batch"},
                },
                dynamo=False,
            )
            size_mb = onnx_path.stat().st_size / (1024 * 1024)
            print(f"Exported {profile}/{name}.onnx ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
