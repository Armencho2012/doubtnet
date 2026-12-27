"""Run one synthetic-data epoch to verify ResNet-50 GPU training and checkpoint I/O."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn

from src.models.registry import build_model


def run_smoke(output_dir: Path, seed: int = 42, samples: int = 32, batch_size: int = 4) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("ResNet-50 GPU smoke test requires CUDA; no training was run.")

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    output_dir.mkdir(parents=True, exist_ok=True)

    model = build_model("resnet50", num_classes=3, dropout_p=0.3, pretrained=False).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    images = torch.randn(samples, 3, 224, 224)
    labels = torch.randint(0, 3, (samples,))

    model.train()
    losses: list[float] = []
    start = time.perf_counter()
    steps = 0
    for offset in range(0, samples, batch_size):
        xb = images[offset : offset + batch_size].to(device, non_blocking=True)
        yb = labels[offset : offset + batch_size].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(xb)
            loss = criterion(logits, yb)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(loss.detach().cpu()))
        steps += 1

    checkpoint = output_dir / "resnet50_gpu_smoke.pt"
    torch.save({"model_state_dict": model.state_dict(), "seed": seed, "epoch": 1}, checkpoint)
    reloaded = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if set(reloaded["model_state_dict"]) != set(model.state_dict()):
        raise RuntimeError("Checkpoint key verification failed.")

    report = {
        "status": "passed",
        "purpose": "synthetic-data GPU pipeline smoke test; not a research result",
        "real_data_used": False,
        "backbone": "resnet50",
        "epochs": 1,
        "synthetic_samples": samples,
        "batch_size": batch_size,
        "optimizer_steps": steps,
        "final_batch_loss": losses[-1],
        "elapsed_seconds": time.perf_counter() - start,
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "checkpoint": str(checkpoint),
        "checkpoint_reload_verified": True,
    }
    (output_dir / "resnet50_gpu_smoke.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    run_smoke(args.output_dir, args.seed, args.samples, args.batch_size)


if __name__ == "__main__":
    main()
