"""PyTorch Dataset and DataLoader factory for DoubtNet MRI slices."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.data.prepare_figshare import CLASS_TO_ID
from src.data.preprocess import letterbox_pad, slice_to_tensor


class BrainTumorDataset(Dataset):
    """Loads preprocessed or raw MRI slices and optional tumor masks from split CSV."""

    def __init__(
        self,
        split_csv: Path,
        data_root: Path,
        split: str,
        image_size: int = 224,
        clip_percentiles: Tuple[float, float] = (1.0, 99.0),
        augment: bool = False,
        imagenet_norm: bool = True,
    ) -> None:
        df = pd.read_csv(split_csv)
        self.df = df[df["split"] == split].reset_index(drop=True)
        if self.df.empty:
            raise ValueError(f"No rows found for split='{split}' in {split_csv}")

        self.data_root = Path(data_root)
        self.split = split
        self.image_size = image_size
        self.clip_percentiles = clip_percentiles
        self.imagenet_norm = imagenet_norm
        self.augment = augment and (split == "train")

        if self.augment:
            self.spatial_aug = transforms.RandomApply(
                [transforms.RandomAffine(degrees=12, translate=(0.04, 0.04), scale=(0.95, 1.05))],
                p=0.7,
            )
            self.flip_aug = transforms.RandomHorizontalFlip(p=0.5)
        else:
            self.spatial_aug = None
            self.flip_aug = None

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, Dict[str, Any]]:
        row = self.df.iloc[idx]
        img_path = self.data_root / str(row["image"])
        with Image.open(img_path) as im:
            raw_arr = np.asarray(im.convert("L"), dtype=np.float32)

        tensor = slice_to_tensor(
            raw_arr,
            target_size=self.image_size,
            clip_percentiles=self.clip_percentiles,
            imagenet_norm=self.imagenet_norm,
        )

        # Apply train-only augmentations (never on val/test)
        if self.augment and self.flip_aug is not None and self.spatial_aug is not None:
            tensor = self.flip_aug(tensor)
            tensor = self.spatial_aug(tensor)

        label_name = str(row["label"])
        label_id = int(row["label_id"]) if "label_id" in row else CLASS_TO_ID[label_name]

        mask_tensor = torch.zeros((1, self.image_size, self.image_size), dtype=torch.float32)
        has_mask = False
        if "mask_path" in row and pd.notna(row["mask_path"]) and str(row["mask_path"]).strip():
            mask_full = self.data_root / str(row["mask_path"])
            if mask_full.exists():
                with Image.open(mask_full) as mm:
                    m_arr = (np.asarray(mm.convert("L")) > 0).astype(np.uint8)
                m_lb = letterbox_pad(m_arr, target_size=self.image_size, is_mask=True)
                mask_tensor = torch.from_numpy(m_lb[None, :, :].astype(np.float32))
                has_mask = True

        meta = {
            "image": str(row["image"]),
            "pid": str(row["pid"]),
            "label": label_name,
            "has_mask": has_mask,
            "mask": mask_tensor,
        }
        return tensor, label_id, meta


def compute_class_weights(split_csv: Path, num_classes: int = 3) -> torch.Tensor:
    """Compute inverse-frequency class weights from the TRAIN split only."""
    df = pd.read_csv(split_csv)
    train_df = df[df["split"] == "train"]
    if "label_id" in train_df.columns:
        counts = train_df["label_id"].value_counts().to_dict()
    else:
        counts = train_df["label"].map(CLASS_TO_ID).value_counts().to_dict()
    total = float(len(train_df))
    weights = []
    for c in range(num_classes):
        cnt = float(counts.get(c, 1))
        weights.append(total / (num_classes * cnt))
    return torch.tensor(weights, dtype=torch.float32)


def make_dataloaders(
    split_csv: Path,
    data_root: Path,
    batch_size: int = 32,
    image_size: int = 224,
    clip_percentiles: Tuple[float, float] = (1.0, 99.0),
    num_workers: int = 0,
) -> Dict[str, DataLoader]:
    """Create train, val, and test DataLoaders."""
    loaders: Dict[str, DataLoader] = {}
    for split in ("train", "val", "test"):
        ds = BrainTumorDataset(
            split_csv=split_csv,
            data_root=data_root,
            split=split,
            image_size=image_size,
            clip_percentiles=clip_percentiles,
            augment=(split == "train"),
        )
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )
    return loaders
