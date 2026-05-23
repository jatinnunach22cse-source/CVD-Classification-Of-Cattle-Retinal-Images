from __future__ import annotations

import copy
import hashlib
import math
import os
import random
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from PIL import Image, ImageEnhance, ImageOps
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import (
    EfficientNet_B0_Weights,
    MobileNet_V2_Weights,
    ResNet101_Weights,
    ResNet50_Weights,
    efficientnet_b0,
    mobilenet_v2,
    resnet101,
    resnet50,
)
from tqdm.auto import tqdm

warnings.filterwarnings("ignore", category=UserWarning)

try:
    import cv2
except Exception:  # pragma: no cover - optional dependency for CLAHE preset
    cv2 = None


CLASS_NAMES = {0: "Non-CVD", 1: "CVD"}
BEST_BENCHMARK_MODEL_NAME = "ResNet50"
FIGURE_NAMES = {
    "class_distribution": "class_distribution.png",
    "duplicate_summary": "duplicate_summary.png",
    "sample_images": "sample_images.png",
    "split_distribution": "split_distribution.png",
    "group_distribution": "images_per_group.png",
    "model_comparison": "model_comparison.png",
    "confusion_matrix": "confusion_matrix.png",
    "roc_curve": "roc_curve.png",
    "pr_curve": "pr_curve.png",
    "calibration_curve": "calibration_curve.png",
    "threshold_tuning": "threshold_tuning.png",
    "group_probability_distribution": "group_probability_distribution.png",
    "error_confidence": "error_confidence.png",
    "gradcam": "gradcam_panel.png",
}


@dataclass
class ProjectConfig:
    dataset_root: Path
    output_dir: Path
    seed: int = 42
    benchmark_mode: bool = True
    split_strategy: str = "image_stratified"
    remove_same_label_duplicates: bool = False
    image_size: int = 224
    batch_size: int = 16
    num_workers: int = 0
    train_frac: float = 0.70
    val_frac: float = 0.15
    test_frac: float = 0.15
    im_gap: int = 2
    baseline_epochs: int = 6
    transfer_head_epochs: int = 2
    transfer_finetune_epochs: int = 2
    baseline_lr: float = 3e-4
    head_lr: float = 1e-3
    finetune_lr: float = 2e-4
    weight_decay: float = 1e-4
    patience: int = 3
    threshold_min: float = 0.05
    threshold_max: float = 0.95
    threshold_step: float = 0.01
    high_sensitivity_target: float = 0.85
    final_threshold_policy: str = "max_f1"
    cv_splits: int = 3
    cv_baseline_epochs: int = 2
    cv_transfer_head_epochs: int = 1
    preprocessing_preset: str = "clahe"
    augmentation_preset: str = "C"

    @property
    def figure_dir(self) -> Path:
        return self.output_dir / "figures"

    @property
    def checkpoint_dir(self) -> Path:
        return self.output_dir / "checkpoints"

    @property
    def analysis_dir(self) -> Path:
        return self.output_dir / "analysis"

    def ensure_dirs(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.figure_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.analysis_dir.mkdir(parents=True, exist_ok=True)


def default_config(project_root: Path) -> ProjectConfig:
    return ProjectConfig(
        dataset_root=project_root / "retina_healthy_unhealthy-2",
        output_dir=project_root / "outputs",
    )


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def image_hash(path: Path, block_size: int = 1 << 20) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(block_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def inspect_image_size(path: Path) -> Tuple[int, int]:
    with Image.open(path) as image:
        return image.size


def project_root_from_config(config: ProjectConfig) -> Path:
    return config.output_dir.parent


def to_repo_relative_path(path: Path, config: ProjectConfig) -> str:
    return str(path.relative_to(project_root_from_config(config)))


def resolve_repo_path(path_value: str, config: ProjectConfig) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return project_root_from_config(config) / path


def collect_raw_metadata(config: ProjectConfig) -> pd.DataFrame:
    records: List[Dict[str, object]] = []
    for label in (0, 1):
        class_dir = config.dataset_root / str(label)
        for path in sorted(class_dir.glob("*.JPG")):
            stem = path.stem
            explicit_id = stem.split("_", 1)[0] if label == 1 and stem[:3].isdigit() and "_" in stem else None
            im_number = None
            filename_pattern = "other"
            if stem.startswith("IM") and stem.endswith("EY") and stem[2:-2].isdigit():
                im_number = int(stem[2:-2])
                filename_pattern = "im_sequence"
            elif explicit_id is not None:
                filename_pattern = "structured_id"
            width, height = inspect_image_size(path)
            records.append(
                {
                    "path": to_repo_relative_path(path, config),
                    "filename": path.name,
                    "label": label,
                    "class_name": CLASS_NAMES[label],
                    "hash": image_hash(path),
                    "pattern": filename_pattern,
                    "explicit_cattle_id": explicit_id,
                    "im_number": im_number,
                    "width": width,
                    "height": height,
                }
            )
    raw_df = pd.DataFrame(records).sort_values(["label", "filename"]).reset_index(drop=True)
    raw_df.to_csv(config.analysis_dir / "raw_metadata.csv", index=False)
    return raw_df


def summarize_raw_dataset(raw_df: pd.DataFrame) -> Dict[str, object]:
    pattern_counts = (
        raw_df.groupby(["label", "pattern"]).size().rename("count").reset_index()
    )
    duplicate_clusters = raw_df.groupby("hash").size()
    conflicting_clusters = raw_df.groupby("hash")["label"].nunique().gt(1).sum()
    summary = {
        "total_images": int(len(raw_df)),
        "class_counts": raw_df["class_name"].value_counts().sort_index().to_dict(),
        "pattern_counts": pattern_counts,
        "image_sizes": raw_df[["width", "height"]].value_counts().reset_index(name="count"),
        "duplicate_clusters": int((duplicate_clusters > 1).sum()),
        "conflicting_duplicate_clusters": int(conflicting_clusters),
    }
    return summary


def clean_exact_duplicates(raw_df: pd.DataFrame, config: ProjectConfig) -> Tuple[pd.DataFrame, Dict[str, int], pd.DataFrame]:
    status_rows: List[pd.Series] = []
    clean_indices: List[int] = []
    stats = {
        "conflicting_clusters": 0,
        "conflicting_images_removed": 0,
        "same_label_clusters": 0,
        "same_label_duplicates_removed": 0,
    }

    for _, cluster in raw_df.groupby("hash", sort=False):
        labels = cluster["label"].unique()
        cluster = cluster.sort_values("path").copy()
        if len(cluster) == 1:
            row = cluster.iloc[0].copy()
            row["duplicate_status"] = "unique"
            status_rows.append(row)
            clean_indices.append(int(row.name))
            continue
        if len(labels) > 1:
            stats["conflicting_clusters"] += 1
            stats["conflicting_images_removed"] += len(cluster)
            for _, row in cluster.iterrows():
                row = row.copy()
                row["duplicate_status"] = "removed_conflicting_duplicate"
                status_rows.append(row)
            continue

        stats["same_label_clusters"] += 1
        if not config.remove_same_label_duplicates:
            for _, row in cluster.iterrows():
                row = row.copy()
                row["duplicate_status"] = "kept_same_label_duplicate"
                status_rows.append(row)
                clean_indices.append(int(row.name))
            continue

        kept = True
        for _, row in cluster.iterrows():
            row = row.copy()
            if kept:
                row["duplicate_status"] = "kept_same_label_duplicate"
                status_rows.append(row)
                clean_indices.append(int(row.name))
                kept = False
            else:
                row["duplicate_status"] = "removed_same_label_duplicate"
                status_rows.append(row)
                stats["same_label_duplicates_removed"] += 1

    status_df = pd.DataFrame(status_rows).sort_values(["duplicate_status", "path"]).reset_index(drop=True)
    status_df.to_csv(config.analysis_dir / "duplicate_audit.csv", index=False)

    clean_df = raw_df.loc[sorted(clean_indices)].copy().reset_index(drop=True)
    clean_df["duplicate_status"] = clean_df["hash"].map(
        {
            row["hash"]: row["duplicate_status"]
            for _, row in status_df[status_df["duplicate_status"].isin(["unique", "kept_same_label_duplicate"])].iterrows()
        }
    )
    clean_df.to_csv(config.analysis_dir / "clean_metadata.csv", index=False)
    return clean_df, stats, status_df


def assign_groups(clean_df: pd.DataFrame, config: ProjectConfig) -> pd.DataFrame:
    grouped = clean_df.copy()
    grouped["group_id"] = None
    grouped["group_type"] = None

    explicit_mask = grouped["pattern"].eq("structured_id") & grouped["explicit_cattle_id"].notna()
    grouped.loc[explicit_mask, "group_id"] = grouped.loc[explicit_mask, "explicit_cattle_id"].map(lambda value: f"cow_{value}")
    grouped.loc[explicit_mask, "group_type"] = "explicit_cattle_id"

    im_mask = grouped["pattern"].eq("im_sequence")
    im_df = grouped.loc[im_mask].sort_values("im_number").copy()
    if not im_df.empty:
        sequence_groups: List[Tuple[int, int, List[int]]] = []
        current_numbers: List[int] = []
        current_indices: List[int] = []
        for index, row in im_df.iterrows():
            im_number = int(row["im_number"])
            if not current_numbers or im_number - current_numbers[-1] <= config.im_gap:
                current_numbers.append(im_number)
                current_indices.append(index)
            else:
                sequence_groups.append((current_numbers[0], current_numbers[-1], current_indices))
                current_numbers = [im_number]
                current_indices = [index]
        sequence_groups.append((current_numbers[0], current_numbers[-1], current_indices))

        for start, end, indices in sequence_groups:
            group_id = f"imseq_{start}_{end}"
            grouped.loc[indices, "group_id"] = group_id
            grouped.loc[indices, "group_type"] = "im_sequence_proxy"

    grouped["group_label"] = grouped.groupby("group_id")["label"].transform("nunique")
    if grouped["group_label"].max() != 1:
        mixed = grouped[grouped["group_label"] > 1][["path", "label", "group_id"]]
        raise ValueError(f"Mixed-label groups detected after proxy assignment:\n{mixed}")
    grouped = grouped.drop(columns=["group_label"])

    group_sizes = grouped.groupby("group_id").size().rename("group_size")
    grouped["group_size"] = grouped["group_id"].map(group_sizes)
    grouped.to_csv(config.analysis_dir / "grouped_metadata.csv", index=False)
    return grouped


def split_grouped_dataset(grouped_df: pd.DataFrame, config: ProjectConfig) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    grouped = grouped_df.copy()
    grouped["split"] = None

    targets = {
        "train": config.train_frac,
        "val": config.val_frac,
        "test": config.test_frac,
    }
    ordered_splits = ["train", "val", "test"]

    group_table = (
        grouped.groupby("group_id")
        .agg(label=("label", "first"), size=("label", "size"), group_type=("group_type", "first"))
        .reset_index()
    )

    split_rows: List[Dict[str, object]] = []
    for label, label_groups in group_table.groupby("label"):
        label_groups = label_groups.sort_values(["size", "group_id"], ascending=[False, True]).reset_index(drop=True)
        label_total = int(label_groups["size"].sum())
        split_counts = {split: 0 for split in ordered_splits}
        split_group_counts = {split: 0 for split in ordered_splits}
        split_targets = {split: int(round(label_total * frac)) for split, frac in targets.items()}

        for _, row in label_groups.iterrows():
            deficits = {split: split_targets[split] - split_counts[split] for split in ordered_splits}
            best_split = max(
                ordered_splits,
                key=lambda split: (deficits[split], -split_counts[split], -split_group_counts[split], split == "train"),
            )
            split_counts[best_split] += int(row["size"])
            split_group_counts[best_split] += 1
            split_rows.append(
                {
                    "group_id": row["group_id"],
                    "label": label,
                    "size": int(row["size"]),
                    "group_type": row["group_type"],
                    "split": best_split,
                }
            )

    split_df = pd.DataFrame(split_rows)
    grouped["split"] = grouped["group_id"].map(split_df.set_index("group_id")["split"])

    train_df = grouped[grouped["split"] == "train"].sample(frac=1.0, random_state=config.seed).reset_index(drop=True)
    val_df = grouped[grouped["split"] == "val"].sample(frac=1.0, random_state=config.seed).reset_index(drop=True)
    test_df = grouped[grouped["split"] == "test"].sample(frac=1.0, random_state=config.seed).reset_index(drop=True)

    for split_name, split_part in (("train", train_df), ("val", val_df), ("test", test_df)):
        split_groups = set(split_part["group_id"])
        for other_name, other_part in (("train", train_df), ("val", val_df), ("test", test_df)):
            if split_name == other_name:
                continue
            overlap = split_groups & set(other_part["group_id"])
            if overlap:
                raise ValueError(f"Group leakage between {split_name} and {other_name}: {sorted(overlap)[:5]}")

    split_df.to_csv(config.analysis_dir / "split_assignments.csv", index=False)
    combined = pd.concat([train_df, val_df, test_df], ignore_index=True)
    combined.to_csv(config.analysis_dir / "final_dataset.csv", index=False)
    return train_df, val_df, test_df, split_df


def split_image_level_dataset(grouped_df: pd.DataFrame, config: ProjectConfig) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    trainval_df, test_df = train_test_split(
        grouped_df,
        test_size=config.test_frac,
        stratify=grouped_df["label"],
        random_state=config.seed,
        shuffle=True,
    )
    val_relative = config.val_frac / (config.train_frac + config.val_frac)
    train_df, val_df = train_test_split(
        trainval_df,
        test_size=val_relative,
        stratify=trainval_df["label"],
        random_state=config.seed,
        shuffle=True,
    )

    train_df = train_df.copy().reset_index(drop=True)
    val_df = val_df.copy().reset_index(drop=True)
    test_df = test_df.copy().reset_index(drop=True)
    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    combined = pd.concat([train_df, val_df, test_df], ignore_index=True)
    split_df = (
        combined.groupby(["group_id", "split"])
        .agg(label=("label", "first"), size=("label", "size"), group_type=("group_type", "first"))
        .reset_index()
    )
    split_df.to_csv(config.analysis_dir / "split_assignments.csv", index=False)
    combined.to_csv(config.analysis_dir / "final_dataset.csv", index=False)
    return train_df, val_df, test_df, split_df


def build_split_summary(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split_name, split_df in (("Train", train_df), ("Validation", val_df), ("Test", test_df)):
        class_counts = split_df["label"].value_counts().to_dict()
        rows.append(
            {
                "split": split_name,
                "total_images": len(split_df),
                "non_cvd_images": int(class_counts.get(0, 0)),
                "cvd_images": int(class_counts.get(1, 0)),
                "explicit_id_groups": int(split_df.loc[split_df["group_type"] == "explicit_cattle_id", "group_id"].nunique()),
                "proxy_im_groups": int(split_df.loc[split_df["group_type"] == "im_sequence_proxy", "group_id"].nunique()),
            }
        )
    return pd.DataFrame(rows)


def save_class_distribution_figure(raw_df: pd.DataFrame, clean_df: pd.DataFrame, config: ProjectConfig) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    raw_counts = raw_df["class_name"].value_counts().reindex(["Non-CVD", "CVD"])
    clean_counts = clean_df["class_name"].value_counts().reindex(["Non-CVD", "CVD"])
    for ax, counts, title in (
        (axes[0], raw_counts, "Raw Dataset"),
        (axes[1], clean_counts, "After Exact-Duplicate Cleaning"),
    ):
        plot_df = pd.DataFrame({"class_name": counts.index, "count": counts.values})
        sns.barplot(data=plot_df, x="class_name", y="count", hue="class_name", palette=["#5C88DA", "#E27C6A"], legend=False, ax=ax)
        ax.set_title(title)
        ax.set_xlabel("")
        ax.set_ylabel("Images")
        for index, value in enumerate(counts.values):
            ax.text(index, value + 3, f"{int(value)}", ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    plt.savefig(config.figure_dir / FIGURE_NAMES["class_distribution"], dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_duplicate_summary_figure(duplicate_stats: Dict[str, int], config: ProjectConfig) -> None:
    stats_df = pd.DataFrame(
        {
            "category": [
                "Conflicting duplicate clusters",
                "Conflicting images removed",
                "Same-label duplicate clusters",
                "Redundant same-label images removed",
            ],
            "count": [
                duplicate_stats["conflicting_clusters"],
                duplicate_stats["conflicting_images_removed"],
                duplicate_stats["same_label_clusters"],
                duplicate_stats["same_label_duplicates_removed"],
            ],
        }
    )
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.barplot(data=stats_df, x="category", y="count", hue="category", palette="mako", legend=False, ax=ax)
    ax.set_title("Exact-Duplicate Audit")
    ax.set_xlabel("")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=18)
    for patch, count in zip(ax.patches, stats_df["count"]):
        ax.text(patch.get_x() + patch.get_width() / 2, patch.get_height() + 0.2, str(int(count)), ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(config.figure_dir / FIGURE_NAMES["duplicate_summary"], dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_group_distribution_figure(split_df: pd.DataFrame, config: ProjectConfig) -> None:
    plot_df = split_df.copy()
    plot_df["label_name"] = plot_df["label"].map(CLASS_NAMES)
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.boxplot(data=plot_df, x="label_name", y="size", hue="group_type", ax=ax)
    ax.set_title("Images Per Group After Group Assignment")
    ax.set_xlabel("")
    ax.set_ylabel("Images per group")
    plt.tight_layout()
    plt.savefig(config.figure_dir / FIGURE_NAMES["group_distribution"], dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_split_distribution_figure(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, config: ProjectConfig) -> None:
    split_summary = build_split_summary(train_df, val_df, test_df)
    plot_df = split_summary.melt(
        id_vars="split",
        value_vars=["non_cvd_images", "cvd_images"],
        var_name="class_name",
        value_name="count",
    )
    plot_df["class_name"] = plot_df["class_name"].map(
        {"non_cvd_images": "Non-CVD", "cvd_images": "CVD"}
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=plot_df, x="split", y="count", hue="class_name", palette=["#5C88DA", "#E27C6A"], ax=ax)
    ax.set_title("Split Distribution on the Cleaned Dataset")
    ax.set_xlabel("")
    ax.set_ylabel("Images")
    plt.tight_layout()
    plt.savefig(config.figure_dir / FIGURE_NAMES["split_distribution"], dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_sample_images_figure(clean_df: pd.DataFrame, config: ProjectConfig, samples_per_class: int = 6) -> None:
    fig, axes = plt.subplots(2, samples_per_class, figsize=(2.7 * samples_per_class, 5.5))
    for row_index, label in enumerate((0, 1)):
        sample_df = clean_df[clean_df["label"] == label].sample(n=samples_per_class, random_state=config.seed)
        for col_index, (_, record) in enumerate(sample_df.reset_index(drop=True).iterrows()):
            with Image.open(resolve_repo_path(record["path"], config)) as image:
                axes[row_index, col_index].imshow(image.convert("RGB").resize((config.image_size, config.image_size)))
            axes[row_index, col_index].axis("off")
            if col_index == 0:
                axes[row_index, col_index].set_ylabel(CLASS_NAMES[label], fontsize=11)
    plt.suptitle("Representative Retinal Images After Cleaning", fontsize=13)
    plt.tight_layout()
    plt.savefig(config.figure_dir / FIGURE_NAMES["sample_images"], dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_dataset_audit(config: ProjectConfig) -> Dict[str, object]:
    config.ensure_dirs()
    raw_df = collect_raw_metadata(config)
    raw_summary = summarize_raw_dataset(raw_df)
    clean_df, duplicate_stats, duplicate_audit_df = clean_exact_duplicates(raw_df, config)
    grouped_df = assign_groups(clean_df, config)
    if config.split_strategy == "group_aware":
        train_df, val_df, test_df, split_df = split_grouped_dataset(grouped_df, config)
    elif config.split_strategy == "image_stratified":
        train_df, val_df, test_df, split_df = split_image_level_dataset(grouped_df, config)
    else:
        raise ValueError(f"Unsupported split strategy: {config.split_strategy}")
    split_summary = build_split_summary(train_df, val_df, test_df)
    split_summary.to_csv(config.analysis_dir / "split_summary.csv", index=False)

    save_class_distribution_figure(raw_df, clean_df, config)
    save_duplicate_summary_figure(duplicate_stats, config)
    save_group_distribution_figure(split_df, config)
    save_split_distribution_figure(train_df, val_df, test_df, config)
    save_sample_images_figure(clean_df, config)

    return {
        "raw_df": raw_df,
        "raw_summary": raw_summary,
        "clean_df": clean_df,
        "duplicate_stats": duplicate_stats,
        "duplicate_audit_df": duplicate_audit_df,
        "grouped_df": grouped_df,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "split_df": split_df,
        "split_summary": split_summary,
    }


class RetinaDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, transform: transforms.Compose):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.dataframe)

    def __getitem__(self, index: int) -> Dict[str, object]:
        row = self.dataframe.iloc[index]
        image_path = Path(row["path"])
        if not image_path.is_absolute():
            image_path = Path.cwd() / image_path
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            tensor = self.transform(image)
        return {
            "image": tensor,
            "label": torch.tensor(float(row["label"]), dtype=torch.float32),
            "path": row["path"],
            "filename": row["filename"],
        }


def apply_preprocessing_preset(image: Image.Image, preset: str) -> Image.Image:
    if preset == "baseline":
        return image
    if preset == "contrast":
        image = ImageOps.autocontrast(image, cutoff=1)
        image = ImageEnhance.Contrast(image).enhance(1.12)
        image = ImageEnhance.Brightness(image).enhance(1.04)
        return image
    if preset == "clahe":
        if cv2 is None:
            image = ImageOps.autocontrast(image, cutoff=1)
            return image
        image_np = np.array(image.convert("RGB"))
        lab = cv2.cvtColor(image_np, cv2.COLOR_RGB2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_channel = clahe.apply(l_channel)
        lab = cv2.merge((l_channel, a_channel, b_channel))
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        return Image.fromarray(enhanced)
    if preset == "center_crop":
        image = ImageOps.fit(image, (min(image.size), min(image.size)), centering=(0.5, 0.5))
        return image
    raise ValueError(f"Unsupported preprocessing preset: {preset}")


def build_augmentation_steps(preset: str) -> List[object]:
    if preset == "A":
        return [
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.10, contrast=0.10),
        ]
    if preset == "B":
        return [
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(12),
            transforms.RandomAffine(degrees=0, translate=(0.03, 0.03), scale=(0.95, 1.05)),
            transforms.ColorJitter(brightness=0.12, contrast=0.12),
        ]
    if preset == "C":
        return []
    raise ValueError(f"Unsupported augmentation preset: {preset}")


def get_model_transforms(model_name: str, config: ProjectConfig) -> Tuple[transforms.Compose, transforms.Compose]:
    image_size = config.image_size
    if model_name == "BaselineCNN":
        normalize = None
    elif model_name == "MobileNetV2":
        preset = MobileNet_V2_Weights.DEFAULT.transforms()
        normalize = transforms.Normalize(mean=preset.mean, std=preset.std)
    elif model_name == "EfficientNetB0":
        preset = EfficientNet_B0_Weights.DEFAULT.transforms()
        normalize = transforms.Normalize(mean=preset.mean, std=preset.std)
    elif model_name in {"ResNet50", "ResNet101"}:
        preset = ResNet50_Weights.DEFAULT.transforms()
        normalize = transforms.Normalize(mean=preset.mean, std=preset.std)
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    preprocess = transforms.Lambda(lambda image: apply_preprocessing_preset(image, config.preprocessing_preset))

    train_steps: List[object] = [
        preprocess,
        transforms.Resize((image_size, image_size)),
        *build_augmentation_steps(config.augmentation_preset),
        transforms.ToTensor(),
    ]
    eval_steps: List[object] = [
        preprocess,
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ]

    if normalize is not None:
        train_steps.append(normalize)
        eval_steps.append(normalize)

    return transforms.Compose(train_steps), transforms.Compose(eval_steps)


def build_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: Optional[pd.DataFrame],
    model_name: str,
    config: ProjectConfig,
) -> Dict[str, DataLoader]:
    train_transform, eval_transform = get_model_transforms(model_name, config)
    datasets = {
        "train": RetinaDataset(train_df, train_transform),
        "val": RetinaDataset(val_df, eval_transform),
    }
    if test_df is not None:
        datasets["test"] = RetinaDataset(test_df, eval_transform)
    loaders = {
        split: DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=(split == "train"),
            num_workers=config.num_workers,
            pin_memory=False,
        )
        for split, dataset in datasets.items()
    }
    return loaders


def build_eval_loader(dataframe: pd.DataFrame, model_name: str, config: ProjectConfig) -> DataLoader:
    _, eval_transform = get_model_transforms(model_name, config)
    dataset = RetinaDataset(dataframe, eval_transform)
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=False,
    )


class BaselineCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(0.20),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(0.20),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.45),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(128, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(inputs)).squeeze(1)


def build_model(model_name: str, pretrained: bool = True) -> nn.Module:
    if model_name == "BaselineCNN":
        return BaselineCNN()
    if model_name == "MobileNetV2":
        model = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT if pretrained else None)
        model.classifier[1] = nn.Linear(model.last_channel, 1)
        return model
    if model_name == "EfficientNetB0":
        model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, 1)
        return model
    if model_name == "ResNet50":
        model = resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, 1)
        return model
    if model_name == "ResNet101":
        model = resnet101(weights=ResNet101_Weights.DEFAULT if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, 1)
        return model
    raise ValueError(f"Unknown model name: {model_name}")


def get_best_benchmark_config(project_root: Path) -> ProjectConfig:
    config = default_config(project_root)
    config.benchmark_mode = True
    config.split_strategy = "image_stratified"
    config.preprocessing_preset = "clahe"
    config.augmentation_preset = "C"
    config.image_size = 224
    return config


def load_checkpoint_model(
    model_name: str,
    checkpoint_path: Path,
    device: Optional[torch.device] = None,
) -> nn.Module:
    device = device or get_device()
    model = build_model(model_name, pretrained=False)
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def predict_pil_image(
    image: Image.Image,
    model: nn.Module,
    model_name: str,
    config: ProjectConfig,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    device = device or get_device()
    _, eval_transform = get_model_transforms(model_name, config)
    image = image.convert("RGB")
    input_tensor = eval_transform(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        logit = model(input_tensor).view(-1)
        probability = float(torch.sigmoid(logit).item())
    prediction = int(probability >= 0.5)
    return {
        "probability_cvd": probability,
        "probability_non_cvd": 1.0 - probability,
        "predicted_label": prediction,
        "predicted_class_name": CLASS_NAMES[prediction],
        "preprocessed_image": apply_preprocessing_preset(image, config.preprocessing_preset),
    }


def set_trainable_stage(model: nn.Module, model_name: str, stage: str) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False

    if model_name == "BaselineCNN":
        for parameter in model.parameters():
            parameter.requires_grad = True
        return

    if model_name == "MobileNetV2":
        modules = [model.classifier]
        if stage == "finetune":
            modules.append(model.features[14:])
    elif model_name == "EfficientNetB0":
        modules = [model.classifier]
        if stage == "finetune":
            modules.append(model.features[6:])
    elif model_name == "ResNet50":
        modules = [model.fc]
        if stage == "finetune":
            modules.extend([model.layer4, model.layer3[-1]])
    elif model_name == "ResNet101":
        modules = [model.fc]
        if stage == "finetune":
            modules.extend([model.layer4, model.layer3[-1]])
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad = True


def move_to_device(batch: Dict[str, object], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    images = batch["image"].to(device)
    labels = batch["label"].to(device)
    paths = list(batch["path"])
    return images, labels, paths


def get_threshold_grid(config: ProjectConfig) -> np.ndarray:
    grid = np.arange(config.threshold_min, config.threshold_max + config.threshold_step, config.threshold_step)
    return np.round(grid, 4)


def apply_threshold(probabilities: Sequence[float], threshold: float) -> np.ndarray:
    return (np.asarray(probabilities) >= threshold).astype(int)


def compute_confusion_terms(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, int]:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def safe_roc_auc(y_true: Sequence[int], y_prob: Sequence[float]) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def safe_average_precision(y_true: Sequence[int], y_prob: Sequence[float]) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, y_prob))


def safe_brier_score(y_true: Sequence[int], y_prob: Sequence[float]) -> float:
    if len(y_true) == 0:
        return float("nan")
    return float(brier_score_loss(y_true, y_prob))


def compute_specificity(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    terms = compute_confusion_terms(y_true, y_pred)
    denominator = terms["tn"] + terms["fp"]
    return float(terms["tn"] / denominator) if denominator else float("nan")


def compute_metrics(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    y_pred: Optional[Sequence[int]] = None,
    threshold: float = 0.5,
) -> Dict[str, float]:
    y_true_arr = np.asarray(y_true).astype(int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    if y_pred is None:
        y_pred_arr = apply_threshold(y_prob_arr, threshold)
    else:
        y_pred_arr = np.asarray(y_pred).astype(int)

    metrics = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "precision": float(precision_score(y_true_arr, y_pred_arr, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred_arr, zero_division=0)),
        "sensitivity": float(recall_score(y_true_arr, y_pred_arr, zero_division=0)),
        "specificity": compute_specificity(y_true_arr, y_pred_arr),
        "f1": float(f1_score(y_true_arr, y_pred_arr, zero_division=0)),
        "roc_auc": safe_roc_auc(y_true_arr, y_prob_arr),
        "auprc": safe_average_precision(y_true_arr, y_prob_arr),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_arr, y_pred_arr)),
        "mcc": float(matthews_corrcoef(y_true_arr, y_pred_arr)),
        "brier_score": safe_brier_score(y_true_arr, y_prob_arr),
    }
    metrics["youden_j"] = float(metrics["sensitivity"] + metrics["specificity"] - 1.0) if not np.isnan(metrics["specificity"]) else float("nan")
    metrics["positive_rate"] = float(np.mean(y_pred_arr))
    return metrics


def build_prediction_dataframe(
    dataframe: pd.DataFrame,
    probabilities: Sequence[float],
    threshold: float = 0.5,
    prob_col: str = "prob",
    logits: Optional[Sequence[float]] = None,
) -> pd.DataFrame:
    pred_df = dataframe.copy().reset_index(drop=True)
    pred_df[prob_col] = np.asarray(probabilities, dtype=float)
    if logits is not None:
        pred_df["logit"] = np.asarray(logits, dtype=float)
    pred_df["pred"] = apply_threshold(pred_df[prob_col].values, threshold)
    pred_df["correct"] = pred_df["pred"].eq(pred_df["label"])
    return pred_df


def aggregate_predictions_by_group(
    pred_df: pd.DataFrame,
    aggregation: str = "mean",
    prob_col: str = "prob",
    threshold: float = 0.5,
) -> pd.DataFrame:
    if aggregation not in {"mean", "max"}:
        raise ValueError(f"Unsupported aggregation: {aggregation}")
    agg_func = "mean" if aggregation == "mean" else "max"
    group_df = (
        pred_df.groupby("group_id")
        .agg(
            label=("label", "first"),
            split=("split", "first"),
            group_type=("group_type", "first"),
            n_images=("path", "count"),
            image_prob_mean=(prob_col, "mean"),
            image_prob_max=(prob_col, "max"),
            prob=(prob_col, agg_func),
        )
        .reset_index()
    )
    group_df["aggregation"] = aggregation
    group_df["pred"] = apply_threshold(group_df["prob"].values, threshold)
    group_df["correct"] = group_df["pred"].eq(group_df["label"])
    return group_df


def build_threshold_table(
    pred_df: pd.DataFrame,
    config: ProjectConfig,
    prob_col: str = "prob",
    level_name: str = "image",
    split_name: str = "validation",
) -> pd.DataFrame:
    rows: List[Dict[str, float]] = []
    y_true = pred_df["label"].values
    y_prob = pred_df[prob_col].values
    for threshold in get_threshold_grid(config):
        metrics = compute_metrics(y_true, y_prob, threshold=threshold)
        rows.append({"level": level_name, "split": split_name, **metrics})
    return pd.DataFrame(rows)


def select_operating_thresholds(
    threshold_df: pd.DataFrame,
    high_sensitivity_target: float,
) -> pd.DataFrame:
    best_accuracy = threshold_df.sort_values(["accuracy", "f1", "threshold"], ascending=[False, False, True]).iloc[0].copy()
    best_accuracy["policy"] = "max_accuracy"

    best_f1 = threshold_df.sort_values(["f1", "youden_j", "threshold"], ascending=[False, False, True]).iloc[0].copy()
    best_f1["policy"] = "max_f1"

    best_j = threshold_df.sort_values(["youden_j", "f1", "threshold"], ascending=[False, False, True]).iloc[0].copy()
    best_j["policy"] = "max_youden_j"

    high_sens_candidates = threshold_df[threshold_df["sensitivity"] >= high_sensitivity_target]
    if high_sens_candidates.empty:
        high_sens = threshold_df.iloc[(threshold_df["sensitivity"] - high_sensitivity_target).abs().argsort()].iloc[0].copy()
    else:
        high_sens = high_sens_candidates.sort_values(["specificity", "f1", "threshold"], ascending=[False, False, True]).iloc[0].copy()
    high_sens["policy"] = "high_sensitivity"
    high_sens["target_sensitivity"] = float(high_sensitivity_target)

    selected = pd.DataFrame([best_accuracy, best_f1, best_j, high_sens]).reset_index(drop=True)
    keep_cols = ["policy", "level", "split", "threshold", "accuracy", "precision", "recall", "sensitivity", "specificity", "f1", "youden_j", "balanced_accuracy", "mcc", "roc_auc", "auprc", "brier_score", "positive_rate"]
    optional_cols = [column for column in keep_cols if column in selected.columns]
    return selected[optional_cols]


def compare_group_aggregation_strategies(
    pred_df: pd.DataFrame,
    config: ProjectConfig,
    split_name: str = "validation",
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    summaries: List[Dict[str, float]] = []
    threshold_tables: Dict[str, pd.DataFrame] = {}

    for aggregation in ("mean", "max"):
        group_df = aggregate_predictions_by_group(pred_df, aggregation=aggregation, threshold=0.5)
        threshold_df = build_threshold_table(group_df, config, level_name=f"group_{aggregation}", split_name=split_name)
        threshold_tables[aggregation] = threshold_df
        best_row = threshold_df.sort_values(["roc_auc", "auprc", "f1"], ascending=[False, False, False]).iloc[0]
        summaries.append(
            {
                "aggregation": aggregation,
                "groups": int(group_df["group_id"].nunique()),
                "roc_auc": float(best_row["roc_auc"]),
                "auprc": float(best_row["auprc"]),
                "f1": float(best_row["f1"]),
                "balanced_accuracy": float(best_row["balanced_accuracy"]),
                "mcc": float(best_row["mcc"]),
                "brier_score": float(best_row["brier_score"]),
                "selected_threshold": float(best_row["threshold"]),
            }
        )

    summary_df = pd.DataFrame(summaries).sort_values(
        ["roc_auc", "auprc", "f1", "balanced_accuracy"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)
    return summary_df, threshold_tables


def choose_group_aggregation_strategy(summary_df: pd.DataFrame) -> str:
    best_row = summary_df.sort_values(
        ["roc_auc", "auprc", "f1", "balanced_accuracy", "mcc"],
        ascending=[False, False, False, False, False],
    ).iloc[0]
    return str(best_row["aggregation"])


def summarize_prediction_level(
    pred_df: pd.DataFrame,
    config: ProjectConfig,
    split_name: str,
    model_name: str,
    level_name: str = "image",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    threshold_df = build_threshold_table(pred_df, config, level_name=level_name, split_name=split_name)
    selected_df = select_operating_thresholds(threshold_df, high_sensitivity_target=config.high_sensitivity_target)
    selected_df.insert(0, "model", model_name)
    return threshold_df, selected_df


def apply_selected_thresholds(
    pred_df: pd.DataFrame,
    selected_thresholds: pd.DataFrame,
    prob_col: str = "prob",
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for _, threshold_row in selected_thresholds.iterrows():
        policy = threshold_row["policy"]
        threshold = float(threshold_row["threshold"])
        metrics = compute_metrics(pred_df["label"].values, pred_df[prob_col].values, threshold=threshold)
        rows.append({"policy": policy, **metrics})
    return pd.DataFrame(rows)


def get_selected_policy_row(selected_thresholds: pd.DataFrame, policy: str) -> pd.Series:
    matches = selected_thresholds.loc[selected_thresholds["policy"] == policy]
    if matches.empty:
        raise ValueError(f"Policy '{policy}' not available in threshold selection table.")
    return matches.iloc[0]


def save_threshold_tuning_plot(
    threshold_df: pd.DataFrame,
    config: ProjectConfig,
    title: str,
    filename: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(threshold_df["threshold"], threshold_df["f1"], label="F1", color="#D65F5F")
    axes[0].plot(threshold_df["threshold"], threshold_df["balanced_accuracy"], label="Balanced Acc", color="#5C88DA")
    axes[0].plot(threshold_df["threshold"], threshold_df["mcc"], label="MCC", color="#60A860")
    axes[0].set_xlabel("Threshold")
    axes[0].set_ylabel("Score")
    axes[0].set_title(f"{title}: score trade-offs")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(threshold_df["threshold"], threshold_df["sensitivity"], label="Sensitivity", color="#D65F5F")
    axes[1].plot(threshold_df["threshold"], threshold_df["specificity"], label="Specificity", color="#5C88DA")
    axes[1].plot(threshold_df["threshold"], threshold_df["youden_j"], label="Youden J", color="#60A860")
    axes[1].set_xlabel("Threshold")
    axes[1].set_ylabel("Score")
    axes[1].set_title(f"{title}: sensitivity/specificity")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(config.figure_dir / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_group_probability_distribution(
    group_pred_df: pd.DataFrame,
    config: ProjectConfig,
    filename: str,
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.kdeplot(data=group_pred_df, x="prob", hue="label", common_norm=False, fill=True, alpha=0.3, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Aggregated CVD probability")
    ax.set_ylabel("Density")
    ax.legend(labels=["Non-CVD", "CVD"])
    plt.tight_layout()
    plt.savefig(config.figure_dir / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fit_temperature_scaler(logits: Sequence[float], labels: Sequence[int], max_iter: int = 100) -> float:
    logits_tensor = torch.tensor(np.asarray(logits, dtype=np.float32))
    labels_tensor = torch.tensor(np.asarray(labels, dtype=np.float32))
    log_temperature = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")
    loss_fn = nn.BCEWithLogitsLoss()

    def closure() -> torch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        temperature = torch.exp(log_temperature)
        loss = loss_fn(logits_tensor / temperature, labels_tensor)
        loss.backward()
        return loss

    optimizer.step(closure)
    temperature = float(torch.exp(log_temperature).detach().cpu().item())
    return max(temperature, 1e-3)


def apply_temperature_scaling(logits: Sequence[float], temperature: float) -> np.ndarray:
    logits_arr = np.asarray(logits, dtype=float)
    scaled_logits = logits_arr / max(temperature, 1e-6)
    return 1.0 / (1.0 + np.exp(-scaled_logits))


def build_calibration_summary(
    val_pred_df: pd.DataFrame,
    test_pred_df: pd.DataFrame,
    config: ProjectConfig,
    model_name: str,
) -> Dict[str, object]:
    if "logit" not in val_pred_df.columns or "logit" not in test_pred_df.columns:
        raise ValueError("Calibration requires logits in validation and test prediction dataframes.")

    temperature = fit_temperature_scaler(val_pred_df["logit"].values, val_pred_df["label"].values)
    calibrated_val_prob = apply_temperature_scaling(val_pred_df["logit"].values, temperature)
    calibrated_test_prob = apply_temperature_scaling(test_pred_df["logit"].values, temperature)

    calibration_summary = pd.DataFrame(
        [
            {
                "model": model_name,
                "split": "validation",
                "state": "uncalibrated",
                "brier_score": safe_brier_score(val_pred_df["label"].values, val_pred_df["prob"].values),
            },
            {
                "model": model_name,
                "split": "validation",
                "state": "temperature_scaled",
                "brier_score": safe_brier_score(val_pred_df["label"].values, calibrated_val_prob),
            },
            {
                "model": model_name,
                "split": "test",
                "state": "uncalibrated",
                "brier_score": safe_brier_score(test_pred_df["label"].values, test_pred_df["prob"].values),
            },
            {
                "model": model_name,
                "split": "test",
                "state": "temperature_scaled",
                "brier_score": safe_brier_score(test_pred_df["label"].values, calibrated_test_prob),
            },
        ]
    )
    calibration_summary["temperature"] = temperature

    calibrated_test_df = test_pred_df.copy()
    calibrated_test_df["uncalibrated_prob"] = calibrated_test_df["prob"]
    calibrated_test_df["prob"] = calibrated_test_prob
    calibrated_test_df["calibrated_prob"] = calibrated_test_prob

    calibrated_val_df = val_pred_df.copy()
    calibrated_val_df["uncalibrated_prob"] = calibrated_val_df["prob"]
    calibrated_val_df["prob"] = calibrated_val_prob
    calibrated_val_df["calibrated_prob"] = calibrated_val_prob

    return {
        "temperature": temperature,
        "summary": calibration_summary,
        "validation_predictions": calibrated_val_df,
        "test_predictions": calibrated_test_df,
    }


def save_calibration_plot(
    uncalibrated_pred_df: pd.DataFrame,
    calibrated_pred_df: pd.DataFrame,
    config: ProjectConfig,
    title: str = "Calibration Curve on the Held-Out Test Set",
    filename: str = "calibration_curve.png",
) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    for label, frame, color in (
        ("Uncalibrated", uncalibrated_pred_df, "#D65F5F"),
        ("Temperature scaled", calibrated_pred_df, "#5C88DA"),
    ):
        frac_pos, mean_pred = calibration_curve(frame["label"], frame["prob"], n_bins=8, strategy="quantile")
        ax.plot(mean_pred, frac_pos, marker="o", label=label, color=color)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    ax.set_title(title)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed positive fraction")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(config.figure_dir / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate_logits(model: nn.Module, loader: DataLoader, device: torch.device, loss_fn: nn.Module) -> Dict[str, object]:
    model.eval()
    running_loss = 0.0
    y_true: List[int] = []
    y_prob: List[float] = []
    y_logit: List[float] = []
    paths: List[str] = []

    with torch.no_grad():
        for batch in loader:
            images, labels, batch_paths = move_to_device(batch, device)
            logits = model(images).view(-1)
            loss = loss_fn(logits, labels)
            probs = torch.sigmoid(logits)

            running_loss += float(loss.item()) * len(labels)
            y_true.extend(labels.cpu().numpy().astype(int).tolist())
            y_prob.extend(probs.cpu().numpy().tolist())
            y_logit.extend(logits.cpu().numpy().tolist())
            paths.extend(batch_paths)

    y_pred = [1 if probability >= 0.5 else 0 for probability in y_prob]
    metrics = compute_metrics(y_true, y_prob, y_pred)
    metrics["loss"] = running_loss / max(len(loader.dataset), 1)
    return {
        "metrics": metrics,
        "y_true": np.array(y_true),
        "y_prob": np.array(y_prob),
        "y_logit": np.array(y_logit),
        "y_pred": np.array(y_pred),
        "paths": paths,
    }


def train_single_stage(
    model: nn.Module,
    loaders: Dict[str, DataLoader],
    device: torch.device,
    loss_fn: nn.Module,
    config: ProjectConfig,
    model_name: str,
    stage_name: str,
    epochs: int,
    learning_rate: float,
) -> Tuple[nn.Module, List[Dict[str, float]], Dict[str, object]]:
    optimizer = AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1, min_lr=1e-6)

    best_state = copy.deepcopy(model.state_dict())
    best_record = {"f1": -1.0, "loss": math.inf, "epoch": 0}
    history: List[Dict[str, float]] = []
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        train_true: List[int] = []
        train_prob: List[float] = []
        progress = tqdm(loaders["train"], desc=f"{model_name} {stage_name} epoch {epoch}/{epochs}", leave=False)
        for batch in progress:
            images, labels, _ = move_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images).view(-1)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()

            probs = torch.sigmoid(logits)
            running_loss += float(loss.item()) * len(labels)
            train_true.extend(labels.detach().cpu().numpy().astype(int).tolist())
            train_prob.extend(probs.detach().cpu().numpy().tolist())

        train_pred = [1 if probability >= 0.5 else 0 for probability in train_prob]
        train_metrics = compute_metrics(train_true, train_prob, train_pred)
        train_metrics["loss"] = running_loss / max(len(loaders["train"].dataset), 1)

        val_result = evaluate_logits(model, loaders["val"], device, loss_fn)
        val_metrics = val_result["metrics"]
        scheduler.step(val_metrics["loss"])

        record = {
            "epoch": epoch,
            "stage": stage_name,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_f1": train_metrics["f1"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_f1": val_metrics["f1"],
            "val_roc_auc": val_metrics["roc_auc"],
        }
        history.append(record)

        improved = False
        if val_metrics["f1"] > best_record["f1"] + 1e-6:
            improved = True
        elif abs(val_metrics["f1"] - best_record["f1"]) <= 1e-6 and val_metrics["loss"] < best_record["loss"]:
            improved = True

        if improved:
            best_record = {"f1": val_metrics["f1"], "loss": val_metrics["loss"], "epoch": epoch}
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= config.patience:
                break

    model.load_state_dict(best_state)
    return model, history, best_record


def plot_training_curves(history: List[Dict[str, float]], model_name: str, config: ProjectConfig) -> None:
    history_df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history_df["epoch"], history_df["train_accuracy"], marker="o", label="Train")
    axes[0].plot(history_df["epoch"], history_df["val_accuracy"], marker="o", label="Validation")
    axes[0].set_title(f"{model_name} Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history_df["epoch"], history_df["train_loss"], marker="o", label="Train")
    axes[1].plot(history_df["epoch"], history_df["val_loss"], marker="o", label="Validation")
    axes[1].set_title(f"{model_name} Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(config.figure_dir / f"{model_name.lower()}_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def train_model(
    model_name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    config: ProjectConfig,
    device: torch.device,
) -> Dict[str, object]:
    loaders = build_dataloaders(train_df, val_df, None, model_name, config)
    model = build_model(model_name).to(device)
    pos_weight = torch.tensor(
        [(train_df["label"] == 0).sum() / max((train_df["label"] == 1).sum(), 1)],
        dtype=torch.float32,
        device=device,
    )
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    all_history: List[Dict[str, float]] = []
    stage_records: List[Dict[str, object]] = []

    if model_name == "BaselineCNN":
        set_trainable_stage(model, model_name, "full")
        model, stage_history, best_record = train_single_stage(
            model=model,
            loaders=loaders,
            device=device,
            loss_fn=loss_fn,
            config=config,
            model_name=model_name,
            stage_name="baseline",
            epochs=config.baseline_epochs,
            learning_rate=config.baseline_lr,
        )
        all_history.extend(stage_history)
        stage_records.append({"stage": "baseline", **best_record})
    else:
        set_trainable_stage(model, model_name, "head")
        model, head_history, head_record = train_single_stage(
            model=model,
            loaders=loaders,
            device=device,
            loss_fn=loss_fn,
            config=config,
            model_name=model_name,
            stage_name="head",
            epochs=config.transfer_head_epochs,
            learning_rate=config.head_lr,
        )
        all_history.extend(head_history)
        stage_records.append({"stage": "head", **head_record})

        if config.transfer_finetune_epochs > 0:
            set_trainable_stage(model, model_name, "finetune")
            model, finetune_history, finetune_record = train_single_stage(
                model=model,
                loaders=loaders,
                device=device,
                loss_fn=loss_fn,
                config=config,
                model_name=model_name,
                stage_name="finetune",
                epochs=config.transfer_finetune_epochs,
                learning_rate=config.finetune_lr,
            )
            if all_history:
                offset = max(item["epoch"] for item in all_history)
                for item in finetune_history:
                    item["epoch"] += offset
            all_history.extend(finetune_history)
            stage_records.append({"stage": "finetune", **finetune_record})

    plot_training_curves(all_history, model_name, config)

    checkpoint_path = config.checkpoint_dir / f"{model_name.lower()}.pt"
    torch.save(model.state_dict(), checkpoint_path)
    val_eval = evaluate_logits(model, loaders["val"], device, loss_fn)
    val_metrics = val_eval["metrics"]

    history_df = pd.DataFrame(all_history)
    history_df.to_csv(config.analysis_dir / f"{model_name.lower()}_history.csv", index=False)

    return {
        "model_name": model_name,
        "model": model,
        "history": history_df,
        "stage_records": pd.DataFrame(stage_records),
        "val_metrics": val_metrics,
        "checkpoint_path": checkpoint_path,
    }


def run_experiments(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    config: ProjectConfig,
    device: Optional[torch.device] = None,
    model_names: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    device = device or get_device()
    model_names = model_names or (["MobileNetV2", "ResNet50", "ResNet101"] if config.benchmark_mode else ["BaselineCNN", "MobileNetV2", "EfficientNetB0", "ResNet50"])
    results: List[Dict[str, object]] = []
    models: Dict[str, nn.Module] = {}
    histories: Dict[str, pd.DataFrame] = {}
    stages: Dict[str, pd.DataFrame] = {}
    validation_predictions: Dict[str, pd.DataFrame] = {}
    validation_group_predictions: Dict[str, pd.DataFrame] = {}
    threshold_tables: Dict[str, pd.DataFrame] = {}
    selected_thresholds: Dict[str, pd.DataFrame] = {}
    aggregation_choices: Dict[str, str] = {}
    image_summary_rows: List[Dict[str, object]] = []
    group_summary_rows: List[Dict[str, object]] = []
    threshold_summary_rows: List[pd.DataFrame] = []
    aggregation_summary_rows: List[pd.DataFrame] = []

    for model_name in model_names:
        result = train_model(model_name, train_df, val_df, config, device)
        models[model_name] = result["model"]
        histories[model_name] = result["history"]
        stages[model_name] = result["stage_records"]
        val_pred_df = collect_predictions(result["model"], val_df, model_name, config, device)
        validation_predictions[model_name] = val_pred_df
        val_pred_df.to_csv(config.analysis_dir / f"{model_name.lower()}_validation_predictions.csv", index=False)

        image_threshold_df, image_selected_df = summarize_prediction_level(
            val_pred_df,
            config,
            split_name="validation",
            model_name=model_name,
            level_name="image",
        )
        threshold_tables[f"{model_name}_image"] = image_threshold_df
        selected_thresholds[f"{model_name}_image"] = image_selected_df
        image_threshold_df.to_csv(config.analysis_dir / f"{model_name.lower()}_image_thresholds.csv", index=False)

        group_strategy_df, group_threshold_map = compare_group_aggregation_strategies(val_pred_df, config, split_name="validation")
        aggregation_summary_rows.append(group_strategy_df.assign(model=model_name))
        group_strategy = choose_group_aggregation_strategy(group_strategy_df)
        aggregation_choices[model_name] = group_strategy

        group_pred_df = aggregate_predictions_by_group(val_pred_df, aggregation=group_strategy, threshold=0.5)
        validation_group_predictions[model_name] = group_pred_df
        group_pred_df.to_csv(config.analysis_dir / f"{model_name.lower()}_validation_group_predictions_{group_strategy}.csv", index=False)
        save_group_probability_distribution(
            group_pred_df,
            config,
            filename=f"{model_name.lower()}_group_probability_distribution.png",
            title=f"{model_name}: validation group probabilities ({group_strategy})",
        )

        group_threshold_df, group_selected_df = summarize_prediction_level(
            group_pred_df,
            config,
            split_name="validation",
            model_name=model_name,
            level_name=f"group_{group_strategy}",
        )
        threshold_tables[f"{model_name}_group"] = group_threshold_df
        selected_thresholds[f"{model_name}_group"] = group_selected_df
        group_threshold_df.to_csv(config.analysis_dir / f"{model_name.lower()}_group_thresholds_{group_strategy}.csv", index=False)

        image_default_metrics = compute_metrics(val_pred_df["label"].values, val_pred_df["prob"].values, threshold=0.5)
        group_default_metrics = compute_metrics(group_pred_df["label"].values, group_pred_df["prob"].values, threshold=0.5)
        image_max_f1 = image_selected_df.loc[image_selected_df["policy"] == "max_f1"].iloc[0]
        group_max_f1 = group_selected_df.loc[group_selected_df["policy"] == "max_f1"].iloc[0]

        image_summary_rows.append(
            {
                "model": model_name,
                "level": "image",
                "threshold_policy": "default_0.5",
                **image_default_metrics,
            }
        )
        image_summary_rows.append(
            {
                "model": model_name,
                "level": "image",
                "threshold_policy": "max_f1",
                **image_max_f1.to_dict(),
            }
        )
        group_summary_rows.append(
            {
                "model": model_name,
                "level": f"group_{group_strategy}",
                "aggregation": group_strategy,
                "threshold_policy": "default_0.5",
                **group_default_metrics,
            }
        )
        group_summary_rows.append(
            {
                "model": model_name,
                "level": f"group_{group_strategy}",
                "aggregation": group_strategy,
                "threshold_policy": "max_f1",
                **group_max_f1.to_dict(),
            }
        )

        threshold_summary_rows.append(image_selected_df.assign(model=model_name, aggregation="image"))
        threshold_summary_rows.append(group_selected_df.assign(model=model_name, aggregation=group_strategy))
        save_threshold_tuning_plot(
            image_threshold_df,
            config,
            title=f"{model_name} validation image thresholds",
            filename=f"{model_name.lower()}_image_thresholds.png",
        )
        save_threshold_tuning_plot(
            group_threshold_df,
            config,
            title=f"{model_name} validation group thresholds ({group_strategy})",
            filename=f"{model_name.lower()}_group_thresholds.png",
        )

        results.append(
            {
                "model": model_name,
                "image_accuracy": image_default_metrics["accuracy"],
                "image_precision": image_default_metrics["precision"],
                "image_recall": image_default_metrics["recall"],
                "image_f1": image_max_f1["f1"],
                "image_roc_auc": image_default_metrics["roc_auc"],
                "image_auprc": image_default_metrics["auprc"],
                "image_balanced_accuracy": image_max_f1["balanced_accuracy"],
                "image_mcc": image_max_f1["mcc"],
                "image_brier_score": image_default_metrics["brier_score"],
                "group_aggregation": group_strategy,
                "group_f1_threshold": group_max_f1["threshold"],
                "group_accuracy": group_default_metrics["accuracy"],
                "group_precision": group_default_metrics["precision"],
                "group_recall": group_default_metrics["recall"],
                "group_specificity": group_default_metrics["specificity"],
                "group_f1": group_max_f1["f1"],
                "group_roc_auc": group_default_metrics["roc_auc"],
                "group_auprc": group_default_metrics["auprc"],
                "group_balanced_accuracy": group_max_f1["balanced_accuracy"],
                "group_mcc": group_max_f1["mcc"],
                "group_brier_score": group_default_metrics["brier_score"],
            }
        )

    if config.split_strategy == "image_stratified":
        ranking_columns = ["image_roc_auc", "image_auprc", "image_f1", "image_accuracy"]
    else:
        ranking_columns = ["group_roc_auc", "group_auprc", "group_f1", "image_roc_auc"]
    results_df = pd.DataFrame(results).sort_values(
        ranking_columns,
        ascending=[False] * len(ranking_columns),
    ).reset_index(drop=True)
    results_df.to_csv(config.output_dir / "results_summary.csv", index=False)
    save_model_comparison_figure(results_df, config)
    validation_image_summary = pd.DataFrame(image_summary_rows)
    validation_group_summary = pd.DataFrame(group_summary_rows)
    threshold_summary = pd.concat(threshold_summary_rows, ignore_index=True)
    aggregation_summary = pd.concat(aggregation_summary_rows, ignore_index=True)
    validation_image_summary.to_csv(config.output_dir / "validation_image_summary.csv", index=False)
    validation_group_summary.to_csv(config.output_dir / "validation_group_summary.csv", index=False)
    threshold_summary.to_csv(config.output_dir / "threshold_summary.csv", index=False)
    aggregation_summary.to_csv(config.output_dir / "group_aggregation_summary.csv", index=False)

    best_model_name = results_df.iloc[0]["model"]
    return {
        "device": device,
        "results_df": results_df,
        "models": models,
        "histories": histories,
        "stages": stages,
        "best_model_name": best_model_name,
        "best_model": models[best_model_name],
        "validation_predictions": validation_predictions,
        "validation_group_predictions": validation_group_predictions,
        "threshold_tables": threshold_tables,
        "selected_thresholds": selected_thresholds,
        "aggregation_choices": aggregation_choices,
        "validation_image_summary": validation_image_summary,
        "validation_group_summary": validation_group_summary,
        "threshold_summary": threshold_summary,
        "aggregation_summary": aggregation_summary,
    }


def run_preprocessing_search(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    model_name: str,
    config: ProjectConfig,
    presets: Sequence[str],
    device: Optional[torch.device] = None,
) -> pd.DataFrame:
    device = device or get_device()
    rows: List[Dict[str, object]] = []
    for preset in presets:
        trial_config = copy.deepcopy(config)
        trial_config.preprocessing_preset = preset
        trial_result = run_experiments(train_df, val_df, trial_config, device=device, model_names=[model_name])
        best_row = trial_result["results_df"].iloc[0].to_dict()
        best_row["preprocessing_preset"] = preset
        rows.append(best_row)
    summary_df = pd.DataFrame(rows).sort_values(
        ["image_roc_auc", "image_auprc", "image_f1", "image_accuracy"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)
    summary_df.to_csv(config.output_dir / "preprocessing_comparison.csv", index=False)
    return summary_df


def run_augmentation_search(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    model_name: str,
    config: ProjectConfig,
    presets: Sequence[str],
    device: Optional[torch.device] = None,
) -> pd.DataFrame:
    device = device or get_device()
    rows: List[Dict[str, object]] = []
    for preset in presets:
        trial_config = copy.deepcopy(config)
        trial_config.augmentation_preset = preset
        trial_result = run_experiments(train_df, val_df, trial_config, device=device, model_names=[model_name])
        best_row = trial_result["results_df"].iloc[0].to_dict()
        best_row["augmentation_preset"] = preset
        rows.append(best_row)
    summary_df = pd.DataFrame(rows).sort_values(
        ["image_roc_auc", "image_auprc", "image_f1", "image_accuracy"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)
    summary_df.to_csv(config.output_dir / "augmentation_comparison.csv", index=False)
    return summary_df


def save_model_comparison_figure(results_df: pd.DataFrame, config: ProjectConfig) -> None:
    if config.split_strategy == "image_stratified":
        value_vars = ["image_accuracy", "image_f1", "image_roc_auc", "image_auprc", "image_balanced_accuracy"]
        title = "Benchmark Validation Model Comparison"
    else:
        value_vars = ["group_roc_auc", "group_auprc", "group_f1", "group_balanced_accuracy", "group_mcc"]
        title = "Group-Aware Validation Model Comparison"
    plot_df = results_df.melt(id_vars="model", value_vars=value_vars, var_name="metric", value_name="score")
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.barplot(data=plot_df, x="model", y="score", hue="metric", ax=ax)
    ax.set_ylim(min(-0.1, float(plot_df["score"].min()) - 0.05), 1.05)
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("Score")
    plt.tight_layout()
    plt.savefig(config.figure_dir / FIGURE_NAMES["model_comparison"], dpi=150, bbox_inches="tight")
    plt.close(fig)


def collect_predictions(
    model: nn.Module,
    dataframe: pd.DataFrame,
    model_name: str,
    config: ProjectConfig,
    device: torch.device,
) -> pd.DataFrame:
    loader = build_eval_loader(dataframe, model_name, config)
    loss_fn = nn.BCEWithLogitsLoss()
    eval_result = evaluate_logits(model, loader, device, loss_fn)
    return build_prediction_dataframe(
        dataframe,
        eval_result["y_prob"],
        threshold=0.5,
        logits=eval_result["y_logit"],
    )


def evaluate_on_test(
    model: nn.Module,
    model_name: str,
    test_df: pd.DataFrame,
    config: ProjectConfig,
    device: torch.device,
    threshold: float = 0.5,
) -> Dict[str, object]:
    loader = build_eval_loader(test_df, model_name, config)
    loss_fn = nn.BCEWithLogitsLoss()
    eval_result = evaluate_logits(model, loader, device, loss_fn)
    pred_df = build_prediction_dataframe(
        test_df,
        eval_result["y_prob"],
        threshold=threshold,
        logits=eval_result["y_logit"],
    )
    pred_df.to_csv(config.analysis_dir / "test_predictions.csv", index=False)
    report = classification_report(pred_df["label"], pred_df["pred"], target_names=["Non-CVD", "CVD"], zero_division=0)
    return {
        "metrics": compute_metrics(pred_df["label"].values, pred_df["prob"].values, threshold=threshold),
        "predictions": pred_df,
        "classification_report": report,
    }


def save_confusion_matrix(pred_df: pd.DataFrame, model_name: str, config: ProjectConfig) -> np.ndarray:
    matrix = confusion_matrix(pred_df["label"], pred_df["pred"])
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred: Non-CVD", "Pred: CVD"],
        yticklabels=["True: Non-CVD", "True: CVD"],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix: {model_name} (Test)")
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.tight_layout()
    plt.savefig(config.figure_dir / FIGURE_NAMES["confusion_matrix"], dpi=150, bbox_inches="tight")
    plt.close(fig)
    return matrix


def save_roc_curve(pred_df: pd.DataFrame, model_name: str, config: ProjectConfig) -> float:
    auc_value = roc_auc_score(pred_df["label"], pred_df["prob"])
    fpr, tpr, _ = roc_curve(pred_df["label"], pred_df["prob"])
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, label=f"{model_name} (AUC = {auc_value:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
    ax.set_title("ROC Curve on the Held-Out Test Set")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(config.figure_dir / FIGURE_NAMES["roc_curve"], dpi=150, bbox_inches="tight")
    plt.close(fig)
    return auc_value


def save_pr_curve(pred_df: pd.DataFrame, model_name: str, config: ProjectConfig) -> float:
    auprc_value = average_precision_score(pred_df["label"], pred_df["prob"])
    precision, recall, _ = precision_recall_curve(pred_df["label"], pred_df["prob"])
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, lw=2, label=f"{model_name} (AUPRC = {auprc_value:.3f})")
    ax.set_title("Precision-Recall Curve on the Held-Out Test Set")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(config.figure_dir / FIGURE_NAMES["pr_curve"], dpi=150, bbox_inches="tight")
    plt.close(fig)
    return auprc_value


def save_error_analysis(pred_df: pd.DataFrame, config: ProjectConfig, model_name: str, n_show: int = 6) -> Dict[str, pd.DataFrame]:
    fp_df = pred_df[(pred_df["label"] == 0) & (pred_df["pred"] == 1)].sort_values("prob", ascending=False)
    fn_df = pred_df[(pred_df["label"] == 1) & (pred_df["pred"] == 0)].sort_values("prob", ascending=True)
    subsets = {
        "false_positives": fp_df,
        "false_negatives": fn_df,
        "true_positives": pred_df[(pred_df["label"] == 1) & (pred_df["pred"] == 1)].sort_values("prob", ascending=False),
        "true_negatives": pred_df[(pred_df["label"] == 0) & (pred_df["pred"] == 0)].sort_values("prob", ascending=True),
    }

    fig, axes = plt.subplots(2, n_show, figsize=(3 * n_show, 6.2))
    for row_index, (name, subset) in enumerate((("false_positives", fp_df), ("false_negatives", fn_df))):
        display_df = subset.head(n_show)
        for col_index in range(n_show):
            ax = axes[row_index, col_index]
            ax.axis("off")
            if col_index >= len(display_df):
                continue
            record = display_df.iloc[col_index]
            with Image.open(resolve_repo_path(record["path"], config)) as image:
                image = image.convert("RGB").resize((config.image_size, config.image_size))
                ax.imshow(image)
            ax.set_title(
                f"{name.replace('_', ' ').title()}\np={record['prob']:.3f}\n{record['filename']}",
                fontsize=8,
            )
    plt.tight_layout()
    plt.savefig(config.figure_dir / "misclassified_examples.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, subset, title, color in (
        (axes[0], fp_df, "False Positive Scores", "#E27C6A"),
        (axes[1], fn_df, "False Negative Scores", "#5C88DA"),
    ):
        if not subset.empty:
            ax.hist(subset["prob"], bins=12, color=color, edgecolor="black")
        ax.axvline(0.5, linestyle="--", color="black")
        ax.set_title(title)
        ax.set_xlabel("Predicted CVD Probability")
        ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(config.figure_dir / FIGURE_NAMES["error_confidence"], dpi=150, bbox_inches="tight")
    plt.close(fig)

    for key, frame in subsets.items():
        frame.to_csv(config.analysis_dir / f"{key}.csv", index=False)
    return subsets


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self.forward_handle = target_layer.register_forward_hook(self._forward_hook)
        self.backward_handle = target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, _module: nn.Module, _inputs: Tuple[torch.Tensor], output: torch.Tensor) -> None:
        self.activations = output.detach()

    def _backward_hook(self, _module: nn.Module, _grad_input: Tuple[torch.Tensor], grad_output: Tuple[torch.Tensor]) -> None:
        self.gradients = grad_output[0].detach()

    def generate(self, inputs: torch.Tensor) -> np.ndarray:
        self.model.zero_grad(set_to_none=True)
        output = self.model(inputs).view(-1)
        score = output
        score.sum().backward(retain_graph=True)
        assert self.activations is not None
        assert self.gradients is not None
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam_map = (weights * self.activations).sum(dim=1).relu()
        cam_map = cam_map.squeeze().cpu().numpy()
        cam_map = cam_map - cam_map.min()
        cam_map = cam_map / (cam_map.max() + 1e-8)
        return cam_map

    def close(self) -> None:
        self.forward_handle.remove()
        self.backward_handle.remove()


def find_last_conv_layer(model: nn.Module) -> nn.Module:
    for module in reversed(list(model.modules())):
        if isinstance(module, nn.Conv2d):
            return module
    raise ValueError("No Conv2d layer found for Grad-CAM.")


def tensor_to_display_image(tensor: torch.Tensor, model_name: str) -> np.ndarray:
    image = tensor.detach().cpu().permute(1, 2, 0).numpy()
    if model_name == "MobileNetV2":
        preset = MobileNet_V2_Weights.DEFAULT.transforms()
        mean = np.array(preset.mean)
        std = np.array(preset.std)
        image = image * std + mean
    elif model_name == "EfficientNetB0":
        preset = EfficientNet_B0_Weights.DEFAULT.transforms()
        mean = np.array(preset.mean)
        std = np.array(preset.std)
        image = image * std + mean
    elif model_name in {"ResNet50", "ResNet101"}:
        preset = ResNet50_Weights.DEFAULT.transforms()
        mean = np.array(preset.mean)
        std = np.array(preset.std)
        image = image * std + mean
    image = np.clip(image, 0, 1)
    return image


def overlay_heatmap(image: np.ndarray, cam_map: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    heatmap = Image.fromarray(np.uint8(cam_map * 255)).resize((image.shape[1], image.shape[0]))
    heatmap_array = np.asarray(heatmap) / 255.0
    color_map = cm.jet(heatmap_array)[..., :3]
    blended = (1 - alpha) * image + alpha * color_map
    return np.clip(blended, 0, 1)


def save_gradcam_panel(
    model: nn.Module,
    model_name: str,
    pred_df: pd.DataFrame,
    config: ProjectConfig,
    n_each: int = 2,
) -> None:
    train_transform, eval_transform = get_model_transforms(model_name, config)
    _ = train_transform
    categories = {
        "TP": pred_df[(pred_df["label"] == 1) & (pred_df["pred"] == 1)].sort_values("prob", ascending=False).head(n_each),
        "TN": pred_df[(pred_df["label"] == 0) & (pred_df["pred"] == 0)].sort_values("prob", ascending=True).head(n_each),
        "FP": pred_df[(pred_df["label"] == 0) & (pred_df["pred"] == 1)].sort_values("prob", ascending=False).head(n_each),
        "FN": pred_df[(pred_df["label"] == 1) & (pred_df["pred"] == 0)].sort_values("prob", ascending=True).head(n_each),
    }
    target_layer = find_last_conv_layer(model)
    gradcam = GradCAM(model, target_layer)

    fig, axes = plt.subplots(4, n_each * 2, figsize=(4 * n_each, 12))
    device = next(model.parameters()).device
    for row_index, (label, subset) in enumerate(categories.items()):
        for col_index in range(n_each * 2):
            axes[row_index, col_index].axis("off")
        if subset.empty:
            continue
        for item_index, (_, record) in enumerate(subset.reset_index(drop=True).iterrows()):
            with Image.open(resolve_repo_path(record["path"], config)) as image:
                image = image.convert("RGB")
                input_tensor = eval_transform(image).unsqueeze(0).to(device)
            model.eval()
            cam_map = gradcam.generate(input_tensor)
            display_image = tensor_to_display_image(input_tensor.squeeze(0), model_name)
            overlay = overlay_heatmap(display_image, cam_map)

            axes[row_index, 2 * item_index].imshow(display_image)
            axes[row_index, 2 * item_index].set_title(f"{label} original\np={record['prob']:.3f}", fontsize=8)
            axes[row_index, 2 * item_index + 1].imshow(overlay)
            axes[row_index, 2 * item_index + 1].set_title("Grad-CAM", fontsize=8)
        axes[row_index, 0].set_ylabel(label, rotation=0, labelpad=25, fontsize=10, va="center")

    plt.tight_layout()
    plt.savefig(config.figure_dir / FIGURE_NAMES["gradcam"], dpi=150, bbox_inches="tight")
    plt.close(fig)
    gradcam.close()


def describe_limitations() -> List[str]:
    return [
        "The dataset contains only 100 cattle, so image-level sample counts overstate the amount of independent evidence.",
        "Full subject IDs are available only for the structured positive subset; the IM-number grouping for the remaining files is a conservative proxy, not a confirmed animal identifier.",
        "Ten exact duplicate clusters appear under conflicting class labels, so those images were removed rather than treated as reliable evidence.",
        "The evaluation uses a single cleaned split from one dataset source and does not provide external validation on an independent cattle cohort.",
        "The model outputs image-level classifications associated with CVD status and should be framed as screening-support research, not clinical diagnosis.",
    ]


def build_report_sections(
    best_model_name: str,
    results_df: pd.DataFrame,
    test_metrics: Dict[str, float],
    config: ProjectConfig,
) -> Dict[str, str]:
    best_row = results_df.loc[results_df["model"] == best_model_name].iloc[0]
    if config.split_strategy == "image_stratified":
        methodology = (
            "The benchmark workflow audits duplicate conflicts, removes exact duplicates that appear under opposing labels, "
            "retains same-label repeats, and uses a stratified image-level 70/15/15 split to match a benchmark-oriented setup under limited compute. "
            f"The best recipe uses {config.preprocessing_preset.upper()} preprocessing, augmentation preset {config.augmentation_preset}, "
            "ImageNet initialization, head-only training followed by shallow fine-tuning, and validation-tuned operating thresholds."
        )
        results = (
            f"On validation data, {best_model_name} achieved image-level accuracy {best_row['image_accuracy']:.3f}, "
            f"F1-score {best_row['image_f1']:.3f}, ROC-AUC {best_row['image_roc_auc']:.3f}, and AUPRC {best_row['image_auprc']:.3f}. "
            f"On the held-out test set, the selected benchmark model reached accuracy {test_metrics['accuracy']:.3f}, precision {test_metrics['precision']:.3f}, "
            f"recall {test_metrics['recall']:.3f}, F1-score {test_metrics['f1']:.3f}, ROC-AUC {test_metrics['roc_auc']:.3f}, and AUPRC {test_metrics['auprc']:.3f}."
        )
        discussion = (
            "The benchmark-oriented configuration improves the validation benchmark materially relative to the stricter leakage-aware workflow, "
            "but the results remain a dataset-specific image classification benchmark rather than evidence of clinical performance."
        )
    else:
        methodology = (
            "The pipeline first audits the dataset, removes exact duplicates and cross-label conflicts, assigns explicit cattle groups where filenames expose subject IDs, "
            "and assigns conservative proxy groups to IM-sequence filenames before performing a group-aware 70/15/15 split. "
            "A baseline CNN, MobileNetV2, EfficientNetB0, and ResNet50 are then trained under the same split and evaluated with image-level and group-level metrics, validation-based threshold selection, and held-out test reporting."
        )
        results = (
            f"On group-aware validation data, {best_model_name} achieved the strongest group-level AUROC ({best_row['group_roc_auc']:.3f}), "
            f"group-level AUPRC ({best_row['group_auprc']:.3f}), and group-level F1-score ({best_row['group_f1']:.3f}) among the compared models. "
            f"On the held-out test set, the selected model reached accuracy {test_metrics['accuracy']:.3f}, precision {test_metrics['precision']:.3f}, "
            f"recall {test_metrics['recall']:.3f}, F1-score {test_metrics['f1']:.3f}, ROC-AUC {test_metrics['roc_auc']:.3f}, and AUPRC {test_metrics['auprc']:.3f}."
        )
        discussion = (
            "The experiments indicate that the retinal images contain learnable signal associated with CVD status, but the dataset structure imposes strong methodological caveats. "
            "Performance should be interpreted as evidence of screening-support potential inside this dataset rather than evidence of robust clinical generalisation."
        )
    return {
        "introduction": (
            "This project investigates binary classification of cattle retinal images associated with cardiovascular disease (CVD) status. "
            "The objective is to optimize a practical deep learning benchmark under limited compute while keeping the task framed as classification of retinal images associated with CVD status."
        ),
        "methodology": methodology,
        "results": results,
        "discussion": discussion,
        "conclusion": (
            "A compact transfer-learning workflow centered on ResNet-style backbones can deliver a substantially stronger retinal-image benchmark under limited compute. "
            "Further gains would likely require tighter paper-matching details, larger sweeps, or external data rather than more repository complexity."
        ),
    }


def save_report_sections(report_sections: Dict[str, str], config: ProjectConfig) -> Path:
    report_path = config.output_dir / "report_ready_sections.md"
    lines = []
    for section_name, body in report_sections.items():
        title = section_name.replace("_", " ").title()
        lines.append(f"## {title}\n")
        lines.append(body)
        lines.append("")
    report_path.write_text("\n".join(lines).strip() + "\n")
    return report_path


def run_full_project(
    config: ProjectConfig,
    model_names: Optional[Sequence[str]] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    set_seed(config.seed)
    config.ensure_dirs()
    device = device or get_device()

    audit = run_dataset_audit(config)
    experiments = run_experiments(audit["train_df"], audit["val_df"], config, device=device, model_names=model_names)
    best_model_name = experiments["best_model_name"]
    best_model = experiments["best_model"]
    final_threshold_policy = "max_accuracy" if config.split_strategy == "image_stratified" else config.final_threshold_policy
    selected_image_thresholds = experiments["selected_thresholds"][f"{best_model_name}_image"]
    selected_group_thresholds = experiments["selected_thresholds"][f"{best_model_name}_group"]
    final_image_policy = get_selected_policy_row(selected_image_thresholds, final_threshold_policy)
    final_group_policy = get_selected_policy_row(selected_group_thresholds, final_threshold_policy)
    final_group_aggregation = experiments["aggregation_choices"][best_model_name]

    validation_pred_df = experiments["validation_predictions"][best_model_name]
    validation_group_pred_df = experiments["validation_group_predictions"][best_model_name]
    validation_locked_image = apply_selected_thresholds(validation_pred_df, selected_image_thresholds)
    validation_locked_group = apply_selected_thresholds(validation_group_pred_df, selected_group_thresholds)
    validation_locked_image.to_csv(config.output_dir / "validation_threshold_policy_metrics.csv", index=False)
    validation_locked_group.to_csv(config.output_dir / "validation_group_threshold_policy_metrics.csv", index=False)

    test_eval = evaluate_on_test(
        best_model,
        best_model_name,
        audit["test_df"],
        config,
        device,
        threshold=float(final_image_policy["threshold"]),
    )
    save_confusion_matrix(test_eval["predictions"], best_model_name, config)
    save_roc_curve(test_eval["predictions"], best_model_name, config)
    save_pr_curve(test_eval["predictions"], best_model_name, config)

    test_group_pred_df = aggregate_predictions_by_group(
        test_eval["predictions"],
        aggregation=final_group_aggregation,
        threshold=float(final_group_policy["threshold"]),
    )
    test_group_pred_df.to_csv(config.output_dir / "test_group_predictions.csv", index=False)
    test_group_metrics = compute_metrics(
        test_group_pred_df["label"].values,
        test_group_pred_df["prob"].values,
        threshold=float(final_group_policy["threshold"]),
    )
    pd.DataFrame([test_eval["metrics"]]).to_csv(config.output_dir / "test_image_summary.csv", index=False)
    pd.DataFrame([{"aggregation": final_group_aggregation, **test_group_metrics}]).to_csv(
        config.output_dir / "test_group_summary.csv",
        index=False,
    )

    error_subsets = save_error_analysis(test_eval["predictions"], config, best_model_name)
    save_gradcam_panel(best_model, best_model_name, test_eval["predictions"], config)
    save_group_probability_distribution(
        test_group_pred_df,
        config,
        filename=FIGURE_NAMES["group_probability_distribution"],
        title=f"{best_model_name}: test group probabilities ({final_group_aggregation})",
    )

    final_results = experiments["results_df"].copy()
    test_row = {
        "model": f"{best_model_name} (test)",
        "image_accuracy": test_eval["metrics"]["accuracy"],
        "image_precision": test_eval["metrics"]["precision"],
        "image_recall": test_eval["metrics"]["recall"],
        "image_f1": test_eval["metrics"]["f1"],
        "image_roc_auc": test_eval["metrics"]["roc_auc"],
        "image_auprc": test_eval["metrics"]["auprc"],
        "image_balanced_accuracy": test_eval["metrics"]["balanced_accuracy"],
        "image_mcc": test_eval["metrics"]["mcc"],
        "image_brier_score": test_eval["metrics"]["brier_score"],
        "group_aggregation": final_group_aggregation,
        "group_f1_threshold": float(final_group_policy["threshold"]),
        "group_accuracy": test_group_metrics["accuracy"],
        "group_precision": test_group_metrics["precision"],
        "group_recall": test_group_metrics["recall"],
        "group_specificity": test_group_metrics["specificity"],
        "group_f1": test_group_metrics["f1"],
        "group_roc_auc": test_group_metrics["roc_auc"],
        "group_auprc": test_group_metrics["auprc"],
        "group_balanced_accuracy": test_group_metrics["balanced_accuracy"],
        "group_mcc": test_group_metrics["mcc"],
        "group_brier_score": test_group_metrics["brier_score"],
    }
    final_results = pd.concat([final_results, pd.DataFrame([test_row])], ignore_index=True)
    final_results.to_csv(config.output_dir / "final_results_summary.csv", index=False)

    threshold_decision_summary = pd.DataFrame(
        [
            {
                "model": best_model_name,
                "level": "image",
                "policy": final_threshold_policy,
                "threshold": float(final_image_policy["threshold"]),
            },
            {
                "model": best_model_name,
                "level": f"group_{final_group_aggregation}",
                "policy": final_threshold_policy,
                "threshold": float(final_group_policy["threshold"]),
            },
        ]
    )
    threshold_decision_summary.to_csv(config.output_dir / "final_threshold_decisions.csv", index=False)

    report_sections = build_report_sections(best_model_name, experiments["results_df"], test_eval["metrics"], config)
    report_path = save_report_sections(report_sections, config)

    return {
        "config": config,
        "device": device,
        "audit": audit,
        "experiments": experiments,
        "test_eval": test_eval,
        "test_group_predictions": test_group_pred_df,
        "test_group_metrics": test_group_metrics,
        "final_results": final_results,
        "error_subsets": error_subsets,
        "report_sections": report_sections,
        "report_path": report_path,
        "limitations": describe_limitations(),
    }
