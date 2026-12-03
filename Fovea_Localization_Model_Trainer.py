# -*- coding: utf-8 -*-
"""
Fovea Localization Training and Evaluation Framework (revised)

Required Excel columns:
    type
    imid
    image_path
    image_size_x
    image_size_y
    fovea_x
    fovea_y

The fovea columns may be omitted for a prediction-only evaluation table.

Coordinate convention:
    x_norm = fovea_x / image_size_x
    y_norm = fovea_y / image_size_y

Training example:
    python Fovea_Localization_Model_Trainer_revised.py \
        --mode train \
        --excel_path fovea_info.xlsx \
        --retfound_root /path/to/RetFound \
        --pretrained_path /path/to/retfound_dinov3.pth \
        --model_arch dinov3_vitl16 \
        --optimizer adamw \
        --gpu_id 1 \
        --lr 1e-4 \
        --batch_size 16 \
        --epochs 200

Resume example (the output directory follows the checkpoint):
    python Fovea_Localization_Model_Trainer_revised.py \
        --mode train \
        --excel_path fovea_info.xlsx \
        --checkpoint_path /path/to/last_model.pth \
        --epochs 300 \
        --gpu_id 1

Evaluation example on an independent test set:
    python Fovea_Localization_Model_Trainer_revised.py \
        --mode evaluate \
        --excel_path external_test_info.xlsx \
        --checkpoint_path /path/to/best_model.pth \
        --gpu_id 0

Freeze the RETFound backbone and train only the localization head:
    python Fovea_Localization_Model_Trainer_revised.py \
        --mode train \
        --excel_path fovea_info.xlsx \
        --freeze_backbone \
        --lr 1e-3 \
        --epochs 50

Fine-tune only the last 4 Transformer blocks of the backbone:
    python Fovea_Localization_Model_Trainer_revised.py \
        --mode train \
        --excel_path fovea_info.xlsx \
        --train_last_n_blocks 4 \
        --lr 1e-4 \
        --epochs 100
"""

import os
import sys
import csv
import random
import argparse
import warnings
import inspect
import re
from contextlib import nullcontext
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
from PIL import Image, ImageFile

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import albumentations as A
from albumentations.pytorch import ToTensorV2

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tqdm import tqdm

# ============================================================
# PyTorch 2.2 AMP compatibility patch for DINOv3
# ============================================================

def patch_torch_amp_compatibility():
    patched = []

    if not hasattr(torch, "amp"):
        warnings.warn(
            "This PyTorch build has no torch.amp, so the AMP compatibility patch is skipped. "
            "DINOv3 may fail if it uses torch.amp.custom_fwd.",
            RuntimeWarning,
        )
        return patched

    cuda_amp = getattr(torch.cuda, "amp", None)

    if cuda_amp is None:
        warnings.warn(
            "This PyTorch build has no torch.cuda.amp, so the AMP compatibility patch is skipped. "
            "DINOv3 may fail if it uses torch.amp.custom_fwd.",
            RuntimeWarning,
        )
        return patched

    # --------------------------------------------------------
    # custom_fwd compatibility
    # --------------------------------------------------------
    if (
        not hasattr(torch.amp, "custom_fwd")
        and hasattr(cuda_amp, "custom_fwd")
    ):
        old_custom_fwd = cuda_amp.custom_fwd

        def custom_fwd_compat(
            f=None,
            *,
            device_type="cuda",
            cast_inputs=None,
            **kwargs,
        ):
            """
            It is also compatible with:

                @custom_fwd
                @custom_fwd()
                @custom_fwd(device_type="cuda")
                @custom_fwd(
                    device_type="cuda",
                    cast_inputs=torch.float32
                )
            """
            if device_type != "cuda":
                # The old API only has a CUDA AMP implementation.
                # For non-CUDA devices return the original function without any AMP conversion.
                if f is None:
                    def identity_decorator(func):
                        return func

                    return identity_decorator

                return f

            def decorator(func):
                return old_custom_fwd(
                    func,
                    cast_inputs=cast_inputs,
                )

            if f is None:
                return decorator

            return decorator(f)

        torch.amp.custom_fwd = custom_fwd_compat
        patched.append("torch.amp.custom_fwd")

    # --------------------------------------------------------
    # custom_bwd compatibility
    # --------------------------------------------------------
    if (
        not hasattr(torch.amp, "custom_bwd")
        and hasattr(cuda_amp, "custom_bwd")
    ):
        old_custom_bwd = cuda_amp.custom_bwd

        def custom_bwd_compat(
            bwd=None,
            *,
            device_type="cuda",
            **kwargs,
        ):
            """
            It is also compatible with:

                @custom_bwd
                @custom_bwd()
                @custom_bwd(device_type="cuda")

            Key fix:
            When calling @custom_bwd(device_type="cuda"),
            a decorator is returned first and Python passes the bwd function afterwards.
            """
            if device_type != "cuda":
                if bwd is None:
                    def identity_decorator(func):
                        return func

                    return identity_decorator

                return bwd

            def decorator(func):
                return old_custom_bwd(func)

            if bwd is None:
                return decorator

            return decorator(bwd)

        torch.amp.custom_bwd = custom_bwd_compat
        patched.append("torch.amp.custom_bwd")

    if patched:
        print(
            "Enabled AMP compatibility patches: "
            + ", ".join(patched)
        )

    return patched


# ============================================================
# Basic settings
# ============================================================

# FutureWarning is no longer muted globally: it used to hide albumentations and
# torch API changes that silently alter behaviour. Only the matplotlib chatter is
# muted, because it is unrelated to correctness.
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    module="matplotlib",
)

# Truncated images used to be accepted silently, which produced half-decoded
# images, a wrong original_size and therefore silently misplaced coordinates.
ImageFile.LOAD_TRUNCATED_IMAGES = False


class Config:
    def __init__(self):
        # -------------------------
        # Data and result directories
        # -------------------------
        self.EXCEL_PATH = "fovea_info.xlsx"
        self.OUTPUT_DIR = "results"
        self.PROJECT_NAME = None
        self.PROJECT_DIR = None

        # Scope of --mode evaluate.
        #   auto  : use the Test rows when the type column has them, otherwise every row for external validation.
        #   test  : only type == Test
        #   train : only type == Train
        #   all   : every valid row
        self.EVAL_SPLIT = "auto"

        # -------------------------
        # RETFound settings
        # -------------------------
        self.RETFOUND_ROOT = ""
        self.PRETRAINED_PATH = ""

        # Adjust this to the actual architecture name used in the RETFound-DINOv3 repository.
        # Common names include dinov3_vitl16, dinov3_vitb16 and so on.
        self.MODEL_ARCH = "dinov3_vitl16"

        self.USE_PRETRAINED = True

        # Refuse to continue when less than this share of the backbone parameters
        # could be loaded, unless --allow_partial_pretrained is given.
        self.PRETRAINED_MIN_RATIO = 0.8
        self.ALLOW_PARTIAL_PRETRAINED = False

        # -------------------------
        # Input and output
        # -------------------------
        self.INPUT_SIZE = (224, 224)  # height, width
        self.NUM_COORDINATES = 2

        # Must match the statistics used when the RETFound weights were pretrained.
        self.IMAGE_MEAN = (0.485, 0.456, 0.406)
        self.IMAGE_STD = (0.229, 0.224, 0.225)

        # Localization head parameters
        self.HEAD_HIDDEN_DIM = 512
        self.HEAD_DROPOUT = 0.0

        # "cls"      : CLS token only (original behaviour, old checkpoints load)
        # "cls_mean" : CLS token concatenated with the mean patch token
        self.HEAD_INPUT = "cls"

        # -------------------------
        # Training parameters
        # -------------------------
        self.OPTIMIZER = "adamw"
        self.LEARNING_RATE = 1e-4
        self.BACKBONE_LR_MULTIPLIER = 0.1
        self.BATCH_SIZE = 16
        self.NUM_EPOCHS = 200
        self.NUM_WORKERS = 8
        self.WEIGHT_DECAY = 0.01
        self.MIN_LR = 1e-6
        self.MAX_GRAD_NORM = 1.0
        self.SEED = 18

        # Write last_model.pth every N epochs (the final epoch is always written).
        self.SAVE_LAST_EVERY = 1

        # Validate every image with PIL when the dataset is built.
        self.VERIFY_IMAGES = True

        # -------------------------
        # Model fine-tuning strategy
        # -------------------------
        self.FREEZE_BACKBONE = False

        # When greater than 0, only the last N Transformer blocks of the backbone are unfrozen.
        # Set to 0 to disable this restriction.
        self.TRAIN_LAST_N_BLOCKS = 0

        # -------------------------
        # Runtime settings
        # -------------------------
        self.DEVICE = None
        self.USE_AMP = True

# ============================================================
# Dataset
# ============================================================

def normalize_imid(value, path_hint=None):
    """
    Return a stable string id for one row.

    Two problems this solves:
      * an Excel integer column becomes float as soon as one cell is empty, so
        12345 turns into "12345.0" and no longer joins with the annotation table;
      * the old fallback used the file name including its extension.

    Zero-padded ids such as "0001" are kept as they are.
    """
    if value is not None:
        text = str(value).strip()

        if text and text.lower() not in ("nan", "none", "<na>"):
            if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
                return str(int(value))

            if isinstance(value, float):
                return str(int(value)) if float(value).is_integer() else text

            if text.endswith(".0") and text[:-2].isdigit():
                return text[:-2]

            return text

    if path_hint:
        return os.path.splitext(
            os.path.basename(path_hint)
        )[0]

    return ""


class FoveaLocalizationDataset(Dataset):
    """
    Two Excel layouts are supported.

    Training layout:
        type
        imid
        image_path
        image_size_x
        image_size_y
        fovea_x
        fovea_y

    Evaluation layout:
        image_path
        image_size_x
        image_size_y
        fovea_x
        fovea_y

    Prediction-only layout (require_labels=False):
        image_path
        image_size_x
        image_size_y

    When split=None, every valid record in the Excel file is used.
    When imid is missing, the image file name without extension is used instead.

    Coordinate convention:
        x_norm = fovea_x / image_size_x
        y_norm = fovea_y / image_size_y

    A uniform rescale of the image therefore keeps the annotation valid, which
    is why the size recorded in the Excel file does not have to match the file
    on disk. A non-uniform (anisotropic) rescale does break the correspondence
    between the annotation and the pixel content, and is reported.
    """

    REQUIRED_COLUMNS = {
        "image_path",
        "image_size_x",
        "image_size_y",
    }

    LABEL_COLUMNS = (
        "fovea_x",
        "fovea_y",
    )

    COMMON_EXTENSIONS = [
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".tif",
        ".tiff",
    ]

    # Relative difference allowed between the x and the y scale factor.
    ANISOTROPY_TOLERANCE = 0.01

    def __init__(
        self,
        excel_path,
        split=None,
        transform=None,
        input_size=(224, 224),
        require_labels=True,
        verify_images=True,
    ):
        if transform is None:
            raise ValueError(
                "transform must be provided. Build it with build_transforms() so that "
                "the image and the keypoints are resized with the same parameters."
            )

        self.transform = transform
        self.input_size = (
            int(input_size[0]),
            int(input_size[1]),
        )
        self.split = split
        self.require_labels = bool(require_labels)
        self.verify_images = bool(verify_images)

        if not os.path.isfile(excel_path):
            raise FileNotFoundError(
                f"Excel file not found: {excel_path}"
            )

        df = pd.read_excel(excel_path)

        # Strip leading and trailing spaces from the Excel column names.
        df.columns = [
            str(column).strip()
            for column in df.columns
        ]

        missing = self.REQUIRED_COLUMNS - set(df.columns)

        if missing:
            raise ValueError(
                "The Excel file is missing these required columns: "
                f"{sorted(missing)}\n"
                "At least the following 3 columns are needed:\n"
                "image_path, image_size_x, image_size_y\n"
                "Add fovea_x and fovea_y for a labelled set."
            )

        self.has_labels = all(
            column in df.columns
            for column in self.LABEL_COLUMNS
        )

        if self.require_labels and not self.has_labels:
            raise ValueError(
                "The Excel file has no fovea_x/fovea_y columns, but labels are required here.\n"
                "Use --mode evaluate for a prediction-only table."
            )

        # split=None means every record in the Excel file is used.
        if split is not None:
            if "type" not in df.columns:
                raise ValueError(
                    f"Requested split={split}, "
                    "but the Excel file has no type column.\n"
                    "Training mode needs the type column to mark Train/Test; "
                    "an independent test table may omit the type column."
                )

            split_key = str(split).strip().lower()

            df = df[
                df["type"]
                .astype(str)
                .str.strip()
                .str.lower()
                .eq(split_key)
            ].copy()

            if len(df) == 0:
                raise RuntimeError(
                    f"No data with type={split} was found in the Excel file."
                )
        else:
            df = df.copy()

        numeric_cols = [
            "image_size_x",
            "image_size_y",
        ]

        if self.has_labels:
            numeric_cols.extend(self.LABEL_COLUMNS)

        for column in numeric_cols:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            )

        # When the labels are optional (prediction-only evaluation), rows without
        # an annotation are kept: the point of that mode is to predict on images
        # that have no ground truth yet.
        drop_subset = [
            "image_path",
            "image_size_x",
            "image_size_y",
        ]

        if self.require_labels and self.has_labels:
            drop_subset.extend(self.LABEL_COLUMNS)

        before = len(df)
        df = df.dropna(
            subset=drop_subset
        ).copy()

        removed = before - len(df)

        self.split_name = (
            split if split is not None else "evaluation"
        )

        if removed > 0:
            print(
                f"Warning: removed {removed} rows with missing path, coordinates "
                f"or image size from the {self.split_name} set."
            )

        self.samples = []

        excel_dir = os.path.dirname(
            os.path.abspath(excel_path)
        )

        # Warnings are aggregated: printing one line per row turned a few hundred
        # missing files into a wall of text that hid the useful numbers.
        skip_counts = {}
        skip_examples = {}
        anisotropy_count = 0
        anisotropy_example = None

        def record_skip(reason, detail):
            skip_counts[reason] = skip_counts.get(reason, 0) + 1
            skip_examples.setdefault(reason, [])

            if len(skip_examples[reason]) < 2:
                skip_examples[reason].append(detail)

        for row_idx, row in df.iterrows():
            excel_row = row_idx + 2

            image_path_raw = str(
                row["image_path"]
            ).strip()

            imid = ""

            if "imid" in df.columns:
                imid = normalize_imid(row["imid"])

            candidates = []

            # 1. image_path is the full path of the image.
            candidates.append(image_path_raw)

            # 2. image_path is relative to the Excel file.
            if not os.path.isabs(image_path_raw):
                candidates.append(
                    os.path.join(
                        excel_dir,
                        image_path_raw,
                    )
                )

            # 3. image_path is a directory and imid is the file name.
            if imid:
                candidates.append(
                    os.path.join(
                        image_path_raw,
                        imid,
                    )
                )

                if not os.path.isabs(image_path_raw):
                    candidates.append(
                        os.path.join(
                            excel_dir,
                            image_path_raw,
                            imid,
                        )
                    )

            extended_candidates = []

            for candidate in candidates:
                extended_candidates.append(candidate)

                if not os.path.splitext(candidate)[1]:
                    for extension in self.COMMON_EXTENSIONS:
                        extended_candidates.append(
                            candidate + extension
                        )

            unique_candidates = list(
                dict.fromkeys(extended_candidates)
            )

            valid_path = next(
                (
                    path
                    for path in unique_candidates
                    if os.path.isfile(path)
                ),
                None,
            )

            if valid_path is None:
                record_skip(
                    "image not found",
                    f"Excel row {excel_row}: {image_path_raw}",
                )
                continue

            if not imid:
                imid = normalize_imid(
                    None,
                    path_hint=valid_path,
                )

            excel_width = float(row["image_size_x"])
            excel_height = float(row["image_size_y"])

            if excel_width <= 0 or excel_height <= 0:
                record_skip(
                    "invalid image size",
                    f"Excel row {excel_row}: "
                    f"({excel_width:.1f}, {excel_height:.1f})",
                )
                continue

            actual_width = excel_width
            actual_height = excel_height

            if self.verify_images:
                # Validating here keeps a corrupt file from surfacing in the
                # middle of a long run, and gives the real size for the scale check.
                try:
                    with Image.open(valid_path) as probe:
                        actual_width, actual_height = probe.size
                        probe.verify()
                except Exception as exc:
                    record_skip(
                        "unreadable image",
                        f"Excel row {excel_row}: {valid_path} "
                        f"({type(exc).__name__})",
                    )
                    continue

            if actual_width <= 0 or actual_height <= 0:
                record_skip(
                    "invalid image size",
                    f"Excel row {excel_row}: {valid_path}",
                )
                continue

            scale_x = actual_width / excel_width
            scale_y = actual_height / excel_height

            if abs(scale_x - scale_y) > (
                self.ANISOTROPY_TOLERANCE * max(scale_x, scale_y)
            ):
                anisotropy_count += 1

                if anisotropy_example is None:
                    anisotropy_example = (
                        excel_row,
                        valid_path,
                        scale_x,
                        scale_y,
                    )

            norm_x = float("nan")
            norm_y = float("nan")

            if self.has_labels:
                raw_x = row["fovea_x"]
                raw_y = row["fovea_y"]

                has_annotation = (
                    raw_x is not None
                    and raw_y is not None
                    and bool(np.isfinite(raw_x))
                    and bool(np.isfinite(raw_y))
                )

                if has_annotation:
                    fovea_x = float(raw_x)
                    fovea_y = float(raw_y)

                    norm_x = fovea_x / excel_width
                    norm_y = fovea_y / excel_height

                    if (
                        -1e-6 <= norm_x <= 1.0 + 1e-6
                        and -1e-6 <= norm_y <= 1.0 + 1e-6
                    ):
                        norm_x = min(max(norm_x, 0.0), 1.0)
                        norm_y = min(max(norm_y, 0.0), 1.0)

                    else:
                        record_skip(
                            "fovea outside the annotated image",
                            f"Excel row {excel_row}: "
                            f"fovea=({fovea_x:.2f}, {fovea_y:.2f}), "
                            f"size=({excel_width:.2f}, {excel_height:.2f})",
                        )

                        if self.require_labels:
                            continue

                        norm_x = float("nan")
                        norm_y = float("nan")

                elif self.require_labels:
                    record_skip(
                        "missing annotation",
                        f"Excel row {excel_row}: {valid_path}",
                    )
                    continue

            self.samples.append(
                {
                    "image_path": valid_path,
                    "imid": imid,
                    "norm_x": norm_x,
                    "norm_y": norm_y,
                    "image_width": int(actual_width),
                    "image_height": int(actual_height),
                }
            )

        if not self.samples:
            raise RuntimeError(
                f"No usable sample in the {self.split_name} set. "
                "Please check the Excel content and the image paths."
            )

        self.num_labeled = sum(
            1
            for sample in self.samples
            if np.isfinite(sample["norm_x"])
        )

        if skip_counts:
            total_skipped = sum(skip_counts.values())

            print(
                f"Warning: skipped {total_skipped} rows while building "
                f"the {self.split_name} set:"
            )

            for reason, count in sorted(
                skip_counts.items(),
                key=lambda item: -item[1],
            ):
                print(f"  {reason}: {count}")

                for detail in skip_examples.get(reason, []):
                    print(f"    e.g. {detail}")

        if anisotropy_count > 0:
            excel_row, example_path, scale_x, scale_y = anisotropy_example

            warnings.warn(
                f"{anisotropy_count} image(s) in the {self.split_name} set have a "
                "non-uniform scale factor between the annotated size and the real "
                f"file size (x{scale_x:.4f} vs y{scale_y:.4f}), e.g. Excel row "
                f"{excel_row}: {example_path}.\n"
                "The fovea annotation cannot be mapped onto such an image, so the "
                "position is wrong even though nothing else fails. Check whether the "
                "image_size columns describe the file that is actually on disk.",
                RuntimeWarning,
            )

        if self.has_labels and self.num_labeled < len(self.samples):
            print(
                f"{len(self.samples) - self.num_labeled} sample(s) have no usable "
                "label and are excluded from the error metrics."
            )

        print(
            f"Loaded {len(self.samples)} valid samples "
            f"from the {self.split_name} set "
            f"({self.num_labeled} labelled)."
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        info = self.samples[idx]

        try:
            with Image.open(info["image_path"]) as image_file:
                image = np.array(
                    image_file.convert("RGB")
                )
        except Exception as exc:
            raise RuntimeError(
                "Failed to read image: "
                f"{info['image_path']}\n"
                "The file passed validation when the dataset was built, so it "
                "changed on disk or the pixel data is truncated."
            ) from exc

        actual_height, actual_width = image.shape[:2]

        has_label = bool(
            np.isfinite(info["norm_x"])
            and np.isfinite(info["norm_y"])
        )

        if has_label:
            # The annotation is normalised, so it is mapped onto the real image
            # size before the geometric transform runs.
            keypoint = (
                info["norm_x"] * actual_width,
                info["norm_y"] * actual_height,
            )

            augmented = self.transform(
                image=image,
                keypoints=[keypoint],
            )

            transformed_keypoints = augmented["keypoints"]

            if len(transformed_keypoints) == 0:
                raise RuntimeError(
                    "Keypoint lost after augmentation: "
                    f"{info['image_path']}"
                )

            x, y = transformed_keypoints[0]

        else:
            augmented = self.transform(
                image=image,
                keypoints=[],
            )

            x, y = 0.0, 0.0

        image_tensor = augmented["image"]

        input_height, input_width = self.input_size

        if has_label:
            coords = np.asarray(
                [
                    x / float(input_width),
                    y / float(input_height),
                ],
                dtype=np.float32,
            )

            # A no-op for a validated sample; kept as a guard against an
            # augmentation that moves a keypoint outside the crop.
            coords = np.clip(
                coords,
                0.0,
                1.0,
            )

        else:
            coords = np.asarray(
                [-1.0, -1.0],
                dtype=np.float32,
            )

        original_size = torch.tensor(
            [
                actual_width,
                actual_height,
            ],
            dtype=torch.float32,
        )

        return (
            image_tensor,
            torch.from_numpy(np.ascontiguousarray(coords)),
            original_size,
            info["imid"],
            has_label,
        )


# ============================================================
# Data augmentation
# ============================================================

def build_transforms(
    input_size,
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
):
    """
    Build the train and the evaluation pipelines.

    mean/std are configurable because they have to match the statistics used
    when the RETFound weights were pretrained; a mismatch shifts the input
    distribution of the backbone without any visible error.
    """
    mean = tuple(float(value) for value in mean)
    std = tuple(float(value) for value in std)

    keypoint_params = A.KeypointParams(
        format="xy",
        remove_invisible=False,
    )

    train_transform = A.Compose(
        [
            A.Resize(
                height=input_size[0],
                width=input_size[1],
            ),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=0.2,
            ),
            A.Normalize(
                mean=mean,
                std=std,
            ),
            ToTensorV2(),
        ],
        keypoint_params=keypoint_params,
    )

    test_transform = A.Compose(
        [
            A.Resize(
                height=input_size[0],
                width=input_size[1],
            ),
            A.Normalize(
                mean=mean,
                std=std,
            ),
            ToTensorV2(),
        ],
        keypoint_params=keypoint_params,
    )

    return train_transform, test_transform


# ============================================================
# RETFound-DINOv3 model import and construction
# ============================================================

def import_retfound_constructor(retfound_root):
    """
    Import the DINOv3 constructor from the RETFound project.

    The following names are tried automatically:
        RETFound_dinov3
        RETFound_DINOv3
        retfound_dinov3

    It also tries:
        models_vit.py
        models_vit_dinov3.py
        models_retfound.py
    """
    retfound_root = os.path.abspath(retfound_root)

    if not os.path.isdir(retfound_root):
        raise FileNotFoundError(
            f"RETFound project directory not found: {retfound_root}"
        )

    if retfound_root not in sys.path:
        sys.path.insert(0, retfound_root)

    module_names = [
        "models_vit",
        "models_vit_dinov3",
        "models_retfound",
    ]

    constructor_names = [
        "RETFound_dinov3",
        "RETFound_DINOv3",
        "retfound_dinov3",
    ]

    import_errors = []

    for module_name in module_names:
        try:
            module = __import__(
                module_name,
                fromlist=constructor_names,
            )
        except Exception as exc:
            import_errors.append(
                f"{module_name}: {type(exc).__name__}: {exc}"
            )
            continue

        for constructor_name in constructor_names:
            if hasattr(module, constructor_name):
                constructor = getattr(module, constructor_name)

                print(
                    f"Imported "
                    f"{constructor_name} from {module_name}."
                )

                return constructor, module_name, constructor_name

    error_text = "\n".join(import_errors)

    raise ImportError(
        "Could not find the DINOv3 model constructor in the RETFound project.\n"
        f"RETFound path: {retfound_root}\n"
        "Modules tried:\n"
        f"  {module_names}\n"
        "Constructors tried:\n"
        f"  {constructor_names}\n"
        "Please check the actual DINOv3 function name in the RETFound project.\n"
        f"Import error log:\n{error_text}"
    )


def build_backbone_args(cfg):
    return SimpleNamespace(
        model_arch=cfg.MODEL_ARCH,
        arch=cfg.MODEL_ARCH,
        model=cfg.MODEL_ARCH,

        # First provide a valid classification-head dimension, then replace it with Identity after construction.
        nb_classes=cfg.NUM_COORDINATES,
        num_classes=cfg.NUM_COORDINATES,

        input_size=cfg.INPUT_SIZE[0],
        img_size=cfg.INPUT_SIZE[0],

        drop_path=0.0,
        drop_path_rate=0.0,

        global_pool=True,
        use_mean_pooling=True,

        finetune="",
        init_scale=0.001,
    )


def _looks_like_backbone(candidate):
    """
    Post-condition check for the model factory.

    A factory whose first positional parameter is e.g. `pretrained` will accept
    a SimpleNamespace happily, treat it as truthy and return a model built from
    the wrong configuration - or a bool, or None. Both cases are rejected here
    instead of surfacing later as a confusing shape error.
    """
    if not isinstance(candidate, nn.Module):
        return False, (
            f"the constructor returned {type(candidate).__name__}, not nn.Module"
        )

    total_parameters = sum(
        parameter.numel()
        for parameter in candidate.parameters()
    )

    if total_parameters < 1_000_000:
        return False, (
            f"the returned module has only {total_parameters:,} parameters"
        )

    if not any(
        hasattr(candidate, name)
        for name in ("blocks", "patch_embed", "forward_features")
    ):
        return False, (
            "the returned module has none of blocks/patch_embed/forward_features"
        )

    return True, "ok"


def call_backbone_factory(constructor, cfg):
    """
    Call the RETFound-DINOv3 constructor without assuming one exact signature.

    The previous version always called constructor(args, num_classes=...).
    If the real factory takes keyword arguments, or if its first positional
    parameter is something else, that call either fails with an unrelated
    TypeError or - worse - succeeds with the namespace bound to the wrong
    parameter. The signature is inspected first, every attempt is validated,
    and all failures are reported together.
    """
    backbone_args = build_backbone_args(cfg)
    num_classes = cfg.NUM_COORDINATES

    print(
        "Building the RETFound-DINOv3 backbone: "
        f"model_arch={cfg.MODEL_ARCH}, "
        f"nb_classes={num_classes}"
    )

    try:
        signature = inspect.signature(constructor)
        parameter_names = list(signature.parameters)
        accepts_kwargs = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in signature.parameters.values()
        )
    except (TypeError, ValueError):
        signature = None
        parameter_names = []
        accepts_kwargs = False

    attempts = []

    def attempt(label, call):
        try:
            candidate = call()
        except Exception as exc:
            attempts.append(
                f"{label}: {type(exc).__name__}: {exc}"
            )
            return None

        ok, reason = _looks_like_backbone(candidate)

        if not ok:
            attempts.append(f"{label}: {reason}")
            return None

        print(f"RETFound-DINOv3 backbone built with: {label}")
        return candidate

    namespace_first = bool(parameter_names) and parameter_names[0] in {
        "args",
        "arg",
        "opt",
        "options",
        "cfg",
        "config",
        "model_args",
        "args_namespace",
        "params",
    }

    attempts_plan = []

    if namespace_first:
        attempts_plan.append(
            (
                "constructor(args, num_classes=...)",
                lambda: constructor(backbone_args, num_classes=num_classes),
            )
        )
        attempts_plan.append(
            (
                "constructor(args)",
                lambda: constructor(backbone_args),
            )
        )
    else:
        accepted = {}

        if signature is not None:
            for key, value in vars(backbone_args).items():
                if key in parameter_names or accepts_kwargs:
                    accepted[key] = value

            if "num_classes" in parameter_names or accepts_kwargs:
                accepted["num_classes"] = num_classes

        if accepted:
            attempts_plan.append(
                (
                    "constructor(**kwargs)",
                    lambda: constructor(**accepted),
                )
            )

        attempts_plan.append(
            (
                "constructor(args, num_classes=...)",
                lambda: constructor(backbone_args, num_classes=num_classes),
            )
        )
        attempts_plan.append(
            (
                "constructor(args)",
                lambda: constructor(backbone_args),
            )
        )

    for label, call in attempts_plan:
        backbone = attempt(label, call)

        if backbone is not None:
            return backbone

    constructor_name = getattr(
        constructor,
        "__name__",
        str(constructor),
    )

    raise RuntimeError(
        "Failed to build the RETFound-DINOv3 backbone.\n"
        f"Model arch: {cfg.MODEL_ARCH}\n"
        f"Constructor: {constructor_name}{signature}\n"
        "Attempts:\n  "
        + "\n  ".join(attempts)
    )


def infer_feature_dim(backbone):
    """
    Infer the output feature dimension of the backbone.

    This is the only implementation: the previous version inferred it twice,
    with the second copy reading head.in_features after the head had already
    been replaced by Identity, so that branch could never fire.
    """
    candidate_attributes = [
        # Set by instantiate_retfound_backbone() while the head was still Linear.
        "_fovea_feature_dim",
        "num_features",
        "embed_dim",
        "feature_dim",
        "hidden_dim",
        "hidden_size",
    ]

    for attribute in candidate_attributes:
        value = getattr(
            backbone,
            attribute,
            None,
        )

        if isinstance(value, int) and value > 0:
            return value

        # Some models store the per-stage dimensions in a tuple or list.
        if isinstance(value, (tuple, list)) and len(value) > 0:
            last_value = value[-1]

            if isinstance(last_value, int) and last_value > 0:
                return last_value

    # Fall back to the head of a model that has not been stripped yet.
    for head_name in ("head", "fc", "classifier"):
        head = getattr(backbone, head_name, None)

        if isinstance(head, nn.Linear):
            return head.in_features

    blocks = getattr(backbone, "blocks", None)

    if blocks is not None and len(blocks) > 0:
        first_block = blocks[0]
        norm1 = getattr(first_block, "norm1", None)

        normalized_shape = getattr(
            norm1,
            "normalized_shape",
            None,
        )

        if normalized_shape:
            if isinstance(
                normalized_shape,
                (tuple, list),
            ):
                return int(normalized_shape[-1])

            return int(normalized_shape)

    raise AttributeError(
        "Could not determine the RETFound-DINOv3 feature dimension automatically.\n"
        "Tried attributes: "
        f"{candidate_attributes}, head/fc/classifier.in_features, blocks[0].norm1.\n"
        "Set the dimension explicitly with --head_hidden_dim only after checking "
        "the backbone, or add the attribute name to infer_feature_dim()."
    )


def instantiate_retfound_backbone(constructor, cfg):
    """
    Build the RETFound-DINOv3 backbone and remove the original classification head.
    """
    backbone = call_backbone_factory(constructor, cfg)

    # Read the feature dimension while the head is still a Linear layer.
    try:
        feature_dim = infer_feature_dim(backbone)
    except AttributeError:
        feature_dim = None

    # Remove the original RETFound classification head.
    if hasattr(backbone, "head"):
        backbone.head = nn.Identity()

    if hasattr(backbone, "fc"):
        backbone.fc = nn.Identity()

    if hasattr(backbone, "classifier"):
        backbone.classifier = nn.Identity()

    # Hand the dimension over to the localization head explicitly.
    if feature_dim is not None:
        backbone._fovea_feature_dim = int(feature_dim)

    print(
        "RETFound-DINOv3 backbone built successfully."
    )

    if feature_dim is not None:
        print(
            f"RETFound-DINOv3 feature dimension: {feature_dim}"
        )

    return backbone

class CoordHead(nn.Module):
    def __init__(
        self,
        in_dim,
        num_coords=2,
        hidden_dim=512,
        dropout=0.0,
        output_margin=1e-3,
    ):
        super().__init__()

        self.output_margin = float(output_margin)

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_coords),
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)

                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        logits = self.net(x)

        # A plain sigmoid can never return exactly 0 or 1, while a fovea sitting
        # on the image border is annotated exactly at 0 or 1. That left an
        # irreducible error of about 1e-3 in normalised units, which is roughly
        # 4 px on a 4064 px image. Mapping the sigmoid range to
        # (-margin, 1+margin) keeps the numerical stability of the sigmoid and
        # makes the border reachable.
        return (
            torch.sigmoid(logits)
            * (1.0 + 2.0 * self.output_margin)
            - self.output_margin
        )


class RETFoundDINOv3FoveaLocalizer(nn.Module):
    def __init__(
        self,
        backbone,
        num_coordinates=2,
        hidden_dim=512,
        dropout=0.0,
        head_input="cls",
    ):
        super().__init__()

        normalized_head_input = str(head_input).strip().lower()

        if normalized_head_input not in ("cls", "cls_mean"):
            raise ValueError(
                f"Unsupported head_input: {head_input}. "
                "Expected 'cls' or 'cls_mean'."
            )

        self.backbone = backbone
        self.head_input = normalized_head_input

        self.base_feature_dim = infer_feature_dim(backbone)

        # "cls_mean" concatenates the CLS token with the mean patch token.
        self.feature_dim = self.base_feature_dim * (
            2 if self.head_input == "cls_mean" else 1
        )

        print(
            f"RETFound-DINOv3 feature dimension: {self.base_feature_dim} "
            f"(head input: {self.head_input}, "
            f"head in_dim: {self.feature_dim})"
        )

        self.head = CoordHead(
            in_dim=self.feature_dim,
            num_coords=num_coordinates,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

    @staticmethod
    def _extract_tensor_from_dict(features):
        """
        Handle the case where a DINO-style forward_features returns a dict.
        """
        preferred_keys = [
            "x_norm_clstoken",
            "x_norm_cls_token",
            "cls_token",
            "x_cls",
            "x",
            "features",
            "last_hidden_state",
        ]

        for key in preferred_keys:
            value = features.get(key)

            if torch.is_tensor(value):
                return value

        # If none of the common keys exists, take the first Tensor.
        for value in features.values():
            if torch.is_tensor(value):
                return value

        raise RuntimeError(
            "RETFound backbone returned a dict, "
            "but no Tensor feature was found in it."
        )

    def forward_features(self, x):
        if hasattr(self.backbone, "forward_features"):
            features = self.backbone.forward_features(x)
        else:
            features = self.backbone(x)

        if isinstance(features, dict):
            features = self._extract_tensor_from_dict(features)

        elif isinstance(features, (list, tuple)):
            tensor_features = [
                item
                for item in features
                if torch.is_tensor(item)
            ]

            if not tensor_features:
                raise RuntimeError(
                    "RETFound backbone returned a list/tuple, "
                    "but it contains no Tensor."
                )

            features = tensor_features[0]

        if not torch.is_tensor(features):
            raise TypeError(
                "RETFound backbone output is not a Tensor. "
                f"Actual type: {type(features)}"
            )

        # [B, N, C]:
        # token 0 is the CLS token, tokens 1..N-1 are the patch tokens.
        if features.ndim == 3:
            cls_token = features[:, 0, :]

            if self.head_input == "cls_mean" and features.shape[1] > 1:
                patch_mean = features[:, 1:, :].mean(dim=1)
                features = torch.cat(
                    [cls_token, patch_mean],
                    dim=-1,
                )
            else:
                features = cls_token

        # [B, C, H, W]:
        # Global average pooling over the spatial dimensions.
        elif features.ndim == 4:
            if self.head_input == "cls_mean":
                raise RuntimeError(
                    "head_input='cls_mean' needs token features, "
                    "but the backbone returned a spatial map "
                    f"of shape {tuple(features.shape)}. Use head_input='cls'."
                )

            features = features.mean(dim=(2, 3))

        # [B, C]:
        # Use it as is.
        elif features.ndim == 2:
            if self.head_input == "cls_mean":
                raise RuntimeError(
                    "head_input='cls_mean' needs the raw token sequence, "
                    "but the backbone already returns pooled features. "
                    "Use head_input='cls'."
                )

        else:
            raise RuntimeError(
                "Unsupported RETFound feature shape: "
                f"{tuple(features.shape)}"
            )

        if features.shape[-1] != self.feature_dim:
            raise RuntimeError(
                "The actual RETFound output feature dimension differs from the initialized one. "
                f"initialized={self.feature_dim}, "
                f"actual={features.shape[-1]}."
            )

        return features

    def forward(self, x):
        features = self.forward_features(x)
        return self.head(features)


# ============================================================
# RETFound pretrained weight loading
# ============================================================

def torch_load_compatible(path, map_location="cpu"):
    """
    Load a checkpoint compatibly on both newer and older PyTorch versions.

    weights_only=True is tried first. When it fails, the fallback is announced
    instead of being silent: a full pickle load runs arbitrary code from the
    file, which is a real difference in trust level, not just an API detail.
    """
    try:
        return torch.load(
            path,
            map_location=map_location,
            weights_only=True,
        )
    except TypeError:
        # Older PyTorch versions have no weights_only argument.
        return torch.load(
            path,
            map_location=map_location,
        )
    except Exception as safe_error:
        warnings.warn(
            f"weights_only=True failed for {path} "
            f"({type(safe_error).__name__}: {safe_error}).\n"
            "Falling back to a full pickle load, which can execute code from the "
            "file. Only continue with files you trust.",
            RuntimeWarning,
        )

        try:
            return torch.load(
                path,
                map_location=map_location,
                weights_only=False,
            )
        except TypeError:
            return torch.load(
                path,
                map_location=map_location,
            )
        except Exception as fallback_error:
            raise RuntimeError(
                f"Could not load {path}.\n"
                f"weights_only=True error: {type(safe_error).__name__}: {safe_error}\n"
                f"full-load error: {type(fallback_error).__name__}: {fallback_error}"
            ) from fallback_error


def _looks_like_state_dict(candidate):
    """
    True when the dict is already a mapping of parameter name -> Tensor.
    """
    if not isinstance(candidate, dict) or not candidate:
        return False

    tensor_keys = [
        key
        for key, value in candidate.items()
        if isinstance(key, str) and torch.is_tensor(value)
    ]

    return len(tensor_keys) >= max(1, int(0.5 * len(candidate)))


def _is_wrapper_dict(candidate):
    """
    True when the dict only groups further dicts, e.g. {"teacher": {...}, "epoch": 5}.
    """
    if not isinstance(candidate, dict) or not candidate:
        return False

    if _looks_like_state_dict(candidate):
        return False

    return any(
        isinstance(value, dict)
        for value in candidate.values()
    )


def _is_descendable(value):
    return isinstance(value, dict) and (
        _looks_like_state_dict(value)
        or _is_wrapper_dict(value)
    )


def extract_state_dict(checkpoint):
    """
    Extract a state_dict from checkpoints of different formats.

    The descent stops as soon as the current dict already looks like a
    state_dict, and every level that was entered is printed. The previous
    version descended up to four levels through a fixed key order, so a
    checkpoint that was already a state dict could lose a legitimate prefix.
    """
    if isinstance(checkpoint, nn.Module):
        return checkpoint.state_dict()

    if not isinstance(checkpoint, dict):
        raise TypeError(
            "The pretrained weights must be a dict or an nn.Module, "
            f"but the type is: {type(checkpoint)}"
        )

    # DINO self-supervised weights usually prefer the teacher branch.
    preferred_keys = [
        "teacher",
        "student",
        "model_state_dict",
        "state_dict",
        "model",
        "network",
        "backbone",
        "encoder",
    ]

    current = checkpoint
    entered = []

    for _ in range(4):
        if not isinstance(current, dict):
            break

        if _looks_like_state_dict(current):
            break

        next_dict = None
        next_key = None

        for key in preferred_keys:
            value = current.get(key)

            if _is_descendable(value):
                next_dict = value
                next_key = key
                break

        if next_dict is None:
            for key, value in current.items():
                if _is_descendable(value):
                    next_dict = value
                    next_key = key
                    break

        if next_dict is None:
            break

        current = next_dict
        entered.append(next_key)

    path_text = "checkpoint" + "".join(
        f"['{key}']"
        for key in entered
    )

    print(f"Extracting weights from: {path_text}")

    if not isinstance(current, dict):
        raise TypeError(
            "Could not extract a state_dict from the checkpoint."
        )

    tensor_items = {
        key: value
        for key, value in current.items()
        if isinstance(key, str) and torch.is_tensor(value)
    }

    if not tensor_items:
        raise RuntimeError(
            "No parameter Tensor was found in the checkpoint."
        )

    return tensor_items


def strip_wrapper_prefixes(state_dict, max_layers=2):
    """
    Strip wrapper prefixes such as "module." or "backbone.".

    One prefix is chosen per pass: the one carried by the largest share of the
    keys, and only when every key carries it. The previous version tried every
    prefix in a fixed order, up to four times, with a 50% threshold, which could
    strip a prefix that was part of the real parameter names and leave a state
    dict that silently did not match the model. A partially prefixed state dict
    now keeps its names and fails loudly on the loading ratio instead.
    """
    prefixes = [
        "module.",
        "_orig_mod.",
        "model.",
        "network.",
        "teacher.",
        "student.",
        "backbone.",
        "encoder.",
    ]

    cleaned = dict(state_dict)

    for _ in range(max_layers):
        total = len(cleaned)

        if total == 0:
            break

        best_prefix = None
        best_count = 0

        for prefix in prefixes:
            count = sum(
                1
                for key in cleaned
                if key.startswith(prefix)
            )

            if count > best_count:
                best_prefix = prefix
                best_count = count

        if best_prefix is None or best_count < total:
            break

        cleaned = {
            (
                key[len(best_prefix):]
                if key.startswith(best_prefix)
                else key
            ): value
            for key, value in cleaned.items()
        }

        print(
            f"Stripped wrapper prefix '{best_prefix}' "
            f"from {best_count}/{total} keys."
        )

    return cleaned


def filter_state_dict_by_shape(module, state_dict):
    """
    Filter out parameters with mismatched shapes.

    strict=False does not ignore size mismatches, so they must be filtered in advance.
    """
    model_state = module.state_dict()

    compatible = {}
    shape_mismatches = []
    unknown_keys = []

    for key, value in state_dict.items():
        if key not in model_state:
            unknown_keys.append(key)
            continue

        if model_state[key].shape != value.shape:
            shape_mismatches.append(
                (
                    key,
                    tuple(value.shape),
                    tuple(model_state[key].shape),
                )
            )
            continue

        compatible[key] = value

    return compatible, shape_mismatches, unknown_keys


def load_retfound_pretrained_weights(
    backbone,
    pretrained_path,
    min_ratio=0.8,
    allow_partial=False,
):
    if not pretrained_path:
        raise ValueError(
            "USE_PRETRAINED=True but no pretrained weight path was given."
        )

    if not os.path.isfile(pretrained_path):
        raise FileNotFoundError(
            f"RETFound-DINOv3 pretrained weights not found: "
            f"{pretrained_path}"
        )

    print(
        f"Loading RETFound-DINOv3 pretrained weights:\n"
        f"  {pretrained_path}"
    )

    checkpoint = torch_load_compatible(
        pretrained_path,
        map_location="cpu",
    )

    state_dict = extract_state_dict(checkpoint)
    state_dict = strip_wrapper_prefixes(state_dict)

    compatible_state, shape_mismatches, unknown_keys = (
        filter_state_dict_by_shape(
            backbone,
            state_dict,
        )
    )

    if not compatible_state:
        preview_keys = list(state_dict.keys())[:20]

        raise RuntimeError(
            "No pretrained parameter matches the current RETFound-DINOv3 "
            "backbone.\n"
            f"Current model arch: {getattr(backbone, 'model_arch', 'unknown')}\n"
            f"First 20 keys in the pretrained weights: {preview_keys}\n"
            "Please make sure --model_arch matches the pretrained architecture."
        )

    load_result = backbone.load_state_dict(
        compatible_state,
        strict=False,
    )

    total_model_keys = len(backbone.state_dict())
    loaded_keys = len(compatible_state)
    loading_ratio = loaded_keys / max(total_model_keys, 1)

    print(
        "RETFound-DINOv3 pretrained weights loaded:"
    )
    print(
        f"  Parameter keys loaded: {loaded_keys}/{total_model_keys} "
        f"({loading_ratio:.2%})"
    )
    print(
        f"  Keys missing in the model: "
        f"{len(load_result.missing_keys)}"
    )
    print(
        f"  Unused keys in the weights: {len(unknown_keys)}"
    )
    print(
        f"  Shape-mismatched keys: {len(shape_mismatches)}"
    )

    if load_result.missing_keys:
        print(
            "  First 20 missing keys:"
        )

        for key in load_result.missing_keys[:20]:
            print(f"    {key}")

    if shape_mismatches:
        print(
            "  First 20 shape-mismatched parameters:"
        )

        for key, source_shape, target_shape in shape_mismatches[:20]:
            print(
                f"    {key}: "
                f"checkpoint={source_shape}, "
                f"model={target_shape}"
            )

    # A partially initialised backbone is the hardest failure to notice: the
    # model trains, the loss goes down, and the pretrained features are simply
    # not there. A low ratio is an error now, not a warning.
    if loading_ratio < min_ratio:
        message = (
            "Only "
            f"{loading_ratio:.2%} of the RETFound pretrained parameters were loaded "
            f"(minimum {min_ratio:.0%}).\n"
            "This usually means --model_arch does not match the pretrained file, "
            "or the parameter prefixes still do not line up.\n"
            f"  missing keys: {len(load_result.missing_keys)}\n"
            f"  unused keys: {len(unknown_keys)}\n"
            f"  shape mismatches: {len(shape_mismatches)}"
        )

        if allow_partial:
            warnings.warn(
                message
                + "\nContinuing because --allow_partial_pretrained was given.",
                RuntimeWarning,
            )
        else:
            raise RuntimeError(
                message
                + "\nPass --allow_partial_pretrained to continue anyway, "
                "or --no_pretrained to train from scratch on purpose."
            )


def build_model(cfg, load_pretrained=True):
    constructor, module_name, constructor_name = (
        import_retfound_constructor(cfg.RETFOUND_ROOT)
    )

    backbone = instantiate_retfound_backbone(
        constructor,
        cfg,
    )

    model = RETFoundDINOv3FoveaLocalizer(
        backbone=backbone,
        num_coordinates=cfg.NUM_COORDINATES,
        hidden_dim=cfg.HEAD_HIDDEN_DIM,
        dropout=cfg.HEAD_DROPOUT,
        head_input=cfg.HEAD_INPUT,
    )

    if load_pretrained:
        load_retfound_pretrained_weights(
            model.backbone,
            cfg.PRETRAINED_PATH,
            min_ratio=cfg.PRETRAINED_MIN_RATIO,
            allow_partial=cfg.ALLOW_PARTIAL_PRETRAINED,
        )

    print(
        f"Model source: {module_name}.{constructor_name}"
    )

    return model


# ============================================================
# Backbone freezing and unfreezing
# ============================================================

def find_transformer_blocks(backbone):
    """
    Try to locate the Transformer blocks through common attributes.
    """
    candidate_paths = [
        ("blocks",),
        ("encoder", "blocks"),
        ("transformer", "blocks"),
        ("model", "blocks"),
    ]

    for path in candidate_paths:
        obj = backbone

        valid = True

        for attribute in path:
            if not hasattr(obj, attribute):
                valid = False
                break

            obj = getattr(obj, attribute)

        if valid and hasattr(obj, "__len__") and len(obj) > 0:
            return obj, ".".join(path)

    return None, None


def configure_backbone_trainability(model, cfg):
    """
    Configure which parts of the RETFound backbone are fine-tuned.
    """
    # The localization head is always trained.
    for parameter in model.head.parameters():
        parameter.requires_grad = True

    if cfg.FREEZE_BACKBONE:
        for parameter in model.backbone.parameters():
            parameter.requires_grad = False

        print(
            "The whole RETFound-DINOv3 backbone is frozen, "
            "only the localization head is trained."
        )
        return

    if cfg.TRAIN_LAST_N_BLOCKS > 0:
        for parameter in model.backbone.parameters():
            parameter.requires_grad = False

        blocks, block_path = find_transformer_blocks(
            model.backbone
        )

        if blocks is None:
            raise AttributeError(
                "--train_last_n_blocks is greater than 0, but no Transformer "
                "blocks could be found in the RETFound backbone. "
                "Check the attribute paths used by find_transformer_blocks()."
            )

        num_blocks = len(blocks)
        n = min(
            cfg.TRAIN_LAST_N_BLOCKS,
            num_blocks,
        )

        for block in blocks[-n:]:
            for parameter in block.parameters():
                parameter.requires_grad = True

        # The final normalization layer should normally be fine-tuned as well.
        for norm_name in [
            "norm",
            "fc_norm",
            "head_norm",
        ]:
            norm_module = getattr(
                model.backbone,
                norm_name,
                None,
            )

            if norm_module is not None:
                for parameter in norm_module.parameters():
                    parameter.requires_grad = True

        print(
            f"RETFound-DINOv3 has {num_blocks} blocks, "
            f"only the last {n} blocks are fine-tuned. "
            f"Block path: {block_path}"
        )

        return

    for parameter in model.backbone.parameters():
        parameter.requires_grad = True

    print(
        "The entire RETFound-DINOv3 backbone is fine-tuned."
    )


def apply_train_mode(model, cfg):
    """
    Put the model in training mode without unfreezing frozen behaviour.

    module.train() also enables stochastic depth and dropout inside blocks that
    are frozen. Their parameters do not change, but their output does, so a
    "frozen" feature extractor keeps injecting noise that no gradient can
    compensate for. Frozen parts are therefore kept in eval() mode.
    """
    model.train()

    if cfg.FREEZE_BACKBONE:
        model.backbone.eval()
        return

    if cfg.TRAIN_LAST_N_BLOCKS > 0:
        blocks, _ = find_transformer_blocks(model.backbone)

        model.backbone.eval()

        if blocks is None:
            return

        n = min(cfg.TRAIN_LAST_N_BLOCKS, len(blocks))

        for block in blocks[-n:]:
            block.train()

        for norm_name in ("norm", "fc_norm", "head_norm"):
            norm_module = getattr(
                model.backbone,
                norm_name,
                None,
            )

            if norm_module is not None:
                norm_module.train()


def count_parameters(model):
    total = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return total, trainable


# ============================================================
# Optimizer
# ============================================================

def build_optimizer(model, cfg):
    """
    Use different learning rates for the backbone and the localization head.

    Default:
        backbone lr = LEARNING_RATE * BACKBONE_LR_MULTIPLIER
        head lr = LEARNING_RATE

    For large pretrained vision models the backbone usually uses a smaller learning rate.
    """
    backbone_params = [
        parameter
        for parameter in model.backbone.parameters()
        if parameter.requires_grad
    ]

    head_params = [
        parameter
        for parameter in model.head.parameters()
        if parameter.requires_grad
    ]

    parameter_groups = []

    if backbone_params:
        parameter_groups.append(
            {
                "params": backbone_params,
                "lr": (
                    cfg.LEARNING_RATE
                    * cfg.BACKBONE_LR_MULTIPLIER
                ),
                "name": "backbone",
            }
        )

    if head_params:
        parameter_groups.append(
            {
                "params": head_params,
                "lr": cfg.LEARNING_RATE,
                "name": "head",
            }
        )

    if not parameter_groups:
        raise RuntimeError(
            "The model has no trainable parameters."
        )

    if cfg.OPTIMIZER == "adamw":
        optimizer = optim.AdamW(
            parameter_groups,
            weight_decay=cfg.WEIGHT_DECAY,
        )

    elif cfg.OPTIMIZER == "adam":
        optimizer = optim.Adam(
            parameter_groups,
            weight_decay=cfg.WEIGHT_DECAY,
        )

    elif cfg.OPTIMIZER == "sgd":
        optimizer = optim.SGD(
            parameter_groups,
            momentum=0.9,
            weight_decay=cfg.WEIGHT_DECAY,
        )

    else:
        raise ValueError(
            f"Unsupported optimizer: {cfg.OPTIMIZER}"
        )

    print("Optimizer parameter groups:")

    for group in optimizer.param_groups:
        group_name = group.get("name", "unnamed")
        group_lr = group["lr"]

        num_parameters = sum(
            parameter.numel()
            for parameter in group["params"]
        )

        print(
            f"  {group_name}: "
            f"lr={group_lr:.8g}, "
            f"parameters={num_parameters:,}"
        )

    return optimizer


# ============================================================
# AMP helper functions
# ============================================================

def create_grad_scaler(amp_enabled):
    """
    Support both the new and the old PyTorch AMP API.
    """
    try:
        return torch.amp.GradScaler(
            "cuda",
            enabled=amp_enabled,
        )
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(
            enabled=amp_enabled
        )


def get_amp_context(amp_enabled):
    if not amp_enabled:
        return nullcontext()

    try:
        return torch.amp.autocast(
            device_type="cuda",
            dtype=torch.float16,
        )
    except (AttributeError, TypeError):
        return torch.cuda.amp.autocast(
            dtype=torch.float16
        )


# ============================================================
# Localization model checkpoint
# ============================================================

def read_checkpoint(path, map_location="cpu"):
    """
    Read a localization checkpoint once and return the raw dict.

    The metadata is needed before the model is built (architecture, input size,
    normalisation statistics), so the file has to be read first and shared with
    load_checkpoint() afterwards.
    """
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(
            f"Localization checkpoint not found: {path}"
        )

    try:
        checkpoint = torch.load(
            path,
            map_location=map_location,
            weights_only=False,
        )
    except TypeError:
        checkpoint = torch.load(
            path,
            map_location=map_location,
        )

    if not isinstance(checkpoint, dict):
        raise TypeError(
            "A localization checkpoint must be a dict."
        )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "The checkpoint has no model_state_dict. "
            "Please make sure the file is a checkpoint saved by this localization script "
            "and not the raw RETFound pretrained weights."
        )

    return checkpoint


def load_checkpoint(
    path,
    model,
    device,
    optimizer=None,
    scaler=None,
    checkpoint=None,
    strict=True,
):
    """
    Load a full localization-model checkpoint produced by this script.

    This is different from the RETFound pretrained-weight loader.

    The scheduler state is deliberately not restored here: it carries the old
    T_max, so extending --epochs would leave the cosine schedule climbing again
    after the old end point. See build_scheduler() and advance_scheduler().
    """
    if checkpoint is None:
        checkpoint = read_checkpoint(path, map_location=device)

    try:
        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=strict,
        )
    except RuntimeError as exc:
        raise RuntimeError(
            "The checkpoint does not match the current model.\n"
            f"  checkpoint: {path}\n"
            f"  model arch: {getattr(model.backbone, 'model_arch', 'unknown')}\n"
            f"  head_input: {getattr(model, 'head_input', 'unknown')}\n"
            f"  head in_dim: {getattr(model, 'feature_dim', 'unknown')}\n"
            "The architecture stored in the checkpoint is adopted automatically on "
            "resume and evaluation, so this usually means the checkpoint was "
            "written by a different version of the script.\n"
            f"Original error:\n{exc}"
        ) from exc

    if (
        optimizer is not None
        and "optimizer_state_dict" in checkpoint
    ):
        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

    if (
        scaler is not None
        and "scaler_state_dict" in checkpoint
    ):
        scaler.load_state_dict(
            checkpoint["scaler_state_dict"]
        )

    return checkpoint


def release_checkpoint_tensors(checkpoint):
    """
    Drop the parameter tensors of a checkpoint once they have been loaded.

    read_checkpoint() keeps the whole file alive so that the metadata can be
    adopted before the model is built. For a ViT-L backbone the parameter tensors
    alone are well over a gigabyte of host memory that is no longer needed after
    load_state_dict().
    """
    if not isinstance(checkpoint, dict):
        return

    for key in (
        "model_state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "scaler_state_dict",
    ):
        checkpoint.pop(key, None)


def save_checkpoint(
    path,
    epoch,
    model,
    optimizer,
    scheduler,
    scaler,
    best_score,
    cfg,
):
    """
    Write a checkpoint atomically.

    torch.save() straight onto the target path leaves a corrupt file behind when
    the process is killed mid-write, and that file is exactly the one a resume
    would read next.
    """
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "best_score": best_score,
        "backbone_name": "RETFound-DINOv3",
        "model_arch": cfg.MODEL_ARCH,
        "retfound_root": cfg.RETFOUND_ROOT,
        "pretrained_path": cfg.PRETRAINED_PATH,
        "input_size": tuple(cfg.INPUT_SIZE),
        "num_coordinates": cfg.NUM_COORDINATES,
        "head_hidden_dim": cfg.HEAD_HIDDEN_DIM,
        "head_dropout": cfg.HEAD_DROPOUT,
        "head_input": cfg.HEAD_INPUT,
        "image_mean": tuple(cfg.IMAGE_MEAN),
        "image_std": tuple(cfg.IMAGE_STD),
        "optimizer": cfg.OPTIMIZER,
        "learning_rate": cfg.LEARNING_RATE,
        "backbone_lr_multiplier": cfg.BACKBONE_LR_MULTIPLIER,
        "freeze_backbone": cfg.FREEZE_BACKBONE,
        "train_last_n_blocks": cfg.TRAIN_LAST_N_BLOCKS,
    }

    directory = os.path.dirname(os.path.abspath(path))

    os.makedirs(directory, exist_ok=True)

    temporary_path = f"{path}.tmp"

    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, path)


# ============================================================
# Evaluation
# ============================================================

def run_inference(
    model,
    loader,
    cfg,
    criterion=None,
    collect_records=True,
    split_name="evaluation",
):
    """
    One forward pass over a loader.

    Returns (metrics, records).

    metrics is None when the loader carries no ground-truth label at all
    (prediction-only table), in which case only the predictions are available.
    records holds one dict per image and is None when collect_records is False.

    The previous version walked the same loader three times - once for the
    metrics, once for the per-image CSV and once for the figure. The numbers
    were consistent, but it tripled the inference cost for no reason.
    """
    model.eval()

    if criterion is None:
        criterion = nn.MSELoss()

    amp_enabled = (
        cfg.USE_AMP
        and cfg.DEVICE.type == "cuda"
    )

    total_loss = 0.0
    labeled_count = 0
    total_count = 0

    normalized_x_errors = []
    normalized_y_errors = []
    normalized_distances = []
    absolute_x_errors_px = []
    absolute_y_errors_px = []
    euclidean_errors_px = []

    records = [] if collect_records else None

    with torch.inference_mode():
        for (
            images,
            labels,
            original_sizes,
            image_names,
            has_label,
        ) in loader:
            images = images.to(
                cfg.DEVICE,
                non_blocking=True,
            )

            with get_amp_context(amp_enabled):
                outputs = model(images)

            outputs = outputs.float().cpu()
            labels = labels.float().cpu()
            original_sizes = original_sizes.float().cpu()
            label_mask = has_label.bool()

            batch_size = images.size(0)
            total_count += batch_size

            if bool(label_mask.any()):
                masked_outputs = outputs[label_mask]
                masked_labels = labels[label_mask]
                masked_sizes = original_sizes[label_mask]

                loss = criterion(
                    masked_outputs,
                    masked_labels,
                )

                labeled = int(label_mask.sum().item())

                total_loss += float(loss.item()) * labeled
                labeled_count += labeled

                normalized_difference = (
                    masked_outputs - masked_labels
                )

                normalized_distance = torch.linalg.vector_norm(
                    normalized_difference,
                    dim=1,
                )

                # x is normalised by the image width and y by the height, so
                # multiplying each axis by its own size returns pixels.
                pixel_difference = (
                    normalized_difference
                    * masked_sizes
                )

                abs_x = pixel_difference[:, 0].abs()
                abs_y = pixel_difference[:, 1].abs()

                euclidean_px = torch.linalg.vector_norm(
                    pixel_difference,
                    dim=1,
                )

                normalized_x_errors.extend(
                    normalized_difference[:, 0].abs().cpu().tolist()
                )
                normalized_y_errors.extend(
                    normalized_difference[:, 1].abs().cpu().tolist()
                )
                normalized_distances.extend(
                    normalized_distance.cpu().tolist()
                )
                absolute_x_errors_px.extend(
                    abs_x.cpu().tolist()
                )
                absolute_y_errors_px.extend(
                    abs_y.cpu().tolist()
                )
                euclidean_errors_px.extend(
                    euclidean_px.cpu().tolist()
                )

            if records is not None:
                for index in range(batch_size):
                    width = float(
                        original_sizes[index, 0].item()
                    )
                    height = float(
                        original_sizes[index, 1].item()
                    )

                    pred_x = float(
                        outputs[index, 0].item() * width
                    )
                    pred_y = float(
                        outputs[index, 1].item() * height
                    )

                    if bool(label_mask[index]):
                        true_x = float(
                            labels[index, 0].item() * width
                        )
                        true_y = float(
                            labels[index, 1].item() * height
                        )

                        error_x = pred_x - true_x
                        error_y = pred_y - true_y

                        euclidean_error = float(
                            np.sqrt(
                                error_x ** 2
                                + error_y ** 2
                            )
                        )
                    else:
                        true_x = float("nan")
                        true_y = float("nan")
                        error_x = float("nan")
                        error_y = float("nan")
                        euclidean_error = float("nan")

                    records.append(
                        {
                            "imid": str(image_names[index]),
                            "image_width": width,
                            "image_height": height,
                            "has_label": int(bool(label_mask[index])),
                            "true_fovea_x": true_x,
                            "true_fovea_y": true_y,
                            "pred_fovea_x": pred_x,
                            "pred_fovea_y": pred_y,
                            "error_x_px": error_x,
                            "error_y_px": error_y,
                            "abs_error_x_px": abs(error_x),
                            "abs_error_y_px": abs(error_y),
                            "euclidean_error_px": euclidean_error,
                        }
                    )

    if total_count == 0:
        raise RuntimeError(
            f"The {split_name} data is empty."
        )

    if labeled_count == 0:
        print(
            f"No labelled sample in the {split_name} set: "
            "only predictions are produced."
        )
        return None, records

    normalized_x_errors = np.asarray(
        normalized_x_errors,
        dtype=np.float64,
    )
    normalized_y_errors = np.asarray(
        normalized_y_errors,
        dtype=np.float64,
    )
    normalized_distances = np.asarray(
        normalized_distances,
        dtype=np.float64,
    )
    absolute_x_errors_px = np.asarray(
        absolute_x_errors_px,
        dtype=np.float64,
    )
    absolute_y_errors_px = np.asarray(
        absolute_y_errors_px,
        dtype=np.float64,
    )
    euclidean_errors_px = np.asarray(
        euclidean_errors_px,
        dtype=np.float64,
    )

    return (
        {
            "n": int(labeled_count),
            "n_total": int(total_count),
            "loss": total_loss / max(labeled_count, 1),

            "mean_normalized_error": float(
                normalized_distances.mean()
            ),
            "median_normalized_error": float(
                np.median(normalized_distances)
            ),

            # Reported per axis: x and y are normalised by different lengths,
            # so a single euclidean number hides the anisotropy of the grid.
            "mean_normalized_error_x": float(
                normalized_x_errors.mean()
            ),
            "mean_normalized_error_y": float(
                normalized_y_errors.mean()
            ),

            "mae_x_px": float(
                absolute_x_errors_px.mean()
            ),
            "mae_y_px": float(
                absolute_y_errors_px.mean()
            ),

            "mean_euclidean_px": float(
                euclidean_errors_px.mean()
            ),
            "median_euclidean_px": float(
                np.median(euclidean_errors_px)
            ),
            "rmse_euclidean_px": float(
                np.sqrt(
                    np.mean(
                        np.square(euclidean_errors_px)
                    )
                )
            ),
            "std_euclidean_px": float(
                euclidean_errors_px.std(ddof=0)
            ),
            "p90_euclidean_px": float(
                np.percentile(
                    euclidean_errors_px,
                    90,
                )
            ),
            "p95_euclidean_px": float(
                np.percentile(
                    euclidean_errors_px,
                    95,
                )
            ),
            "max_euclidean_px": float(
                euclidean_errors_px.max()
            ),
        },
        records,
    )


def print_metrics(metrics):
    if metrics is None:
        print(
            "No labelled sample was available, so no error metric was computed."
        )
        return

    print("=" * 70)
    print("Fovea localization evaluation results")
    print("=" * 70)
    print(f"Number of evaluated images: {metrics['n']}")
    print(f"MSE Loss: {metrics['loss']:.8f}")
    print(
        "Mean normalized Euclidean error (input grid): "
        f"{metrics['mean_normalized_error']:.6f}"
    )
    print(
        "Median normalized Euclidean error (input grid): "
        f"{metrics['median_normalized_error']:.6f}"
    )
    print(
        "Mean normalized absolute error x / y: "
        f"{metrics['mean_normalized_error_x']:.6f} / "
        f"{metrics['mean_normalized_error_y']:.6f}"
    )
    print(
        f"X-axis MAE: {metrics['mae_x_px']:.2f} px"
    )
    print(
        f"Y-axis MAE: {metrics['mae_y_px']:.2f} px"
    )
    print(
        "Mean Euclidean distance error: "
        f"{metrics['mean_euclidean_px']:.2f} px"
    )
    print(
        "Median Euclidean distance error: "
        f"{metrics['median_euclidean_px']:.2f} px"
    )
    print(
        "Euclidean distance RMSE: "
        f"{metrics['rmse_euclidean_px']:.2f} px"
    )
    print(
        "Euclidean distance standard deviation: "
        f"{metrics['std_euclidean_px']:.2f} px"
    )
    print(
        "Euclidean distance error P90: "
        f"{metrics['p90_euclidean_px']:.2f} px"
    )
    print(
        "Euclidean distance error P95: "
        f"{metrics['p95_euclidean_px']:.2f} px"
    )
    print(
        "Maximum Euclidean distance error: "
        f"{metrics['max_euclidean_px']:.2f} px"
    )
    print("=" * 70)

def save_evaluation_metrics(metrics, output_path):
    row = {
        key: value
        for key, value in metrics.items()
    }

    metrics_df = pd.DataFrame([row])

    metrics_df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )

    print(
        f"Evaluation summary metrics saved to: {output_path}"
    )


def export_predictions(records, output_path):
    """
    Write the per-image predictions collected by run_inference().

    Unlabelled rows keep empty error columns instead of dropping the image, so a
    prediction-only run still produces a complete coordinate table.
    """
    if not records:
        print(
            "No prediction to export."
        )
        return

    result_df = pd.DataFrame(records)

    result_df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )

    print(
        f"Per-image predictions saved to: {output_path}"
    )


# ============================================================
# Visualization
# ============================================================

def visualize_predictions(
    model,
    dataset,
    cfg,
    num_images=5,
    max_display_size=1024,
):
    """
    Draw the prediction on the original image, not on the resized network input.

    The previous version derived width/height from the 224x224 tensor and drew
    the points in that space, so the figure showed the resized image and the
    coordinates did not match the file on disk. It also always used the first
    batch, so every run produced the same five images.
    """
    model.eval()

    output_dir = cfg.PROJECT_DIR

    os.makedirs(
        output_dir,
        exist_ok=True,
    )

    total = len(dataset)

    if total == 0:
        print(
            "The evaluation set is empty, skipping visualization."
        )
        return

    n = min(int(num_images), total)

    if n <= 0:
        return

    rng = np.random.RandomState(cfg.SEED)

    indices = (
        rng.choice(total, size=n, replace=False).tolist()
        if n < total
        else list(range(n))
    )

    amp_enabled = (
        cfg.USE_AMP
        and cfg.DEVICE.type == "cuda"
    )

    fig, axes = plt.subplots(
        1,
        n,
        figsize=(4 * n, 4),
        squeeze=False,
    )

    axes = axes.flatten()

    for axis, index in zip(axes, indices):
        (
            image_tensor,
            label,
            original_size,
            imid,
            has_label,
        ) = dataset[index]

        with torch.inference_mode():
            with get_amp_context(amp_enabled):
                prediction = model(
                    image_tensor.unsqueeze(0).to(cfg.DEVICE)
                )

        prediction = prediction.float().cpu()[0]

        width = float(original_size[0].item())
        height = float(original_size[1].item())

        pred_x = float(prediction[0].item()) * width
        pred_y = float(prediction[1].item()) * height

        # Display a downscaled copy: a 4064 px fundus image adds nothing to a
        # 4 inch panel and costs a lot of memory across five panels.
        display_scale = 1.0
        longest_side = max(width, height)

        if longest_side > max_display_size:
            display_scale = longest_side / float(max_display_size)

        try:
            with Image.open(
                dataset.samples[index]["image_path"]
            ) as image_file:
                original = np.array(
                    image_file.convert("RGB")
                )
        except Exception as exc:
            print(
                f"Warning: could not read {dataset.samples[index]['image_path']} "
                f"for visualization ({type(exc).__name__})."
            )
            axis.axis("off")
            continue

        if display_scale != 1.0:
            display_height = max(
                1,
                int(round(height / display_scale)),
            )
            display_width = max(
                1,
                int(round(width / display_scale)),
            )

            original = np.array(
                Image.fromarray(original).resize(
                    (display_width, display_height)
                )
            )

        axis.imshow(original)

        axis.plot(
            pred_x / display_scale,
            pred_y / display_scale,
            "rx",
            markersize=12,
            markeredgewidth=2,
            label="Prediction",
        )

        title = str(imid)

        if has_label:
            true_x = float(label[0].item()) * width
            true_y = float(label[1].item()) * height

            axis.plot(
                true_x / display_scale,
                true_y / display_scale,
                "g+",
                markersize=14,
                markeredgewidth=2,
                label="Ground truth",
            )

            error_px = float(
                np.hypot(
                    pred_x - true_x,
                    pred_y - true_y,
                )
            )

            title = f"{imid}\nerror {error_px:.1f} px"

        axis.set_title(
            title,
            fontsize=9,
        )

        axis.axis("off")

    handles, legend_labels = (
        axes[0].get_legend_handles_labels()
    )

    if handles:
        fig.legend(
            handles,
            legend_labels,
            loc="lower center",
            ncol=2,
        )

    plt.tight_layout(
        rect=[0, 0.08, 1, 1]
    )

    save_path = os.path.join(
        cfg.PROJECT_DIR,
        "fovea_localization_results.png",
    )

    plt.savefig(
        save_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"Localization visualization saved to: {save_path}"
    )


# ============================================================
# Training history
# ============================================================

def append_training_history(
    csv_path,
    epoch,
    train_loss,
    metrics,
    optimizer,
):
    """
    Append one epoch to the training history.

    The column layout is checked first: appending a run with a different number
    of parameter groups into an existing file silently shifts every value one
    column to the left.
    """
    file_exists = os.path.isfile(csv_path)

    row = {
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": (
            metrics["loss"] if metrics is not None else ""
        ),
        "mean_euclidean_px": (
            metrics["mean_euclidean_px"] if metrics is not None else ""
        ),
        "mae_x_px": (
            metrics["mae_x_px"] if metrics is not None else ""
        ),
        "mae_y_px": (
            metrics["mae_y_px"] if metrics is not None else ""
        ),
    }

    for index, group in enumerate(
        optimizer.param_groups
    ):
        group_name = group.get(
            "name",
            f"group_{index}",
        )

        row[f"lr_{group_name}"] = group["lr"]

    if file_exists:
        with open(
            csv_path,
            "r",
            newline="",
            encoding="utf-8-sig",
        ) as existing_file:
            existing_header = next(
                csv.reader(existing_file),
                None,
            )

        if existing_header is not None and list(existing_header) != list(row.keys()):
            raise RuntimeError(
                f"{csv_path} already exists with a different column layout.\n"
                f"  existing: {existing_header}\n"
                f"  current : {list(row.keys())}\n"
                "Two runs with different optimizer groups are being written into "
                "the same directory. Use a different --output_dir or "
                "--project_name for this run."
            )

    with open(
        csv_path,
        "a",
        newline="",
        encoding="utf-8-sig",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=list(row.keys()),
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


# ============================================================
# DataLoader
# ============================================================

def seed_worker(worker_id):
    worker_seed = (
        torch.initial_seed()
        % (2 ** 32)
    )

    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_dataloader(
    dataset,
    cfg,
    shuffle,
):
    generator = torch.Generator()
    generator.manual_seed(cfg.SEED)

    return DataLoader(
        dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=shuffle,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=(cfg.DEVICE.type == "cuda"),
        persistent_workers=(
            cfg.NUM_WORKERS > 0
        ),
        worker_init_fn=seed_worker,
        generator=generator,
        drop_last=False,
    )


# ============================================================
# Main training and evaluation flow
# ============================================================

def build_project_name(cfg):
    """
    Build a directory name that identifies the run.

    Only date/arch/optimizer/batch/lr were part of the name before, so a frozen
    backbone run and a full fine-tuning run of the same day shared one directory:
    best_model.pth was overwritten and the training history of two experiments
    was appended into one file.
    """
    date = datetime.now().strftime("%Y%m%d")

    safe_arch_name = (
        cfg.MODEL_ARCH
        .replace("/", "_")
        .replace("\\", "_")
        .replace(" ", "_")
    )

    parts = [
        date,
        "fovea_localization",
        "RETFound_dinov3",
        safe_arch_name,
        f"opt_{cfg.OPTIMIZER}",
        f"bs{cfg.BATCH_SIZE}",
        f"lr{cfg.LEARNING_RATE}",
        f"in{cfg.INPUT_SIZE[0]}",
        f"s{cfg.SEED}",
    ]

    if cfg.FREEZE_BACKBONE:
        parts.append("frz")
    elif cfg.TRAIN_LAST_N_BLOCKS > 0:
        parts.append(f"last{cfg.TRAIN_LAST_N_BLOCKS}")

    if cfg.HEAD_INPUT != "cls":
        parts.append(cfg.HEAD_INPUT)

    return "_".join(parts)


def resolve_project_dir(
    cfg,
    checkpoint_path,
    output_dir_arg,
    project_name_arg,
):
    """
    Decide where the results of this run belong.

    Resuming and evaluating follow the checkpoint, because the weights, the
    history and the metrics of one model should stay in one directory. The
    previous version rebuilt the dated name on every run, so a resume started a
    fresh directory and could not find the best model it was supposed to reload.
    """
    if (
        checkpoint_path
        and output_dir_arg is None
        and project_name_arg is None
    ):
        project_dir = os.path.dirname(
            os.path.abspath(checkpoint_path)
        )

        print(
            f"Using the directory of the checkpoint:\n  {project_dir}"
        )
        print(
            "Pass --output_dir and/or --project_name to write somewhere else."
        )

        return project_dir

    base_dir = (
        output_dir_arg
        if output_dir_arg
        else cfg.OUTPUT_DIR
    )

    project_name = (
        project_name_arg
        if project_name_arg
        else build_project_name(cfg)
    )

    return os.path.join(base_dir, project_name)


def adopt_checkpoint_settings(cfg, checkpoint, checkpoint_path):
    """
    Adopt the architecture settings stored in the checkpoint.

    These settings define the shape of the weights, so a mismatch cannot be
    fixed by the command line: building the model with different values only
    produces a size-mismatch error deep inside load_state_dict.
    """
    print(
        f"Checkpoint settings from: {checkpoint_path}"
    )

    input_size = checkpoint.get("input_size")

    if input_size:
        input_size = tuple(int(value) for value in input_size)

        if input_size != tuple(cfg.INPUT_SIZE):
            print(
                f"  input_size: {tuple(cfg.INPUT_SIZE)} -> {input_size}"
            )

            cfg.INPUT_SIZE = input_size

    num_coordinates = checkpoint.get("num_coordinates")

    if num_coordinates is not None and int(num_coordinates) != int(cfg.NUM_COORDINATES):
        raise ValueError(
            f"The checkpoint predicts {num_coordinates} values, but this script only "
            f"handles {cfg.NUM_COORDINATES} (fovea_x, fovea_y)."
        )

    head_hidden_dim = checkpoint.get("head_hidden_dim")

    if head_hidden_dim is not None and int(head_hidden_dim) != int(cfg.HEAD_HIDDEN_DIM):
        print(
            f"  head_hidden_dim: {cfg.HEAD_HIDDEN_DIM} -> {head_hidden_dim}"
        )

        cfg.HEAD_HIDDEN_DIM = int(head_hidden_dim)

    head_dropout = checkpoint.get("head_dropout")

    if head_dropout is not None and float(head_dropout) != float(cfg.HEAD_DROPOUT):
        print(
            f"  head_dropout: {cfg.HEAD_DROPOUT} -> {head_dropout}"
        )

        cfg.HEAD_DROPOUT = float(head_dropout)

    head_input = checkpoint.get("head_input")

    if head_input and str(head_input) != str(cfg.HEAD_INPUT):
        print(
            f"  head_input: {cfg.HEAD_INPUT} -> {head_input}"
        )

        cfg.HEAD_INPUT = str(head_input)

    model_arch = checkpoint.get("model_arch")

    if model_arch and str(model_arch) != str(cfg.MODEL_ARCH):
        warnings.warn(
            f"The checkpoint was trained with model_arch={model_arch}, "
            f"but the command line says {cfg.MODEL_ARCH}. "
            "Using the checkpoint value, because the weights define the architecture.",
            RuntimeWarning,
        )

        print(
            f"  model_arch: {cfg.MODEL_ARCH} -> {model_arch}"
        )

        cfg.MODEL_ARCH = str(model_arch)

    image_mean = checkpoint.get("image_mean")
    image_std = checkpoint.get("image_std")

    if image_mean and image_std:
        stored_mean = tuple(float(value) for value in image_mean)
        stored_std = tuple(float(value) for value in image_std)

        if stored_mean != tuple(cfg.IMAGE_MEAN) or stored_std != tuple(cfg.IMAGE_STD):
            warnings.warn(
                "The normalisation statistics differ from the ones used for training:\n"
                f"  checkpoint: mean={stored_mean}, std={stored_std}\n"
                f"  current   : mean={tuple(cfg.IMAGE_MEAN)}, std={tuple(cfg.IMAGE_STD)}\n"
                "Using the checkpoint values so that inference matches training.",
                RuntimeWarning,
            )

            cfg.IMAGE_MEAN = stored_mean
            cfg.IMAGE_STD = stored_std


def excel_has_label_columns(excel_path):
    try:
        columns = {
            str(column).strip()
            for column in pd.read_excel(
                excel_path,
                nrows=0,
            ).columns
        }
    except Exception:
        return True

    return {
        "fovea_x",
        "fovea_y",
    }.issubset(columns)


def resolve_eval_split(cfg):
    """
    Decide which rows --mode evaluate covers.

    Returning None ("every valid row") as the default was dangerous: the
    documented command pointed at the full annotation table, so the training
    images silently became part of the reported test metrics.
    """
    requested = str(cfg.EVAL_SPLIT).strip().lower()

    if requested == "all":
        print(
            "Evaluate mode: using every valid row (--eval_split all)."
        )
        return None

    if requested in ("test", "train"):
        print(
            f"Evaluate mode: using the {requested.capitalize()} rows."
        )
        return requested.capitalize()

    try:
        type_frame = pd.read_excel(
            cfg.EXCEL_PATH,
            usecols=lambda column: str(column).strip().lower() == "type",
        )
    except Exception:
        type_frame = None

    if type_frame is None or type_frame.shape[1] == 0:
        print(
            "Evaluate mode: the Excel file has no type column, "
            "using every valid row."
        )
        return None

    values = {
        str(value).strip().lower()
        for value in type_frame.iloc[:, 0].dropna()
    }

    if "test" in values:
        print(
            "Evaluate mode: using the Test rows. "
            "Pass --eval_split all to evaluate every row instead."
        )
        return "Test"

    warnings.warn(
        "The Excel file has a type column but no Test row, so every valid row "
        f"({sorted(values)}) is evaluated. If this table contains training "
        "images, the reported metrics will be optimistic. Pass --eval_split "
        "explicitly to silence this warning.",
        RuntimeWarning,
    )

    return None


def build_scheduler(optimizer, cfg):
    """
    Cosine annealing with a per-group floor.

    eta_min is an absolute learning rate in PyTorch. With one shared value the
    backbone (lr x multiplier) and the head converge to the same floor at the
    end of the schedule, so the intended 10:1 ratio becomes 1:1 exactly when the
    pretrained weights are the most fragile. Scaling the floor per group keeps
    the ratio.
    """
    group_lrs = [
        float(group["lr"])
        for group in optimizer.param_groups
    ]

    reference_lr = max(group_lrs) if group_lrs else 1.0

    eta_min = [
        cfg.MIN_LR * (lr / reference_lr if reference_lr > 0 else 1.0)
        for lr in group_lrs
    ]

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(int(cfg.NUM_EPOCHS), 1),
        eta_min=eta_min,
    )

    floor_text = ", ".join(
        f"{group.get('name', index)}={value:.3e}"
        for index, (group, value) in enumerate(
            zip(optimizer.param_groups, eta_min)
        )
    )

    print(
        f"CosineAnnealingLR: T_max={max(int(cfg.NUM_EPOCHS), 1)}, "
        f"per-group floor: {floor_text}"
    )

    return scheduler


def advance_scheduler(scheduler, num_steps):
    """
    Move a freshly built scheduler to the epoch it is resumed from.

    The state stored in a checkpoint carries the old T_max, so restoring it
    would pin the schedule to the previous --epochs and let the learning rate
    climb again once the loop runs past that point. Rebuilding the schedule and
    advancing it keeps the curve monotonic for the new total.
    """
    for _ in range(max(int(num_steps), 0)):
        scheduler.step()


def run(
    cfg,
    mode,
    checkpoint_path=None,
    checkpoint_data=None,
    output_dir_arg=None,
    project_name_arg=None,
):
    project_dir = resolve_project_dir(
        cfg,
        checkpoint_path,
        output_dir_arg,
        project_name_arg,
    )

    os.makedirs(
        project_dir,
        exist_ok=True,
    )

    cfg.PROJECT_DIR = project_dir
    cfg.PROJECT_NAME = os.path.basename(
        os.path.abspath(project_dir)
    )

    print(f"Project directory: {project_dir}")

    best_model_path = os.path.join(
        project_dir,
        "best_model.pth",
    )

    last_model_path = os.path.join(
        project_dir,
        "last_model.pth",
    )

    history_path = os.path.join(
        project_dir,
        "training_history.csv",
    )

    predictions_path = os.path.join(
        project_dir,
        "test_predictions.csv",
    )

    metrics_path = os.path.join(
        project_dir,
        "evaluation_metrics.csv",
    )

    train_transform, test_transform = build_transforms(
        cfg.INPUT_SIZE,
        cfg.IMAGE_MEAN,
        cfg.IMAGE_STD,
    )

    require_labels = True

    if mode == "evaluate":
        require_labels = excel_has_label_columns(
            cfg.EXCEL_PATH
        )

        if not require_labels:
            print(
                "The Excel file has no fovea_x/fovea_y columns: "
                "running in prediction-only mode."
            )

    if mode == "train":
        eval_split = "Test"
    else:
        eval_split = resolve_eval_split(cfg)

    eval_dataset = FoveaLocalizationDataset(
        excel_path=cfg.EXCEL_PATH,
        split=eval_split,
        transform=test_transform,
        input_size=cfg.INPUT_SIZE,
        require_labels=require_labels,
        verify_images=cfg.VERIFY_IMAGES,
    )

    eval_loader = build_dataloader(
        dataset=eval_dataset,
        cfg=cfg,
        shuffle=False,
    )

    if mode == "train":
        train_dataset = FoveaLocalizationDataset(
            excel_path=cfg.EXCEL_PATH,
            split="Train",
            transform=train_transform,
            input_size=cfg.INPUT_SIZE,
            require_labels=True,
            verify_images=cfg.VERIFY_IMAGES,
        )

        train_loader = build_dataloader(
            dataset=train_dataset,
            cfg=cfg,
            shuffle=True,
        )
    else:
        train_dataset = None
        train_loader = None

    # When training without a checkpoint, load the raw RETFound pretrained weights.
    # When resuming or evaluating, the full model weights come from the checkpoint,
    # so the raw RETFound pretrained weights need not be loaded again.
    should_load_pretrained = (
        mode == "train"
        and checkpoint_path is None
        and cfg.USE_PRETRAINED
    )

    model = build_model(
        cfg,
        load_pretrained=should_load_pretrained,
    )

    if mode == "train":
        # Trainability only matters while training. Configuring it during
        # evaluation printed "the entire backbone is fine-tuned" next to a run
        # that only does inference.
        configure_backbone_trainability(
            model,
            cfg,
        )

    model = model.to(cfg.DEVICE)

    total_params, trainable_params = (
        count_parameters(model)
    )

    print(
        f"Total parameters: {total_params:,}"
    )

    if mode == "train":
        print(
            f"Trainable parameters: {trainable_params:,} "
            f"({trainable_params / max(total_params, 1):.2%})"
        )

    criterion = nn.MSELoss()

    amp_enabled = (
        cfg.USE_AMP
        and cfg.DEVICE.type == "cuda"
    )

    scaler = create_grad_scaler(
        amp_enabled
    )

    if mode == "train":
        optimizer = build_optimizer(
            model,
            cfg,
        )

        scheduler = build_scheduler(
            optimizer,
            cfg,
        )

        start_epoch = 0
        best_loss = float("inf")

        if checkpoint_data is not None:
            start_epoch = int(
                checkpoint_data.get("epoch", 0)
            )

            best_loss = float(
                checkpoint_data.get(
                    "best_score",
                    float("inf"),
                )
            )

            load_checkpoint(
                checkpoint_path,
                model,
                cfg.DEVICE,
                optimizer=optimizer,
                scaler=scaler,
                checkpoint=checkpoint_data,
            )

            release_checkpoint_tensors(checkpoint_data)

            if start_epoch >= cfg.NUM_EPOCHS:
                raise ValueError(
                    f"The checkpoint was already trained for {start_epoch} epochs, "
                    f"but --epochs={cfg.NUM_EPOCHS}. "
                    "Please set --epochs to a larger total number of epochs."
                )

            advance_scheduler(
                scheduler,
                start_epoch,
            )

            print(
                f"Restored the localization checkpoint, "
                f"resuming from Epoch {start_epoch + 1}."
            )

            print(
                f"Current best validation loss: "
                f"{best_loss:.6f}"
            )

        for epoch in range(
            start_epoch,
            cfg.NUM_EPOCHS,
        ):
            apply_train_mode(model, cfg)

            running_loss = 0.0
            seen = 0
            skipped_batches = 0
            total_batches = 0

            progress = tqdm(
                train_loader,
                desc=(
                    f"Epoch "
                    f"{epoch + 1}/{cfg.NUM_EPOCHS}"
                ),
            )

            for (
                images,
                labels,
                _,
                _,
                has_label,
            ) in progress:
                total_batches += 1

                images = images.to(
                    cfg.DEVICE,
                    non_blocking=True,
                )

                labels = labels.to(
                    cfg.DEVICE,
                    non_blocking=True,
                )

                label_mask = has_label.to(
                    cfg.DEVICE
                ).bool()

                optimizer.zero_grad(
                    set_to_none=True
                )

                if not bool(label_mask.any()):
                    continue

                with get_amp_context(
                    amp_enabled
                ):
                    outputs = model(images)
                    loss = criterion(
                        outputs[label_mask],
                        labels[label_mask],
                    )

                if not torch.isfinite(loss):
                    # A single inf under fp16 used to abort a multi-hour run.
                    # The batch is skipped and the epoch reports how often.
                    skipped_batches += 1
                    optimizer.zero_grad(set_to_none=True)
                    continue

                scaler.scale(loss).backward()

                if cfg.MAX_GRAD_NORM > 0:
                    scaler.unscale_(optimizer)

                    torch.nn.utils.clip_grad_norm_(
                        [
                            parameter
                            for parameter
                            in model.parameters()
                            if parameter.requires_grad
                        ],
                        max_norm=cfg.MAX_GRAD_NORM,
                    )

                scaler.step(optimizer)
                scaler.update()

                batch_size = int(label_mask.sum().item())

                running_loss += (
                    loss.item() * batch_size
                )

                seen += batch_size

                progress.set_postfix(
                    loss=f"{loss.item():.6f}"
                )

            if skipped_batches > 0:
                warnings.warn(
                    f"Epoch {epoch + 1}: skipped {skipped_batches} batch(es) "
                    "with a non-finite loss.",
                    RuntimeWarning,
                )

            if seen == 0:
                raise RuntimeError(
                    "No sample in the training set could be read successfully."
                )

            if total_batches > 0 and skipped_batches > 0.5 * total_batches:
                raise RuntimeError(
                    f"Epoch {epoch + 1}: more than half of the batches "
                    f"({skipped_batches}/{total_batches}) had a non-finite loss. "
                    "Lower the learning rate or disable AMP with --no_amp."
                )

            train_loss = (
                running_loss / seen
            )

            metrics = run_inference(
                model=model,
                loader=eval_loader,
                cfg=cfg,
                criterion=criterion,
                collect_records=False,
                split_name="validation",
            )

            if metrics is None:
                raise RuntimeError(
                    "The validation split has no usable label. "
                    "Training needs a labelled Test split."
                )

            # First record the learning rate actually used in this epoch.
            lr_text = ", ".join(
                [
                    (
                        f"{group.get('name', index)}="
                        f"{group['lr']:.8f}"
                    )
                    for index, group
                    in enumerate(
                        optimizer.param_groups
                    )
                ]
            )

            print(
                f"Epoch {epoch + 1} | "
                f"Train Loss: {train_loss:.6f} | "
                f"Val Loss: {metrics['loss']:.6f} | "
                f"Mean Error: "
                f"{metrics['mean_euclidean_px']:.2f} px | "
                f"MAE(x/y): "
                f"{metrics['mae_x_px']:.2f}/"
                f"{metrics['mae_y_px']:.2f} px | "
                f"LR: {lr_text}"
            )

            append_training_history(
                csv_path=history_path,
                epoch=epoch + 1,
                train_loss=train_loss,
                metrics=metrics,
                optimizer=optimizer,
            )

            scheduler.step()

            is_final_epoch = (epoch + 1) == cfg.NUM_EPOCHS

            if (
                is_final_epoch
                or (epoch + 1) % max(int(cfg.SAVE_LAST_EVERY), 1) == 0
            ):
                save_checkpoint(
                    path=last_model_path,
                    epoch=epoch + 1,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    best_score=min(
                        best_loss,
                        metrics["loss"],
                    ),
                    cfg=cfg,
                )

            if metrics["loss"] < best_loss:
                best_loss = metrics["loss"]

                save_checkpoint(
                    path=best_model_path,
                    epoch=epoch + 1,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    best_score=best_loss,
                    cfg=cfg,
                )

                print(
                    "Best model saved, "
                    f"Val Loss: {best_loss:.6f}"
                )

        if os.path.isfile(best_model_path):
            print(
                "Training finished, running the final evaluation with the best model."
            )

            load_checkpoint(
                best_model_path,
                model,
                cfg.DEVICE,
            )
        else:
            # Happens when a resume never beats the best loss recorded in the
            # checkpoint: the new directory has no best_model.pth, and the old
            # version failed only after the whole run had finished.
            warnings.warn(
                "No epoch improved on the best validation loss stored in the "
                f"checkpoint, so {best_model_path} was not written. "
                "Falling back to last_model.pth.",
                RuntimeWarning,
            )

            load_checkpoint(
                last_model_path,
                model,
                cfg.DEVICE,
            )

    else:
        if not checkpoint_path:
            raise ValueError(
                "evaluate mode requires "
                "--checkpoint_path to specify a localization checkpoint."
            )

        load_checkpoint(
            checkpoint_path,
            model,
            cfg.DEVICE,
            checkpoint=checkpoint_data,
        )

        release_checkpoint_tensors(checkpoint_data)

        print(
            f"Loaded the evaluation model: {checkpoint_path}"
        )

    # One pass produces both the metrics and the per-image table.
    metrics, records = run_inference(
        model=model,
        loader=eval_loader,
        cfg=cfg,
        criterion=criterion,
        collect_records=True,
        split_name="evaluation",
    )

    print_metrics(metrics)

    if metrics is not None:
        save_evaluation_metrics(
            metrics=metrics,
            output_path=metrics_path,
        )

    export_predictions(
        records=records,
        output_path=predictions_path,
    )

    visualize_predictions(
        model=model,
        dataset=eval_dataset,
        cfg=cfg,
        num_images=5,
    )


# ============================================================
# Command-line arguments
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Fovea localization framework "
            "using RETFound-DINOv3"
        )
    )

    parser.add_argument(
        "--mode",
        default="train",
        choices=["train", "evaluate"],
    )

    parser.add_argument(
        "--excel_path",
        default="fovea_info.xlsx",
    )

    parser.add_argument(
        "--output_dir",
        default=None,
        help=(
            "Base directory for the results. When omitted, a dated project "
            "directory is created, except for resume/evaluate, which follow "
            "the checkpoint."
        ),
    )

    parser.add_argument(
        "--project_name",
        default=None,
        help=(
            "Explicit project directory name. Overrides the generated name, "
            "which contains date, arch, optimizer, batch size, lr, input size, "
            "seed and the freeze strategy."
        ),
    )

    parser.add_argument(
        "--gpu_id",
        default="0",
        help='GPU index, e.g. "0". Sets CUDA_VISIBLE_DEVICES.',
    )

    parser.add_argument(
        "--retfound_root",
        default=os.environ.get("RETFOUND_ROOT", ""),
        help=(
            "Root directory of the RETFound project. "
            "Defaults to the RETFOUND_ROOT environment variable."
        ),
    )

    parser.add_argument(
        "--pretrained_path",
        default=os.environ.get("RETFOUND_PRETRAINED", ""),
        help=(
            "Path to the raw RETFound-DINOv3 pretrained weights. "
            "Defaults to the RETFOUND_PRETRAINED environment variable. "
            "This argument initializes the backbone; "
            "it is not a localization-model checkpoint."
        ),
    )

    parser.add_argument(
        "--model_arch",
        default="dinov3_vitl16",
        help=(
            "RETFound-DINOv3 architecture name. "
            "It must match the pretrained weights."
        ),
    )

    parser.add_argument(
        "--optimizer",
        default="adamw",
        choices=["adamw", "adam", "sgd"],
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Base learning rate of the localization head.",
    )

    parser.add_argument(
        "--backbone_lr_multiplier",
        type=float,
        default=0.1,
        help=(
            "Learning-rate multiplier for the backbone. "
            "For example with lr=1e-4 and multiplier=0.1, "
            "the backbone lr becomes 1e-5."
        ),
    )

    parser.add_argument(
        "--batch_size",
        "--bs",
        dest="batch_size",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=200,
    )

    parser.add_argument(
        "--num_workers",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.01,
    )

    parser.add_argument(
        "--min_lr",
        type=float,
        default=1e-6,
        help=(
            "Cosine floor of the head learning rate. "
            "The backbone floor is scaled by its lr multiplier."
        ),
    )

    parser.add_argument(
        "--max_grad_norm",
        type=float,
        default=1.0,
        help=(
            "Gradient clipping threshold. "
            "0 disables gradient clipping."
        ),
    )

    parser.add_argument(
        "--head_hidden_dim",
        type=int,
        default=512,
    )

    parser.add_argument(
        "--head_dropout",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--head_input",
        default="cls",
        choices=["cls", "cls_mean"],
        help=(
            "Head input features. 'cls' uses the CLS token only (original "
            "behaviour, old checkpoints load unchanged). 'cls_mean' concatenates "
            "the CLS token with the mean patch token, which keeps some spatial "
            "information."
        ),
    )

    parser.add_argument(
        "--norm_mean",
        type=float,
        nargs=3,
        default=[0.485, 0.456, 0.406],
        metavar=("R", "G", "B"),
        help="Normalisation mean. Must match the RETFound pretraining statistics.",
    )

    parser.add_argument(
        "--norm_std",
        type=float,
        nargs=3,
        default=[0.229, 0.224, 0.225],
        metavar=("R", "G", "B"),
        help="Normalisation standard deviation. Must match the RETFound pretraining statistics.",
    )

    parser.add_argument(
        "--checkpoint_path",
        default=None,
        help=(
            "best_model.pth saved by this localization model "
            "or last_model.pth. "
            "Used for resuming or evaluation."
        ),
    )

    parser.add_argument(
        "--eval_split",
        default="auto",
        choices=["auto", "test", "train", "all"],
        help=(
            "Rows used by --mode evaluate: 'auto' takes the Test rows when the "
            "type column has them, otherwise every row; 'all' evaluates every "
            "valid row even if that includes training images."
        ),
    )

    parser.add_argument(
        "--no_pretrained",
        action="store_true",
        help="Do not load the RETFound-DINOv3 pretrained weights.",
    )

    parser.add_argument(
        "--pretrained_min_ratio",
        type=float,
        default=0.8,
        help=(
            "Minimum share of backbone parameters that must be loaded from the "
            "pretrained file. Below it the run stops."
        ),
    )

    parser.add_argument(
        "--allow_partial_pretrained",
        action="store_true",
        help="Downgrade a low pretrained loading ratio from an error to a warning.",
    )

    parser.add_argument(
        "--no_amp",
        action="store_true",
        help="Disable CUDA AMP mixed-precision training.",
    )

    parser.add_argument(
        "--freeze_backbone",
        action="store_true",
        help="Freeze the entire RETFound backbone.",
    )

    parser.add_argument(
        "--train_last_n_blocks",
        type=int,
        default=0,
        help=(
            "Fine-tune only the last N Transformer blocks of the backbone. "
            "0 means fine-tune the whole backbone. "
            "Cannot be used together with --freeze_backbone."
        ),
    )

    parser.add_argument(
        "--input_size",
        type=int,
        default=224,
        help=(
            "Height and width of the model input image. "
            "Must be a multiple of the patch size of the chosen architecture."
        ),
    )

    parser.add_argument(
        "--save_last_every",
        type=int,
        default=1,
        help=(
            "Write last_model.pth every N epochs. The final epoch is always "
            "written. Each file holds the full backbone and optimizer state, so "
            "a larger value saves a lot of I/O."
        ),
    )

    parser.add_argument(
        "--no_verify_images",
        action="store_true",
        help=(
            "Skip the PIL image check when the dataset is built. Faster on a "
            "slow filesystem, but a corrupt file will then only fail mid-run."
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=18,
    )

    return parser.parse_args()


# ============================================================
# Random seed
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    try:
        torch.use_deterministic_algorithms(
            True,
            warn_only=True,
        )
    except (AttributeError, TypeError):
        pass


# ============================================================
# Argument validation
# ============================================================

def infer_patch_size(model_arch):
    """
    Read the patch size from the architecture name, e.g. dinov3_vitl16 -> 16.
    """
    match = re.search(
        r"(\d+)$",
        str(model_arch).strip().lower(),
    )

    if not match:
        return 16

    patch_size = int(match.group(1))

    if patch_size in (8, 14, 16):
        return patch_size

    return 16


def validate_args(args):
    if args.lr <= 0:
        raise ValueError(
            "--lr must be greater than 0."
        )

    if args.min_lr <= 0:
        raise ValueError(
            "--min_lr must be greater than 0."
        )

    if args.min_lr > args.lr:
        raise ValueError(
            "--min_lr cannot be larger than --lr, otherwise the cosine schedule "
            "raises the learning rate instead of lowering it."
        )

    if args.backbone_lr_multiplier < 0:
        raise ValueError(
            "--backbone_lr_multiplier cannot be negative."
        )

    if args.batch_size <= 0:
        raise ValueError(
            "--batch_size must be greater than 0."
        )

    if args.epochs <= 0:
        raise ValueError(
            "--epochs must be greater than 0."
        )

    if args.num_workers < 0:
        raise ValueError(
            "--num_workers cannot be negative."
        )

    if args.weight_decay < 0:
        raise ValueError(
            "--weight_decay cannot be negative."
        )

    # A negative threshold silently disabled clipping, because the training loop
    # only clips when the value is positive.
    if args.max_grad_norm < 0:
        raise ValueError(
            "--max_grad_norm cannot be negative. Use 0 to disable clipping."
        )

    if args.input_size <= 0:
        raise ValueError(
            "--input_size must be greater than 0."
        )

    patch_size = infer_patch_size(args.model_arch)

    if args.input_size % patch_size != 0:
        raise ValueError(
            f"--input_size={args.input_size} is not a multiple of the patch size "
            f"({patch_size}) implied by --model_arch={args.model_arch}. "
            "The patch embedding cannot consume such an image."
        )

    if args.head_hidden_dim <= 0:
        raise ValueError(
            "--head_hidden_dim must be greater than 0."
        )

    if args.train_last_n_blocks < 0:
        raise ValueError(
            "--train_last_n_blocks cannot be negative."
        )

    if not 0.0 <= args.head_dropout < 1.0:
        raise ValueError(
            "--head_dropout must be within [0, 1)."
        )

    if args.save_last_every < 1:
        raise ValueError(
            "--save_last_every must be at least 1."
        )

    if not 0.0 < args.pretrained_min_ratio <= 1.0:
        raise ValueError(
            "--pretrained_min_ratio must be within (0, 1]."
        )

    if len(args.norm_std) != 3 or any(value <= 0 for value in args.norm_std):
        raise ValueError(
            "--norm_std needs three positive values."
        )

    if len(args.norm_mean) != 3:
        raise ValueError(
            "--norm_mean needs three values."
        )

    if (
        args.freeze_backbone
        and args.train_last_n_blocks > 0
    ):
        raise ValueError(
            "--freeze_backbone and "
            "--train_last_n_blocks cannot be used together."
        )

    if not str(args.gpu_id).strip():
        raise ValueError(
            "--gpu_id is empty. Pass a device index such as 0, or use "
            "CUDA_VISIBLE_DEVICES yourself."
        )

    if not str(args.retfound_root).strip():
        raise ValueError(
            "--retfound_root is required (or set the RETFOUND_ROOT "
            "environment variable)."
        )

    if not os.path.isdir(args.retfound_root):
        raise FileNotFoundError(
            f"RETFound project directory not found: {args.retfound_root}"
        )

    if args.checkpoint_path and not os.path.isfile(args.checkpoint_path):
        raise FileNotFoundError(
            f"Localization checkpoint not found: {args.checkpoint_path}"
        )

    if (
        args.mode == "evaluate"
        and not args.checkpoint_path
    ):
        raise ValueError(
            "evaluate mode requires "
            "--checkpoint_path."
        )

    if (
        args.mode == "train"
        and not args.no_pretrained
        and not args.checkpoint_path
    ):
        if not str(args.pretrained_path).strip():
            raise ValueError(
                "Training from scratch needs the RETFound pretrained weights: "
                "pass --pretrained_path (or set RETFOUND_PRETRAINED), "
                "or use --no_pretrained on purpose."
            )

        if not os.path.isfile(args.pretrained_path):
            raise FileNotFoundError(
                "RETFound-DINOv3 pretrained weights not found: "
                f"{args.pretrained_path}"
            )


# ============================================================
# Main function
# ============================================================

def main():
    args = parse_args()
    validate_args(args)

    # Must run before the RETFound model modules are imported, and after the
    # imports above. It only warns when the build cannot be patched.
    patch_torch_amp_compatibility()

    # Must be set before CUDA is used for the first time.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(
        args.gpu_id
    )

    set_seed(args.seed)

    cfg = Config()

    cfg.EXCEL_PATH = args.excel_path
    cfg.OUTPUT_DIR = (
        args.output_dir
        if args.output_dir
        else cfg.OUTPUT_DIR
    )
    cfg.PROJECT_NAME = args.project_name
    cfg.EVAL_SPLIT = args.eval_split

    cfg.RETFOUND_ROOT = args.retfound_root
    cfg.PRETRAINED_PATH = args.pretrained_path
    cfg.MODEL_ARCH = args.model_arch
    cfg.USE_PRETRAINED = not args.no_pretrained

    cfg.PRETRAINED_MIN_RATIO = args.pretrained_min_ratio
    cfg.ALLOW_PARTIAL_PRETRAINED = args.allow_partial_pretrained

    cfg.INPUT_SIZE = (
        args.input_size,
        args.input_size,
    )

    cfg.IMAGE_MEAN = tuple(
        float(value)
        for value in args.norm_mean
    )

    cfg.IMAGE_STD = tuple(
        float(value)
        for value in args.norm_std
    )

    cfg.OPTIMIZER = args.optimizer
    cfg.LEARNING_RATE = args.lr
    cfg.BACKBONE_LR_MULTIPLIER = (
        args.backbone_lr_multiplier
    )

    cfg.BATCH_SIZE = args.batch_size
    cfg.NUM_EPOCHS = args.epochs
    cfg.NUM_WORKERS = args.num_workers

    cfg.WEIGHT_DECAY = args.weight_decay
    cfg.MIN_LR = args.min_lr
    cfg.MAX_GRAD_NORM = args.max_grad_norm

    cfg.HEAD_HIDDEN_DIM = args.head_hidden_dim
    cfg.HEAD_DROPOUT = args.head_dropout
    cfg.HEAD_INPUT = args.head_input

    cfg.FREEZE_BACKBONE = args.freeze_backbone
    cfg.TRAIN_LAST_N_BLOCKS = (
        args.train_last_n_blocks
    )

    cfg.SAVE_LAST_EVERY = args.save_last_every
    cfg.VERIFY_IMAGES = not args.no_verify_images

    cfg.USE_AMP = not args.no_amp
    cfg.SEED = args.seed

    cfg.DEVICE = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    # The architecture is defined by the weights, so the checkpoint settings are
    # adopted before anything is built or printed.
    checkpoint_data = None

    if args.checkpoint_path:
        checkpoint_data = read_checkpoint(
            args.checkpoint_path,
            map_location="cpu",
        )

        adopt_checkpoint_settings(
            cfg,
            checkpoint_data,
            args.checkpoint_path,
        )

    print("=" * 70)
    print("RETFound-DINOv3 fovea localization")
    print("=" * 70)
    print(f"Mode: {args.mode}")
    print(f"Device: {cfg.DEVICE}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA runtime: {torch.version.cuda}")
    print(
        "torch.amp.custom_fwd: "
        f"{hasattr(torch.amp, 'custom_fwd')}"
    )
    print(
        "torch.amp.custom_bwd: "
        f"{hasattr(torch.amp, 'custom_bwd')}"
    )

    if cfg.DEVICE.type == "cuda":
        print(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )
    else:
        print(
            "CUDA is not available; training will run on the CPU."
        )

    print(
        f"Excel: "
        f"{os.path.abspath(cfg.EXCEL_PATH)}"
    )

    print(
        f"Evaluation split: {cfg.EVAL_SPLIT}"
    )

    print(
        f"RETFound project: "
        f"{os.path.abspath(cfg.RETFOUND_ROOT)}"
    )

    if cfg.USE_PRETRAINED and args.mode == "train" and not args.checkpoint_path:
        print(
            f"RETFound-DINOv3 weights: "
            f"{os.path.abspath(cfg.PRETRAINED_PATH)}"
        )

    print(
        f"Model arch: {cfg.MODEL_ARCH}"
    )

    print(
        f"Input size: {cfg.INPUT_SIZE}"
    )

    print(
        f"Normalisation: mean={cfg.IMAGE_MEAN}, std={cfg.IMAGE_STD}"
    )

    print(
        f"Head: input={cfg.HEAD_INPUT}, "
        f"hidden={cfg.HEAD_HIDDEN_DIM}, "
        f"dropout={cfg.HEAD_DROPOUT}"
    )

    print(
        f"Localization head lr: "
        f"{cfg.LEARNING_RATE}"
    )

    print(
        f"Backbone lr: "
        f"{cfg.LEARNING_RATE * cfg.BACKBONE_LR_MULTIPLIER}"
    )

    print(
        f"AMP: {cfg.USE_AMP and cfg.DEVICE.type == 'cuda'}"
    )

    print("=" * 70)

    run(
        cfg=cfg,
        mode=args.mode,
        checkpoint_path=args.checkpoint_path,
        checkpoint_data=checkpoint_data,
        output_dir_arg=args.output_dir,
        project_name_arg=args.project_name,
    )


if __name__ == "__main__":
    main()