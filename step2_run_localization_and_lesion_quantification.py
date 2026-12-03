# -*- coding: utf-8 -*-

"""
Fovea Localization and Lesion Quantification Pipeline

Main features
-------------
1. Runs after segmentation prediction is complete.
2. Loads pre-generated RGB segmentation masks.
3. Uses one ViT model to localize the macular center.
4. Calculates the optic disc center exclusively from the optic disc
   segmentation mask. If no optic disc is segmented, the optic disc
   center is reported as None; no other fallback source is used.
5. Generates ETDRS-based quantitative measurements. When the optic disc
   mask is empty or the macular center is unavailable, the ETDRS grid
   cannot be anchored, so the macular-to-disc boundary distance, every
   lesion area inside an ETDRS zone (*_in_*_area) and every lesion
   severity (*_severity) is reported as None instead of 0.
6. Uses the following segmentation classes:
       1: optic disc
       2: PPA
       3: advanced atrophy
       4: DCA
7. Adds normalized measurements:
       Distance_VDD = pixel distance / vertical optic disc diameter
       Area_DA = pixel area / optic disc area
7b. Adds two summary measurements that sum the DA-normalized lesion
    area over the nine ETDRS sub-regions:
       total_DCA_area_within_ETDRS_DA
       total_advanced_atrophy_area_within_ETDRS_DA
7c. PPA is quantified as a total area only. No PPA distance to the
    macular center, no PPA distance to the optic disc center, and no
    PPA area per ETDRS sub-region is produced.
8. Generates:
       a. Detailed CSV file
       b. Reconstructed color masks
       c. ETDRS visualization reports

How to run
----------
1. Update the paths and model information in AnalysisConfig.
2. Activate the required conda environment.
3. Run:
       python step2_run_localization_and_quantification_analysis.py
"""

import os
import glob
import math
from datetime import datetime

import cv2
import timm
import torch
import numpy as np
import pandas as pd
import torch.nn as nn
import albumentations as A

from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
from albumentations.pytorch import ToTensorV2


# ============================================================
# 1. Analysis Configuration
# ============================================================

class AnalysisConfig:
    def __init__(self):

        # --------------------------------------------------------
        # 1.1 Segmentation prediction directory
        # --------------------------------------------------------
        # This directory should contain the pre-colored RGB masks.
        self.NNUNET_PREDICTION_DIR = (
            "/data1/homes/proxen/"
            "HM_SegLocation_EDTRS_analysis/test_images_output"
        )

        # Updated class definitions.
        self.NNUNET_CLASS_MAP = {
            1: "optic disc",
            2: "PPA",
            3: "advanced atrophy",
            4: "DCA"
        }

        # --------------------------------------------------------
        # 1.2 Localization model
        # --------------------------------------------------------
        self.LOCALIZATION_MODEL_PATH = (
            "/data1/homes/proxen/"
            "HM_SegLocation_EDTRS_analysis/"
            "localization_model_weight/best_model.pth"
        )

        # --------------------------------------------------------
        # 1.3 Original image directories
        # --------------------------------------------------------
        self.INPUT_BASE_DIRS = [
            "/data1/homes/proxen/"
            "HM_SegLocation_EDTRS_analysis/test_images"
        ]

        # --------------------------------------------------------
        # 1.4 Output directory
        # --------------------------------------------------------
        date_time_str = datetime.now().strftime("%Y%m%d_%H%M%S")

        self.RESULT_ROOT = os.path.join(
            "/data1/homes/proxen/"
            "HM_SegLocation_EDTRS_analysis/261115results",
            f"{date_time_str}_ETDRS_Results"
        )

        # --------------------------------------------------------
        # 1.5 Processing parameters
        # --------------------------------------------------------
        self.DEVICE = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.BATCH_SIZE = 8
        self.LOC_IMG_SIZE = (224, 224)

        self.IMG_EXTENSIONS = [
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
            ".tiff",
            ".tif"
        ]

        # --------------------------------------------------------
        # 1.6 Localization model definitions
        # --------------------------------------------------------
        self.LOC_MODEL_NAME = "vit_large_patch16_224"
        self.NUM_COORDINATES = 4

        # --------------------------------------------------------
        # 1.7 Segmentation colors
        # --------------------------------------------------------
        # These RGB values must exactly match the mask colors.
        self.SEG_COLORS_RGB = {
            "optic disc": (0, 255, 0),        # Green
            "PPA": (255, 0, 0),               # Red
            "advanced atrophy": (255, 255, 0),# Yellow
            "DCA": (255, 165, 0)              # Orange
        }

        # Visualization colors.
        self.VIZ_COLORS = {
            "optic_disc": "rgba(0, 255, 0, 180)",
            "PPA": "rgba(255, 0, 0, 100)",
            "advanced_atrophy": "rgba(255, 255, 0, 120)",
            "DCA": "rgba(255, 165, 0, 110)",
            "etdrs_ring": "blue",
            "etdrs_line": "blue",
            "macula": "magenta",
            "optic_disc_centre": "cyan"
        }

        self.TEXT_COLOR = (255, 255, 255)
        self.FONT_SIZE = 24


# ============================================================
# 2. Model Definition
# ============================================================

class ViTLocalizer(nn.Module):
    def __init__(
        self,
        num_coordinates=4,
        model_name="vit_large_patch16_224"
    ):
        super().__init__()

        self.vit = timm.create_model(
            model_name,
            pretrained=False
        )

        self.vit.head = nn.Linear(
            self.vit.head.in_features,
            num_coordinates
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.vit(x))


# ============================================================
# 3. Model Loading
# ============================================================

def load_localization_model(cfg):
    print("Loading localization model...")

    models = {}

    models["localization"] = ViTLocalizer(
        num_coordinates=cfg.NUM_COORDINATES,
        model_name=cfg.LOC_MODEL_NAME
    ).to(cfg.DEVICE)

    checkpoint = torch.load(
        cfg.LOCALIZATION_MODEL_PATH,
        map_location=cfg.DEVICE
    )

    # Support both direct state_dict and checkpoint dictionaries.
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    # Remove the "module." prefix if the model was trained using DataParallel.
    if isinstance(checkpoint, dict):
        cleaned_checkpoint = {}

        for key, value in checkpoint.items():
            if key.startswith("module."):
                new_key = key[len("module."):]
            else:
                new_key = key

            cleaned_checkpoint[new_key] = value

        checkpoint = cleaned_checkpoint

    models["localization"].load_state_dict(checkpoint)
    models["localization"].eval()

    print("Localization model loaded successfully.")
    print(f"Localization device: {cfg.DEVICE}")

    return models


# ============================================================
# 4. Supporting Functions
# ============================================================

def safe_divide(numerator, denominator):
    """
    Safely divide two values.

    Returns
    -------
    float or None
        None is returned if the numerator is missing, the denominator
        is missing, or the denominator is zero or non-finite.
    """

    if numerator is None or denominator is None:
        return None

    try:
        numerator = float(numerator)
        denominator = float(denominator)
    except (TypeError, ValueError):
        return None

    if not np.isfinite(numerator):
        return None

    if not np.isfinite(denominator):
        return None

    if denominator <= 0:
        return None

    return numerator / denominator


def safe_sum(values):
    """
    Sum a sequence of numeric values.

    Returns
    -------
    float or None
        None is returned if the sequence is empty or if any element is
        None, so that a partially computable total is never reported as
        if it were a complete one.
    """

    values = list(values)

    if not values:
        return None

    total = 0.0

    for value in values:
        if value is None:
            return None

        try:
            value = float(value)
        except (TypeError, ValueError):
            return None

        if not np.isfinite(value):
            return None

        total += value

    return total


def get_severity_level(seg_mask, etdrs_masks_rings):
    """
    Assign severity according to the most central ETDRS region involved.

    Severity levels
    ---------------
    0: No lesion
    1: Lesion outside the ETDRS outer circle
    2: Lesion involving the outer ring
    3: Lesion involving the inner ring
    4: Lesion involving the central zone
    """

    if not np.any(seg_mask):
        return 0

    if np.any(
        np.logical_and(
            seg_mask,
            etdrs_masks_rings["center"]
        )
    ):
        return 4

    if np.any(
        np.logical_and(
            seg_mask,
            etdrs_masks_rings["inner_ring"]
        )
    ):
        return 3

    if np.any(
        np.logical_and(
            seg_mask,
            etdrs_masks_rings["outer_ring"]
        )
    ):
        return 2

    return 1


def add_normalized_metrics(results):
    """
    Add standardized distance and area measurements.

    Distance normalization
    ----------------------
    *_VDD = original pixel distance / vertical optic disc diameter

    Area normalization
    ------------------
    *_DA = original pixel area / optic disc area

    Notes
    -----
    1. Raw pixel measurements are preserved.
    2. If the vertical disc diameter is zero, all VDD-normalized
       measurements are set to None.
    3. If the optic disc area is zero, all DA-normalized
       measurements are set to None.
    """

    vertical_disc_diameter = results.get(
        "optic_disc_v_diameter",
        0
    )

    optic_disc_area = results.get(
        "optic_disc_area",
        0
    )

    current_keys = list(results.keys())

    for key in current_keys:
        value = results[key]

        # Normalize distance-related measurements.
        if key.endswith("_dist"):
            results[f"{key}_VDD"] = safe_divide(
                value,
                vertical_disc_diameter
            )

        # Normalize optic disc horizontal and vertical diameters as
        # length measurements.
        elif key in {
            "optic_disc_h_diameter",
            "optic_disc_v_diameter"
        }:
            results[f"{key}_VDD"] = safe_divide(
                value,
                vertical_disc_diameter
            )

        # Normalize all variables whose names end in "_area".
        if key.endswith("_area"):
            results[f"{key}_DA"] = safe_divide(
                value,
                optic_disc_area
            )

    return results


# ============================================================
# 5. ETDRS Measurement Function
# ============================================================

# Canonical ETDRS zone names.
# Kept as an explicit, fixed list so that the CSV schema is identical
# whether or not the ETDRS grid can be anchored.
ETDRS_ZONE_NAMES = (
    "center",
    "inner_top",
    "inner_left",
    "inner_bottom",
    "inner_right",
    "outer_top",
    "outer_left",
    "outer_bottom",
    "outer_right"
)

# Lesions that are broken down by ETDRS sub-region (area per zone,
# severity, and distances to the macular center / optic disc center).
# PPA is deliberately absent: it is reported as a total area only.
ETDRS_BREAKDOWN_LESIONS = (
    "DCA",
    "advanced_atrophy"
)


def calculate_detailed_etdrs_metrics(
    final_masks,
    loc_points,
    h,
    w
):
    """
    Calculate optic disc and ETDRS lesion measurements.

    Parameters
    ----------
    final_masks : dict
        Boolean segmentation masks.
    loc_points : tuple
        Tuple containing:
            macula_centre
            disc_centre
        disc_centre is derived exclusively from the optic disc
        segmentation mask and may be None when no optic disc was
        segmented. macula_centre may also be None.
    h : int
        Image height.
    w : int
        Image width.

    Returns
    -------
    dict
        Raw and normalized quantitative measurements.
    """

    macula_centre, disc_centre = loc_points

    results = {
        "image_width": w,
        "image_height": h
    }

    zero_mask = np.zeros(
        (h, w),
        dtype=bool
    )

    # --------------------------------------------------------
    # 5.1 Optic disc measurements
    # --------------------------------------------------------
    optic_disc_mask = final_masks.get(
        "optic disc",
        zero_mask
    )

    optic_disc_points_y, optic_disc_points_x = np.where(
        optic_disc_mask
    )

    optic_disc_area = int(np.sum(optic_disc_mask))

    results["optic_disc_area"] = optic_disc_area

    if optic_disc_points_x.size > 0:
        # Add 1 because pixel coordinates are inclusive.
        optic_disc_h_diameter = int(
            optic_disc_points_x.max()
            - optic_disc_points_x.min()
            + 1
        )

        optic_disc_v_diameter = int(
            optic_disc_points_y.max()
            - optic_disc_points_y.min()
            + 1
        )
    else:
        optic_disc_h_diameter = 0
        optic_disc_v_diameter = 0

    results["optic_disc_h_diameter"] = optic_disc_h_diameter
    results["optic_disc_v_diameter"] = optic_disc_v_diameter

    # --------------------------------------------------------
    # 5.2 Distance from macular center to nearest disc boundary
    # --------------------------------------------------------
    # None means "not measurable": the optic disc mask is empty or the
    # macular center is unavailable. It must not be confused with a
    # legitimate distance of 0.0, because the ETDRS radii are derived
    # from this value.
    fovea_to_disc_distance = None

    if (
        macula_centre is not None
        and optic_disc_points_x.size > 0
    ):
        optic_disc_points = np.column_stack(
            (
                optic_disc_points_x,
                optic_disc_points_y
            )
        ).astype(np.float32)

        macula_point = np.asarray(
            macula_centre,
            dtype=np.float32
        )

        distances = np.linalg.norm(
            optic_disc_points - macula_point,
            axis=1
        )

        fovea_to_disc_distance = float(
            np.min(distances)
        )

    results[
        "macula_to_optic_disc_boundary_dist"
    ] = fovea_to_disc_distance

    # Dynamic ETDRS radii.
    #
    # The ETDRS grid can only be anchored when the macular center is
    # available and the macular-to-disc boundary distance is a positive,
    # finite measurement. Otherwise every grid-dependent quantity is
    # reported as None instead of a plausible-looking 0.
    etdrs_grid_available = bool(
        macula_centre is not None
        and fovea_to_disc_distance is not None
        and np.isfinite(fovea_to_disc_distance)
        and fovea_to_disc_distance > 0.0
    )

    etdrs_radii = None
    etdrs_rings = None
    etdrs_9_zones = None

    if etdrs_grid_available:
        etdrs_radii = [
            fovea_to_disc_distance,
            fovea_to_disc_distance / 2.0,
            fovea_to_disc_distance / 6.0
        ]

        # ----------------------------------------------------
        # 5.3 Generate ETDRS rings
        # ----------------------------------------------------
        y_grid, x_grid = np.ogrid[:h, :w]

        dist_from_macula = np.sqrt(
            (x_grid - macula_centre[0]) ** 2
            + (y_grid - macula_centre[1]) ** 2
        )

        etdrs_rings = {
            "center": (
                dist_from_macula < etdrs_radii[2]
            ),
            "inner_ring": (
                (dist_from_macula >= etdrs_radii[2])
                & (dist_from_macula < etdrs_radii[1])
            ),
            "outer_ring": (
                (dist_from_macula >= etdrs_radii[1])
                & (dist_from_macula < etdrs_radii[0])
            )
        }

        # ------------------------------------------------
        # 5.4 Generate ETDRS quadrants
        # ------------------------------------------------
        angles = np.arctan2(
            macula_centre[1] - y_grid,
            x_grid - macula_centre[0]
        )

        q_top = (
            (angles > np.pi / 4)
            & (angles <= 3 * np.pi / 4)
        )

        q_left = (
            (angles > 3 * np.pi / 4)
            | (angles <= -3 * np.pi / 4)
        )

        q_bottom = (
            (angles > -3 * np.pi / 4)
            & (angles <= -np.pi / 4)
        )

        q_right = (
            (angles > -np.pi / 4)
            & (angles <= np.pi / 4)
        )

        etdrs_9_zones = {
            "center": etdrs_rings["center"],

            "inner_top": (
                etdrs_rings["inner_ring"] & q_top
            ),
            "inner_left": (
                etdrs_rings["inner_ring"] & q_left
            ),
            "inner_bottom": (
                etdrs_rings["inner_ring"] & q_bottom
            ),
            "inner_right": (
                etdrs_rings["inner_ring"] & q_right
            ),

            "outer_top": (
                etdrs_rings["outer_ring"] & q_top
            ),
            "outer_left": (
                etdrs_rings["outer_ring"] & q_left
            ),
            "outer_bottom": (
                etdrs_rings["outer_ring"] & q_bottom
            ),
            "outer_right": (
                etdrs_rings["outer_ring"] & q_right
            )
        }

    # --------------------------------------------------------
    # 5.5 Updated lesion definitions
    # --------------------------------------------------------
    lesion_masks = {
        "PPA": final_masks.get(
            "PPA",
            zero_mask
        ),
        "DCA": final_masks.get(
            "DCA",
            zero_mask
        ),
        "advanced_atrophy": final_masks.get(
            "advanced atrophy",
            zero_mask
        )
    }

    # --------------------------------------------------------
    # 5.6 Lesion measurements
    # --------------------------------------------------------
    for lesion_name, lesion_mask in lesion_masks.items():

        # Total lesion area.
        results[f"{lesion_name}_area"] = int(
            np.sum(lesion_mask)
        )

        # PPA is quantified as a total area only. Everything below
        # (severity, distances to the macular center / optic disc
        # center, per-zone areas) is restricted to the lesions listed
        # in ETDRS_BREAKDOWN_LESIONS.
        if lesion_name not in ETDRS_BREAKDOWN_LESIONS:
            continue

        # ETDRS-based severity.
        # Without an anchored ETDRS grid the "most central zone
        # involved" is undefined, so the severity is reported as None
        # instead of the misleading value 1 ("outside the ETDRS grid").
        if etdrs_grid_available:
            results[
                f"{lesion_name}_severity"
            ] = get_severity_level(
                lesion_mask,
                etdrs_rings
            )
        else:
            results[
                f"{lesion_name}_severity"
            ] = None

        lesion_points_y, lesion_points_x = np.where(
            lesion_mask
        )

        if lesion_points_x.size > 0:
            lesion_points = np.column_stack(
                (
                    lesion_points_x,
                    lesion_points_y
                )
            ).astype(np.float32)

            if macula_centre is not None:
                macula_array = np.asarray(
                    macula_centre,
                    dtype=np.float32
                )

                lesion_to_macula_dist = float(
                    np.min(
                        np.linalg.norm(
                            lesion_points - macula_array,
                            axis=1
                        )
                    )
                )
            else:
                lesion_to_macula_dist = None

            # The optic disc center comes exclusively from the optic
            # disc segmentation mask; it is None when no optic disc was
            # segmented.
            if disc_centre is not None:
                disc_array = np.asarray(
                    disc_centre,
                    dtype=np.float32
                )

                lesion_to_disc_centre_dist = float(
                    np.min(
                        np.linalg.norm(
                            lesion_points - disc_array,
                            axis=1
                        )
                    )
                )
            else:
                lesion_to_disc_centre_dist = None

            results[
                f"{lesion_name}_to_macula_dist"
            ] = lesion_to_macula_dist

            results[
                f"{lesion_name}_to_disc_centre_dist"
            ] = lesion_to_disc_centre_dist

        else:
            results[
                f"{lesion_name}_to_macula_dist"
            ] = None

            results[
                f"{lesion_name}_to_disc_centre_dist"
            ] = None

        # Lesion area in each ETDRS zone.
        # The zone list is fixed, so the reported fields are identical
        # whether or not the ETDRS grid could be anchored; only the
        # values differ (None when the grid is unavailable).
        if etdrs_9_zones is None:
            for zone_name in ETDRS_ZONE_NAMES:
                results[
                    f"{lesion_name}_in_{zone_name}_area"
                ] = None
        else:
            for zone_name, zone_mask in etdrs_9_zones.items():
                intersection_area = int(
                    np.sum(
                        np.logical_and(
                            lesion_mask,
                            zone_mask
                        )
                    )
                )

                results[
                    f"{lesion_name}_in_{zone_name}_area"
                ] = intersection_area

    # --------------------------------------------------------
    # 5.7 Macula-to-disc-center distance
    # --------------------------------------------------------
    # The optic disc center now comes exclusively from the optic disc
    # segmentation mask, so this distance is None when no optic disc
    # was segmented (or when the macular center is unavailable).
    if macula_centre is not None and disc_centre is not None:
        macula_to_disc_centre_dist = math.sqrt(
            (macula_centre[0] - disc_centre[0]) ** 2
            + (macula_centre[1] - disc_centre[1]) ** 2
        )

        results[
            "macula_to_optic_disc_centre_dist"
        ] = float(macula_to_disc_centre_dist)
    else:
        results[
            "macula_to_optic_disc_centre_dist"
        ] = None

    # Only used for visualization.
    results["etdrs_radii_for_viz"] = etdrs_radii

    # --------------------------------------------------------
    # 5.8 Add VDD and DA standardized results
    # --------------------------------------------------------
    results = add_normalized_metrics(results)

    # --------------------------------------------------------
    # 5.9 DA-normalized lesion area summed over the ETDRS sub-regions
    # --------------------------------------------------------
    # For each lesion that is broken down by ETDRS sub-region, the
    # DA-normalized area of the nine zones is summed. This must run
    # after add_normalized_metrics(), because the *_area_DA fields are
    # created there. If the ETDRS grid could not be anchored, every
    # zone area is None and so is the total.
    for lesion_name in ETDRS_BREAKDOWN_LESIONS:
        total_area_within_etdrs_da = safe_sum(
            results.get(
                f"{lesion_name}_in_{zone_name}_area_DA"
            )
            for zone_name in ETDRS_ZONE_NAMES
        )

        results[
            f"total_{lesion_name}_area_within_ETDRS_DA"
        ] = total_area_within_etdrs_da

    return results


# ============================================================
# 6. Mask and Visualization Supporting Functions
# ============================================================

def get_visualization_key(class_name):
    """
    Convert a segmentation class name into the corresponding
    visualization color dictionary key.
    """

    return (
        class_name
        .replace(" (", "_")
        .replace(")", "")
        .replace(" ", "_")
    )


def load_font(font_size):
    """
    Load a font using several commonly available font paths.
    """

    candidate_fonts = [
        "arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf"
    ]

    for font_path in candidate_fonts:
        try:
            return ImageFont.truetype(
                font_path,
                font_size
            )
        except IOError:
            continue

    return ImageFont.load_default()


def get_relative_image_path(current_path, cfg):
    """
    Generate a stable relative path for saving outputs.

    If an image belongs to one of INPUT_BASE_DIRS, its path relative
    to that base directory is used. Otherwise, only the filename is used.
    """

    current_abs_path = os.path.abspath(current_path)

    for base_dir in cfg.INPUT_BASE_DIRS:
        base_abs_path = os.path.abspath(base_dir)

        try:
            common_path = os.path.commonpath(
                [current_abs_path, base_abs_path]
            )
        except ValueError:
            continue

        if common_path == base_abs_path:
            return os.path.relpath(
                current_abs_path,
                start=base_abs_path
            )

    return os.path.basename(current_path)


# ============================================================
# 7. Core Processing and Saving Workflow
# ============================================================

def process_and_save_results(
    models,
    image_paths,
    mask_lookup,
    cfg
):
    imagenet_mean = (
        0.485,
        0.456,
        0.406
    )

    imagenet_std = (
        0.229,
        0.224,
        0.225
    )

    transform_loc = A.Compose(
        [
            A.Resize(*cfg.LOC_IMG_SIZE),
            A.Normalize(
                mean=imagenet_mean,
                std=imagenet_std
            ),
            ToTensorV2()
        ]
    )

    all_results_data = []

    processed_count = 0
    skipped_count = 0

    for i in tqdm(
        range(0, len(image_paths), cfg.BATCH_SIZE),
        desc="Processing image batches"
    ):
        batch_paths = image_paths[
            i:i + cfg.BATCH_SIZE
        ]

        batch_tensors_loc = []
        original_images = []
        original_sizes = []
        valid_batch_paths = []
        batch_basenames = []

        # ----------------------------------------------------
        # 7.1 Load original images
        # ----------------------------------------------------
        for img_path in batch_paths:
            try:
                with Image.open(img_path) as input_image:
                    image = input_image.convert("RGB")
            except Exception as error:
                print(
                    f"Warning: could not read the original image {img_path}. "
                    f"Error: {error}"
                )
                skipped_count += 1
                continue

            original_images.append(image)
            original_sizes.append(image.size)
            valid_batch_paths.append(img_path)

            basename = os.path.splitext(
                os.path.basename(img_path)
            )[0]

            batch_basenames.append(basename)

            image_np = np.asarray(image)

            transformed = transform_loc(
                image=image_np
            )

            batch_tensors_loc.append(
                transformed["image"]
            )

        if not batch_tensors_loc:
            continue

        batch_loc = torch.stack(
            batch_tensors_loc
        ).to(cfg.DEVICE)

        # ----------------------------------------------------
        # 7.2 Run localization model
        # ----------------------------------------------------
        with torch.no_grad():
            loc_preds_raw = models[
                "localization"
            ](batch_loc)

        loc_preds = (
            loc_preds_raw
            .detach()
            .cpu()
            .numpy()
        )

        # ----------------------------------------------------
        # 7.3 Process every image in the batch
        # ----------------------------------------------------
        for j, current_path in enumerate(
            valid_batch_paths
        ):
            orig_w, orig_h = original_sizes[j]
            basename = batch_basenames[j]

            expected_normalized_key = (
                f"{basename.lower()}_mask"
            )

            mask_path = mask_lookup.get(
                expected_normalized_key
            )

            if not mask_path:
                fallback_key = basename.lower()

                if mask_lookup.get(fallback_key):
                    print(
                        f"Warning: could not find "
                        f"'{expected_normalized_key}', "
                        f"but found '{fallback_key}' instead."
                    )
                    print(
                        "      Please check whether the segmentation result is missing the "
                        f"'_mask' suffix. Skipping file: {basename}"
                    )
                else:
                    print(
                        "Warning: in the mask lookup table "
                        f"({len(mask_lookup)} entries) "
                        f"the key '{expected_normalized_key}' was not found. "
                        f"Skipping file: {basename}"
                    )

                skipped_count += 1
                continue

            if not os.path.exists(mask_path):
                print(
                    f"Warning: the path {mask_path} in the lookup table "
                    f"is no longer valid. Skipping file: {basename}"
                )

                skipped_count += 1
                continue

            # ------------------------------------------------
            # 7.4 Read RGB segmentation mask
            # ------------------------------------------------
            color_mask_bgr = cv2.imread(
                mask_path,
                cv2.IMREAD_COLOR
            )

            if color_mask_bgr is None:
                print(
                    f"Warning: could not read the mask file {mask_path}. "
                    f"Skipping file: {basename}"
                )

                skipped_count += 1
                continue

            color_mask_rgb = cv2.cvtColor(
                color_mask_bgr,
                cv2.COLOR_BGR2RGB
            )

            # Resize with nearest-neighbor interpolation to
            # preserve exact RGB class values.
            if color_mask_rgb.shape[:2] != (
                orig_h,
                orig_w
            ):
                multiclass_mask = cv2.resize(
                    color_mask_rgb,
                    (orig_w, orig_h),
                    interpolation=cv2.INTER_NEAREST
                )
            else:
                multiclass_mask = color_mask_rgb

            # ------------------------------------------------
            # 7.5 Reconstruct class-specific Boolean masks
            # ------------------------------------------------
            final_masks = {}

            for (
                class_name,
                rgb_tuple
            ) in cfg.SEG_COLORS_RGB.items():

                color_to_find = np.asarray(
                    rgb_tuple,
                    dtype=np.uint8
                )

                final_masks[class_name] = np.all(
                    multiclass_mask == color_to_find,
                    axis=2
                )

            # ------------------------------------------------
            # 7.6 Remove overlap between lesions and optic disc
            # ------------------------------------------------
            if "optic disc" in final_masks:
                authoritative_disc_mask = final_masks[
                    "optic disc"
                ]

                for class_name in list(
                    final_masks.keys()
                ):
                    if class_name != "optic disc":
                        final_masks[class_name][
                            authoritative_disc_mask
                        ] = False

            # ------------------------------------------------
            # 7.7 Localization points
            # ------------------------------------------------
            loc_pred = loc_preds[j]

            macula_x = float(
                np.clip(
                    loc_pred[0] * orig_w,
                    0,
                    max(orig_w - 1, 0)
                )
            )

            macula_y = float(
                np.clip(
                    loc_pred[1] * orig_h,
                    0,
                    max(orig_h - 1, 0)
                )
            )

            macula_pt = (
                macula_x,
                macula_y
            )

            # The optic disc center must come exclusively from the
            # optic disc segmentation mask. The localization head also
            # predicts a disc coordinate pair (loc_pred[2], loc_pred[3]),
            # but it is intentionally NOT used here: no fallback source
            # is allowed. When no optic disc is segmented, the center
            # stays None.
            disc_pt = None

            optic_disc_mask = final_masks.get(
                "optic disc"
            )

            # Calculate the segmentation-based optic disc center.
            if (
                optic_disc_mask is not None
                and np.any(optic_disc_mask)
            ):
                mask_uint8 = optic_disc_mask.astype(
                    np.uint8
                )

                moments = cv2.moments(
                    mask_uint8
                )

                if moments["m00"] > 0:
                    cx = float(
                        moments["m10"]
                        / moments["m00"]
                    )

                    cy = float(
                        moments["m01"]
                        / moments["m00"]
                    )

                    disc_pt = (
                        cx,
                        cy
                    )

            # ------------------------------------------------
            # 7.8 Quantitative analysis
            # ------------------------------------------------
            etdrs_results = (
                calculate_detailed_etdrs_metrics(
                    final_masks=final_masks,
                    loc_points=(
                        macula_pt,
                        disc_pt
                    ),
                    h=orig_h,
                    w=orig_w
                )
            )

            etdrs_results["filename"] = (
                os.path.basename(current_path)
            )

            all_results_data.append(
                etdrs_results
            )

            # ------------------------------------------------
            # 7.9 Output relative path
            # ------------------------------------------------
            relative_path = get_relative_image_path(
                current_path,
                cfg
            )

            relative_path_without_extension = (
                os.path.splitext(
                    relative_path
                )[0]
            )

            # ------------------------------------------------
            # 7.10 Save reconstructed color mask
            # ------------------------------------------------
            color_mask_img = np.zeros(
                (orig_h, orig_w, 3),
                dtype=np.uint8
            )

            # Draw lesions first and optic disc last.
            mask_save_order = [
                "PPA",
                "DCA",
                "advanced atrophy",
                "optic disc"
            ]

            for name in mask_save_order:
                mask = final_masks.get(name)

                if (
                    mask is not None
                    and name in cfg.SEG_COLORS_RGB
                ):
                    color_mask_img[mask] = (
                        cfg.SEG_COLORS_RGB[name]
                    )

            mask_save_path = os.path.join(
                cfg.RESULT_ROOT,
                "color_masks",
                relative_path_without_extension
                + "_mask.png"
            )

            os.makedirs(
                os.path.dirname(mask_save_path),
                exist_ok=True
            )

            Image.fromarray(
                color_mask_img
            ).save(mask_save_path)

            # ------------------------------------------------
            # 7.11 Create visualization
            # ------------------------------------------------
            font = load_font(
                cfg.FONT_SIZE
            )

            viz_img = original_images[j].copy()

            overlay_pil = Image.new(
                "RGBA",
                viz_img.size,
                (0, 0, 0, 0)
            )

            draw = ImageDraw.Draw(
                overlay_pil,
                "RGBA"
            )

            draw_order = [
                "PPA",
                "DCA",
                "advanced atrophy",
                "optic disc"
            ]

            for name in draw_order:
                mask = final_masks.get(name)

                if mask is None or not np.any(mask):
                    continue

                contours, _ = cv2.findContours(
                    mask.astype(np.uint8),
                    cv2.RETR_TREE,
                    cv2.CHAIN_APPROX_SIMPLE
                )

                viz_key = get_visualization_key(
                    name
                )

                fill_color = cfg.VIZ_COLORS.get(
                    viz_key
                )

                if fill_color is None:
                    continue

                for contour in contours:
                    squeezed_contour = (
                        contour.squeeze()
                    )

                    if squeezed_contour.ndim == 1:
                        point = tuple(
                            int(v)
                            for v in squeezed_contour
                        )

                        draw.point(
                            point,
                            fill=fill_color
                        )

                    elif (
                        squeezed_contour.ndim == 2
                        and squeezed_contour.shape[0] >= 2
                    ):
                        polygon_points = [
                            tuple(
                                int(v)
                                for v in point
                            )
                            for point
                            in squeezed_contour
                        ]

                        draw.polygon(
                            polygon_points,
                            fill=fill_color
                        )

            viz_img.paste(
                overlay_pil,
                (0, 0),
                overlay_pil
            )

            draw_final = ImageDraw.Draw(
                viz_img,
                "RGBA"
            )

            # ------------------------------------------------
            # 7.12 Draw ETDRS grid
            # ------------------------------------------------
            etdrs_radii = etdrs_results[
                "etdrs_radii_for_viz"
            ]

            if (
                etdrs_radii is not None
                and etdrs_radii[0] > 0
            ):
                for radius in etdrs_radii:
                    draw_final.ellipse(
                        [
                            (
                                macula_pt[0] - radius,
                                macula_pt[1] - radius
                            ),
                            (
                                macula_pt[0] + radius,
                                macula_pt[1] + radius
                            )
                        ],
                        outline=cfg.VIZ_COLORS[
                            "etdrs_ring"
                        ],
                        width=2
                    )

                r_outer = etdrs_radii[0]
                r_center = etdrs_radii[2]

                cx, cy = macula_pt
                offset = 1.0 / math.sqrt(2.0)

                # Upper-left radial line.
                draw_final.line(
                    [
                        (
                            cx - r_outer * offset,
                            cy - r_outer * offset
                        ),
                        (
                            cx - r_center * offset,
                            cy - r_center * offset
                        )
                    ],
                    fill=cfg.VIZ_COLORS[
                        "etdrs_line"
                    ],
                    width=2
                )

                # Lower-right radial line.
                draw_final.line(
                    [
                        (
                            cx + r_center * offset,
                            cy + r_center * offset
                        ),
                        (
                            cx + r_outer * offset,
                            cy + r_outer * offset
                        )
                    ],
                    fill=cfg.VIZ_COLORS[
                        "etdrs_line"
                    ],
                    width=2
                )

                # Lower-left radial line.
                draw_final.line(
                    [
                        (
                            cx - r_outer * offset,
                            cy + r_outer * offset
                        ),
                        (
                            cx - r_center * offset,
                            cy + r_center * offset
                        )
                    ],
                    fill=cfg.VIZ_COLORS[
                        "etdrs_line"
                    ],
                    width=2
                )

                # Upper-right radial line.
                draw_final.line(
                    [
                        (
                            cx + r_center * offset,
                            cy - r_center * offset
                        ),
                        (
                            cx + r_outer * offset,
                            cy - r_outer * offset
                        )
                    ],
                    fill=cfg.VIZ_COLORS[
                        "etdrs_line"
                    ],
                    width=2
                )

            # Draw macular center.
            draw_final.ellipse(
                (
                    macula_pt[0] - 5,
                    macula_pt[1] - 5,
                    macula_pt[0] + 5,
                    macula_pt[1] + 5
                ),
                fill=cfg.VIZ_COLORS["macula"]
            )

            # Draw optic disc center.
            # Only drawn when the center comes from the optic disc
            # segmentation mask; nothing is drawn when it is None.
            if disc_pt is not None:
                draw_final.ellipse(
                    (
                        disc_pt[0] - 5,
                        disc_pt[1] - 5,
                        disc_pt[0] + 5,
                        disc_pt[1] + 5
                    ),
                    fill=cfg.VIZ_COLORS[
                        "optic_disc_centre"
                    ]
                )

            # ------------------------------------------------
            # 7.13 Visualization report text
            # ------------------------------------------------
            optic_disc_area_da = etdrs_results.get(
                "optic_disc_area_DA"
            )

            optic_disc_vdd = etdrs_results.get(
                "optic_disc_v_diameter_VDD"
            )

            macula_disc_dist_vdd = etdrs_results.get(
                "macula_to_optic_disc_centre_dist_VDD"
            )

            macula_disc_centre_dist = etdrs_results.get(
                "macula_to_optic_disc_centre_dist"
            )

            optic_disc_area_da_text = (
                "NA"
                if optic_disc_area_da is None
                else f"{optic_disc_area_da:.4f}"
            )

            optic_disc_vdd_text = (
                "NA"
                if optic_disc_vdd is None
                else f"{optic_disc_vdd:.4f}"
            )

            macula_disc_dist_vdd_text = (
                "NA"
                if macula_disc_dist_vdd is None
                else f"{macula_disc_dist_vdd:.4f}"
            )

            macula_disc_centre_dist_text = (
                "NA"
                if macula_disc_centre_dist is None
                else f"{macula_disc_centre_dist:.2f}"
            )

            text_lines = [
                f"File: {etdrs_results['filename']}",
                f"Image Size: {orig_w} x {orig_h} px",
                (
                    "Optic Disc Area: "
                    f"{etdrs_results['optic_disc_area']:.2f} px2 "
                    f"| DA={optic_disc_area_da_text}"
                ),
                (
                    "Vertical Disc Diameter: "
                    f"{etdrs_results['optic_disc_v_diameter']:.2f} px "
                    f"| VDD={optic_disc_vdd_text}"
                ),
                (
                    "Macula-Disc Centre Distance: "
                    f"{macula_disc_centre_dist_text} px "
                    f"| VDD={macula_disc_dist_vdd_text}"
                ),
                "-" * 50
            ]

            # ------------------------------------------------
            # 7.13.1 PPA report (total area only)
            # ------------------------------------------------
            ppa_area = etdrs_results.get(
                "PPA_area",
                0
            )

            ppa_area_da = etdrs_results.get(
                "PPA_area_DA"
            )

            ppa_area_da_text = (
                "NA"
                if ppa_area_da is None
                else f"{ppa_area_da:.4f}"
            )

            text_lines.extend(
                [
                    "--- PPA ANALYSIS ---",
                    (
                        f"Total Area: {ppa_area:.2f} px2 "
                        f"| DA={ppa_area_da_text}"
                    ),
                    "-" * 40
                ]
            )

            # ------------------------------------------------
            # 7.13.2 Lesions broken down by ETDRS sub-region
            # ------------------------------------------------
            report_lesions = [
                ("DCA", "DCA"),
                (
                    "advanced_atrophy",
                    "ADVANCED ATROPHY"
                )
            ]

            for lesion_key, lesion_label in report_lesions:

                lesion_area = etdrs_results.get(
                    f"{lesion_key}_area",
                    0
                )

                lesion_area_da = etdrs_results.get(
                    f"{lesion_key}_area_DA"
                )

                lesion_severity = etdrs_results.get(
                    f"{lesion_key}_severity",
                    0
                )

                lesion_to_macula_dist = (
                    etdrs_results.get(
                        f"{lesion_key}_to_macula_dist"
                    )
                )

                lesion_to_macula_dist_vdd = (
                    etdrs_results.get(
                        f"{lesion_key}_to_macula_dist_VDD"
                    )
                )

                lesion_to_disc_dist = (
                    etdrs_results.get(
                        f"{lesion_key}_to_disc_centre_dist"
                    )
                )

                lesion_to_disc_dist_vdd = (
                    etdrs_results.get(
                        f"{lesion_key}_to_disc_centre_dist_VDD"
                    )
                )

                lesion_area_da_text = (
                    "NA"
                    if lesion_area_da is None
                    else f"{lesion_area_da:.4f}"
                )

                lesion_to_macula_text = (
                    "NA"
                    if lesion_to_macula_dist is None
                    else f"{lesion_to_macula_dist:.2f}"
                )

                lesion_to_macula_vdd_text = (
                    "NA"
                    if lesion_to_macula_dist_vdd is None
                    else f"{lesion_to_macula_dist_vdd:.4f}"
                )

                lesion_to_disc_text = (
                    "NA"
                    if lesion_to_disc_dist is None
                    else f"{lesion_to_disc_dist:.2f}"
                )

                lesion_to_disc_vdd_text = (
                    "NA"
                    if lesion_to_disc_dist_vdd is None
                    else f"{lesion_to_disc_dist_vdd:.4f}"
                )

                lesion_severity_text = (
                    "NA"
                    if lesion_severity is None
                    else f"{lesion_severity}"
                )

                text_lines.extend(
                    [
                        f"--- {lesion_label} ANALYSIS ---",
                        (
                            f"Total Area: {lesion_area:.2f} px2 "
                            f"| DA={lesion_area_da_text} "
                            f"| Severity={lesion_severity_text}"
                        ),
                        (
                            "Distance to Macula: "
                            f"{lesion_to_macula_text} px "
                            f"| VDD={lesion_to_macula_vdd_text}"
                        ),
                        (
                            "Distance to Disc Centre: "
                            f"{lesion_to_disc_text} px "
                            f"| VDD={lesion_to_disc_vdd_text}"
                        ),
                        "Area Distribution in ETDRS Zones:"
                    ]
                )

                zone_layout = [
                    ("center", "Center"),
                    ("inner_top", "Inner Top"),
                    ("inner_bottom", "Inner Bottom"),
                    ("inner_left", "Inner Left"),
                    ("inner_right", "Inner Right"),
                    ("outer_top", "Outer Top"),
                    ("outer_bottom", "Outer Bottom"),
                    ("outer_left", "Outer Left"),
                    ("outer_right", "Outer Right")
                ]

                for zone_key, zone_label in zone_layout:
                    zone_area_key = (
                        f"{lesion_key}_in_"
                        f"{zone_key}_area"
                    )

                    zone_area_da_key = (
                        f"{zone_area_key}_DA"
                    )

                    zone_area = etdrs_results.get(
                        zone_area_key,
                        0
                    )

                    zone_area_da = etdrs_results.get(
                        zone_area_da_key
                    )

                    zone_area_text = (
                        "NA"
                        if zone_area is None
                        else f"{zone_area:.2f}"
                    )

                    zone_area_da_text = (
                        "NA"
                        if zone_area_da is None
                        else f"{zone_area_da:.4f}"
                    )

                    text_lines.append(
                        f"  {zone_label}: "
                        f"{zone_area_text} px2 "
                        f"| DA={zone_area_da_text}"
                    )

                total_within_etdrs_da = etdrs_results.get(
                    f"total_{lesion_key}_area_within_ETDRS_DA"
                )

                total_within_etdrs_da_text = (
                    "NA"
                    if total_within_etdrs_da is None
                    else f"{total_within_etdrs_da:.4f}"
                )

                text_lines.append(
                    "Total within ETDRS (DA): "
                    f"{total_within_etdrs_da_text}"
                )

                text_lines.append(
                    "-" * 40
                )

            # ------------------------------------------------
            # 7.14 Combine image and text report
            # ------------------------------------------------
            line_spacing = cfg.FONT_SIZE + 5

            text_height = (
                line_spacing * len(text_lines)
                + 20
            )

            combined_img = Image.new(
                "RGB",
                (
                    orig_w,
                    orig_h + text_height
                ),
                color="black"
            )

            combined_img.paste(
                viz_img,
                (0, 0)
            )

            draw_combined = ImageDraw.Draw(
                combined_img
            )

            y_offset = orig_h + 10

            for line in text_lines:
                draw_combined.text(
                    (10, y_offset),
                    line,
                    fill=cfg.TEXT_COLOR,
                    font=font
                )

                y_offset += line_spacing

            viz_save_path = os.path.join(
                cfg.RESULT_ROOT,
                "visualizations",
                relative_path_without_extension
                + "_report.png"
            )

            os.makedirs(
                os.path.dirname(viz_save_path),
                exist_ok=True
            )

            combined_img.save(
                viz_save_path
            )

            processed_count += 1

    return (
        all_results_data,
        processed_count,
        skipped_count
    )


# ============================================================
# 8. Main Execution
# ============================================================

if __name__ == "__main__":

    cfg = AnalysisConfig()

    os.makedirs(
        cfg.RESULT_ROOT,
        exist_ok=True
    )

    print(
        "--- Step 1: load the localization model ---"
    )

    models = load_localization_model(
        cfg
    )

    print(
        "\n--- Step 2: collect the original image files "
        "(for localization and visualization) ---"
    )

    all_image_files = []

    for base_dir in cfg.INPUT_BASE_DIRS:
        for extension in cfg.IMG_EXTENSIONS:

            # Match lower-case extensions.
            all_image_files.extend(
                glob.glob(
                    os.path.join(
                        base_dir,
                        "**",
                        f"*{extension}"
                    ),
                    recursive=True
                )
            )

            # Match upper-case extensions.
            all_image_files.extend(
                glob.glob(
                    os.path.join(
                        base_dir,
                        "**",
                        f"*{extension.upper()}"
                    ),
                    recursive=True
                )
            )

    all_image_files = sorted(
        list(set(all_image_files))
    )

    if all_image_files:
        print(
            f"\nFound {len(all_image_files)} original images."
        )

        print(
            "\n--- Step 2.5: pre-scan and build the "
            "mask lookup table (case-insensitive) ---"
        )

        mask_lookup = {}

        all_mask_files = glob.glob(
            os.path.join(
                cfg.NNUNET_PREDICTION_DIR,
                "**",
                "*.png"
            ),
            recursive=True
        )

        # Also support uppercase PNG extension.
        all_mask_files.extend(
            glob.glob(
                os.path.join(
                    cfg.NNUNET_PREDICTION_DIR,
                    "**",
                    "*.PNG"
                ),
                recursive=True
            )
        )

        all_mask_files = sorted(
            list(set(all_mask_files))
        )

        print(
            f"In {cfg.NNUNET_PREDICTION_DIR} "
            f"and its sub-folders, found "
            f"{len(all_mask_files)} PNG files."
        )

        for mask_path in all_mask_files:
            mask_basename = os.path.splitext(
                os.path.basename(mask_path)
            )[0]

            normalized_key = (
                mask_basename.lower()
            )

            if normalized_key in mask_lookup:
                print(
                    "  Warning: duplicate normalized "
                    f"mask key '{normalized_key}'."
                )

                print(
                    "        Old path: "
                    f"{mask_lookup[normalized_key]}"
                )

                print(
                    f"        New path: {mask_path}"
                )

                print(
                    "        The first path found will be used."
                )

            else:
                mask_lookup[
                    normalized_key
                ] = mask_path

        print(
            "Mask lookup table built "
            f"({len(mask_lookup)} unique keys)."
        )

        print(
            "\n--- Step 3: run the integrated analysis and quantification "
            "(using the mask lookup table) ---"
        )

        (
            results,
            processed,
            skipped
        ) = process_and_save_results(
            models=models,
            image_paths=all_image_files,
            mask_lookup=mask_lookup,
            cfg=cfg
        )

        if not results:
            print(
                "\n[ERROR] 0 files were processed successfully "
                f"({skipped} skipped)."
            )

            print(
                "Please check whether the segmentation prediction paths and the original image paths "
                "correspond correctly, for example whether the "
                "'_mask' suffix exists."
            )

            print(
                "Also check whether "
                "SEG_COLORS_RGB in AnalysisConfig matches the "
                "colors in the mask images exactly."
            )

            raise SystemExit(1)

        # ----------------------------------------------------
        # 8.1 Create result table
        # ----------------------------------------------------
        df = pd.DataFrame(
            results
        )

        # Remove visualization-only object from CSV.
        if "etdrs_radii_for_viz" in df.columns:
            df = df.drop(
                columns=["etdrs_radii_for_viz"]
            )

        # Put filename and image information first.
        preferred_first_columns = [
            "filename",
            "image_width",
            "image_height",
            "optic_disc_area",
            "optic_disc_area_DA",
            "optic_disc_h_diameter",
            "optic_disc_h_diameter_VDD",
            "optic_disc_v_diameter",
            "optic_disc_v_diameter_VDD",
            "macula_to_optic_disc_boundary_dist",
            "macula_to_optic_disc_boundary_dist_VDD",
            "macula_to_optic_disc_centre_dist",
            "macula_to_optic_disc_centre_dist_VDD",
            "total_DCA_area_within_ETDRS_DA",
            "total_advanced_atrophy_area_within_ETDRS_DA"
        ]

        existing_first_columns = [
            column
            for column in preferred_first_columns
            if column in df.columns
        ]

        remaining_columns = [
            column
            for column in df.columns
            if column not in existing_first_columns
        ]

        df = df[
            existing_first_columns
            + remaining_columns
        ]

        csv_path = os.path.join(
            cfg.RESULT_ROOT,
            "etdrs_analysis_summary_detailed.csv"
        )

        df.to_csv(
            csv_path,
            index=False,
            encoding="utf-8-sig"
        )

        print(
            "\n--- Processing finished! All results saved to: "
            f"{cfg.RESULT_ROOT} ---"
        )

        print(
            f"    Processed successfully: {processed} images"
        )

        print(
            f"    Skipped: {skipped} images"
        )

        print(
            "Detailed quantitative metrics saved to: "
            f"{csv_path}"
        )

        print(
            "\nNormalized metric conventions:"
        )

        print(
            "    *_VDD = raw distance or length / "
            "vertical optic disc diameter"
        )

        print(
            "    *_DA = raw area / optic disc area"
        )

        print(
            "    If the vertical optic disc diameter or the optic disc area is 0, "
            "the corresponding normalized result is stored as an empty value."
        )

    else:
        print(
            "\n[ERROR] In the configured INPUT_BASE_DIRS "
            "no original image file could be found. Please check the settings."
        )
