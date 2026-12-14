# -*- coding: utf-8 -*-
"""
nnU-Net v2 inference pipeline for RGB color fundus photographs.

"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


# ============================================================
# 1. Global configurations
# ============================================================

INPUT_ROOT_DIR = Path(
    r"/data1/homes/proxen/non-HM-PM"
)

FINAL_OUTPUT_DIR = Path(
    r"/data1/homes/proxen/HM_SegLocation_EDTRS_analysis/non-HM-PM_output"
)

TEMP_ROOT_DIR = Path(
    r"/data1/homes/proxen/HM_SegLocation_EDTRS_analysis/temp_pipeline_tripledecoder"
)
TEMP_NNUNET_INPUT = TEMP_ROOT_DIR / "nnunet_input"
TEMP_NNUNET_OUTPUT = TEMP_ROOT_DIR / "nnunet_output"
MANIFEST_PATH = TEMP_ROOT_DIR / "inference_manifest.json"


# ============================================================
# 2. nnU-Net model settings
# ============================================================

NNUNET_RESULTS_DIR = Path(
    r"/data1/homes/proxen/nnUNet_data/nnUNet_results"
)
NNUNET_SOURCE_DIR = Path(r"/data1/homes/proxen/nnUNet")
NNUNET_MODEL_ID = 20261109
NNUNET_CONFIG = "2d"
NNUNET_TRAINER = "nnUNetTrainer_TripleDecoder_v3"
NNUNET_FOLDS = ["all"]
CHECKPOINT_NAME = "checkpoint_best.safetensors"

# ------------------------------------------------------------
# Inference speed settings
# ------------------------------------------------------------

# Number of worker processes used by nnU-Net for preprocessing and for
# segmentation export. These are CPU-side stages that often become the
# bottleneck for small 2D models (GPU utilisation stays low). Raising them
# keeps the GPU fed. Defaults in nnU-Net are os.cpu_count() // 2.
NNUNET_NUM_PROCESSES = 8

# Test-time augmentation. It is enabled by default in nnU-Net and multiplies
# the amount of GPU work. Set to True only if you accept a (small) accuracy
# change in exchange for a large speedup.
NNUNET_DISABLE_TTA = False


# ============================================================
# 3. Output and multiprocessing settings
# ============================================================

ID2COLOR = {
    0: (0, 0, 0),
    1: (0, 255, 0),
    2: (0, 0, 255),
    3: (0, 255, 255),
    4: (0, 165, 255),
}

WORKERS = 8
PNG_COMPRESSION = 1
KEEP_TEMP_FILES = True
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


# ============================================================
# 4. Basic helper functions
# ============================================================

def ensure_empty_directory(directory):
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)


def normalize_case_stem(stem):
    return re.sub(r"_\d{4}$", "", stem)


def sanitize_case_id(text):
    text = re.sub(r"[^A-Za-z0-9_-]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "case"


def create_unique_case_id(image_path, input_root, used_case_ids):
    clean_stem = normalize_case_stem(image_path.stem)
    base_case_id = sanitize_case_id(clean_stem)
    case_id = base_case_id

    if case_id not in used_case_ids:
        used_case_ids.add(case_id)
        return case_id

    relative_path = image_path.relative_to(input_root).as_posix()
    short_hash = hashlib.sha1(relative_path.encode("utf-8")).hexdigest()[:10]
    case_id = f"{base_case_id}_{short_hash}"
    counter = 1
    while case_id in used_case_ids:
        case_id = f"{base_case_id}_{short_hash}_{counter}"
        counter += 1

    used_case_ids.add(case_id)
    return case_id


def read_image_as_bgr(image_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise RuntimeError(f"Cannot read image: {image_path}")

    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    elif image.ndim != 3 or image.shape[2] != 3:
        raise RuntimeError(
            f"Unsupported input image shape: {image.shape}. File: {image_path}"
        )
    return image


# ============================================================
# 5. Stage 1 worker
# ============================================================

def process_one_input(
    source_path,
    case_id,
    destination_directory,
    compression,
):
    try:
        image_bgr = read_image_as_bgr(source_path)
        original_height, original_width = image_bgr.shape[:2]

        nnunet_input_path = destination_directory / f"{case_id}_0000.png"
        success = cv2.imwrite(
            str(nnunet_input_path),
            image_bgr,
            [cv2.IMWRITE_PNG_COMPRESSION, compression],
        )
        if not success:
            raise RuntimeError(f"Failed to save nnU-Net input: {nnunet_input_path}")

        return {
            "success": True,
            "case_id": case_id,
            "source_path": str(source_path),
            "width": original_width,
            "height": original_height,
            "nnunet_input": str(nnunet_input_path),
            "error": None,
        }
    except Exception as error:
        return {
            "success": False,
            "case_id": case_id,
            "source_path": str(source_path),
            "width": None,
            "height": None,
            "nnunet_input": None,
            "error": f"{type(error).__name__}: {error}",
        }


# ============================================================
# 6. Stage 1: Prepare RGB files
# ============================================================

def stage_1_prepare_data():
    print("\n[Stage 1/3] Preparing RGB images...")

    ensure_empty_directory(TEMP_NNUNET_INPUT)
    TEMP_ROOT_DIR.mkdir(parents=True, exist_ok=True)

    all_files = []
    for root, _, files in os.walk(INPUT_ROOT_DIR):
        for filename in files:
            path = Path(root) / filename
            if path.suffix.lower() in IMG_EXTS:
                all_files.append(path)
    all_files = sorted(all_files)

    if not all_files:
        raise RuntimeError(f"No input images were found in: {INPUT_ROOT_DIR}")
    print(f"  - Found {len(all_files)} images.")

    used_case_ids = set()
    preparation_jobs = []
    for source_path in all_files:
        case_id = create_unique_case_id(
            source_path, INPUT_ROOT_DIR, used_case_ids
        )
        relative_directory = source_path.parent.relative_to(INPUT_ROOT_DIR)
        preparation_jobs.append(
            {
                "source_path": source_path,
                "case_id": case_id,
                "relative_directory": relative_directory,
            }
        )

    manifest_records = []
    errors = []
    with ProcessPoolExecutor(max_workers=WORKERS) as executor:
        future_to_job = {
            executor.submit(
                process_one_input,
                job["source_path"],
                job["case_id"],
                TEMP_NNUNET_INPUT,
                PNG_COMPRESSION,
            ): job
            for job in preparation_jobs
        }

        for future in tqdm(
            as_completed(future_to_job),
            total=len(future_to_job),
            desc="Preparing RGB inputs",
            unit="img",
        ):
            job = future_to_job[future]
            try:
                result = future.result()
            except Exception as error:
                result = {
                    "success": False,
                    "case_id": job["case_id"],
                    "source_path": str(job["source_path"]),
                    "width": None,
                    "height": None,
                    "nnunet_input": None,
                    "error": f"{type(error).__name__}: {error}",
                }

            result["relative_directory"] = str(job["relative_directory"])
            result["original_filename"] = job["source_path"].name
            manifest_records.append(result)
            if not result["success"]:
                errors.append(result)
                print(f"\n[Error] {result['source_path']}: {result['error']}")

    manifest_records = sorted(manifest_records, key=lambda item: item["case_id"])
    manifest = {
        "input_root": str(INPUT_ROOT_DIR.resolve()),
        "number_of_images": len(all_files),
        "records": manifest_records,
    }
    with MANIFEST_PATH.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4, ensure_ascii=False)

    if errors:
        raise RuntimeError(
            f"{len(errors)} of {len(all_files)} images failed during input "
            f"preparation. See {MANIFEST_PATH}."
        )

    generated_inputs = list(TEMP_NNUNET_INPUT.glob("*_0000.png"))
    print(f"  - Generated RGB nnU-Net inputs: {len(generated_inputs)}")

    if len(generated_inputs) != len(all_files):
        raise RuntimeError("Generated input count does not match source count.")


# ============================================================
# 7. Stage 2: Run nnU-Net inference
# ============================================================

def stage_2_run_inference():
    print("\n[Stage 2/3] Executing nnU-Net inference...")
    ensure_empty_directory(TEMP_NNUNET_OUTPUT)

    total_cases = len(list(TEMP_NNUNET_INPUT.glob("*_0000.png")))
    if total_cases == 0:
        raise RuntimeError("No nnU-Net input files were found for inference.")

    inference_log_path = TEMP_ROOT_DIR / "nnunet_inference.log"

    command = [
        "nnUNetv2_predict",
        "-i", str(TEMP_NNUNET_INPUT),
        "-o", str(TEMP_NNUNET_OUTPUT),
        "-d", str(NNUNET_MODEL_ID),
        "-c", NNUNET_CONFIG,
        "-tr", NNUNET_TRAINER,
        "-f", *NNUNET_FOLDS,
        "-chk", CHECKPOINT_NAME,
        "-npp", str(NNUNET_NUM_PROCESSES),
        "-nps", str(NNUNET_NUM_PROCESSES),
        "--disable_progress_bar",
    ]
    if NNUNET_DISABLE_TTA:
        command.append("--disable_tta")

    print("  - Executing command:")
    print("    " + " ".join(command))

    environment = os.environ.copy()
    environment["nnUNet_results"] = str(NNUNET_RESULTS_DIR.resolve())
    environment["nnUNet_raw"] = str(TEMP_NNUNET_INPUT.resolve())
    environment["nnUNet_preprocessed"] = str(TEMP_NNUNET_INPUT.resolve())

    existing_pythonpath = environment.get("PYTHONPATH", "")
    source_root = str(NNUNET_SOURCE_DIR.resolve())
    environment["PYTHONPATH"] = (
        source_root + os.pathsep + existing_pythonpath
        if existing_pythonpath
        else source_root
    )
    environment.pop("LD_LIBRARY_PATH", None)

    process = subprocess.Popen(
        command,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    # ------------------------------------------------------------------
    # Progress: poll the output directory instead of printing per-case logs
    # ------------------------------------------------------------------
    stop_event = threading.Event()
    progress_bar = tqdm(
        total=total_cases,
        desc="nnU-Net inference",
        unit="img",
        dynamic_ncols=True,
    )
    last_count = 0

    def monitor_predictions():
        nonlocal last_count
        while not stop_event.is_set():
            try:
                current = sum(
                    1 for _ in TEMP_NNUNET_OUTPUT.glob("*.png")
                )
            except Exception:
                current = last_count
            if current > last_count:
                progress_bar.update(current - last_count)
                last_count = current
            stop_event.wait(0.5)

    monitor_thread = threading.Thread(
        target=monitor_predictions, daemon=True
    )
    monitor_thread.start()

    # Drain nnU-Net output into a log file (do not print per-case details)
    with inference_log_path.open("w", encoding="utf-8") as log_file:
        if process.stdout is not None:
            for line in process.stdout:
                log_file.write(line)
        process.wait()

    stop_event.set()
    monitor_thread.join(timeout=2)

    # Final progress update
    try:
        final_count = sum(1 for _ in TEMP_NNUNET_OUTPUT.glob("*.png"))
    except Exception:
        final_count = last_count
    if final_count > last_count:
        progress_bar.update(final_count - last_count)
        last_count = final_count
    progress_bar.close()

    if process.returncode != 0:
        raise RuntimeError(
            f"nnU-Net inference failed with return code {process.returncode}. "
            f"See log: {inference_log_path}"
        )

    prediction_files = []
    for extension in ("*.png", "*.tif", "*.tiff"):
        prediction_files.extend(TEMP_NNUNET_OUTPUT.glob(extension))
    print(f"  - Prediction files generated: {len(prediction_files)}")


# ============================================================
# 8. Postprocessing helper
# ============================================================

def postprocess_one_prediction(
    prediction_path,
    label_output_path,
    color_output_path,
    compression,
):
    try:
        prediction = cv2.imread(str(prediction_path), cv2.IMREAD_UNCHANGED)
        if prediction is None:
            raise RuntimeError(f"Cannot read prediction: {prediction_path}")
        if prediction.ndim == 3:
            prediction = prediction[:, :, 0]
        prediction = prediction.astype(np.uint8)

        max_label_id = max(ID2COLOR.keys())
        prediction = np.clip(prediction, 0, max_label_id).astype(np.uint8)

        label_output_path.parent.mkdir(parents=True, exist_ok=True)
        success = cv2.imwrite(
            str(label_output_path),
            prediction,
            [cv2.IMWRITE_PNG_COMPRESSION, compression],
        )
        if not success:
            raise RuntimeError(f"Failed to save label map: {label_output_path}")

        lookup_table = np.zeros((max_label_id + 1, 3), dtype=np.uint8)
        for label_id, color in ID2COLOR.items():
            lookup_table[label_id] = color
        color_image = lookup_table[prediction]

        success = cv2.imwrite(
            str(color_output_path),
            color_image,
            [cv2.IMWRITE_PNG_COMPRESSION, compression],
        )
        if not success:
            raise RuntimeError(f"Failed to save color mask: {color_output_path}")
        return None
    except Exception as error:
        return (
            f"Postprocessing error for {prediction_path}: "
            f"{type(error).__name__}: {error}"
        )


# ============================================================
# 9. Stage 3: Result restoration
# ============================================================

def stage_3_postprocess():
    print("\n[Stage 3/3] Restoring paths and saving results...")
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Inference manifest not found: {MANIFEST_PATH}")

    with MANIFEST_PATH.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    record_by_case_id = {
        record["case_id"]: record
        for record in manifest["records"]
        if record["success"]
    }

    prediction_files = []
    for extension in ("*.png", "*.tif", "*.tiff"):
        prediction_files.extend(TEMP_NNUNET_OUTPUT.glob(extension))
    prediction_files = sorted(prediction_files)
    print(f"  - Found {len(prediction_files)} prediction files.")

    errors = []
    futures = []
    with ProcessPoolExecutor(max_workers=WORKERS) as executor:
        for prediction_path in prediction_files:
            case_id = prediction_path.stem
            record = record_by_case_id.get(case_id)
            if record is None:
                errors.append(f"No manifest record for prediction: {prediction_path}")
                continue

            target_directory = FINAL_OUTPUT_DIR / Path(record["relative_directory"])
            target_directory.mkdir(parents=True, exist_ok=True)

            original_stem = Path(record["original_filename"]).stem
            label_output_path = target_directory / f"{original_stem}_label.png"
            color_output_path = target_directory / f"{original_stem}_mask.png"

            futures.append(
                executor.submit(
                    postprocess_one_prediction,
                    prediction_path,
                    label_output_path,
                    color_output_path,
                    PNG_COMPRESSION,
                )
            )

        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="Postprocessing",
            unit="img",
        ):
            result = future.result()
            if result:
                errors.append(result)
                print(result)

    if errors:
        raise RuntimeError(f"{len(errors)} postprocessing operations failed.")
    print(f"  - Final results saved to: {FINAL_OUTPUT_DIR.resolve()}")


# ============================================================
# 10. Environment and format checks
# ============================================================

def validate_configuration():
    if not INPUT_ROOT_DIR.is_dir():
        raise FileNotFoundError(f"Input directory not found: {INPUT_ROOT_DIR}")
    if not NNUNET_RESULTS_DIR.is_dir():
        raise FileNotFoundError(
            f"nnU-Net results directory not found: {NNUNET_RESULTS_DIR}"
        )
    if not NNUNET_SOURCE_DIR.is_dir():
        raise FileNotFoundError(
            f"nnU-Net source directory not found: {NNUNET_SOURCE_DIR}"
        )
    if shutil.which("nnUNetv2_predict") is None:
        raise RuntimeError(
            "'nnUNetv2_predict' was not found. Activate the correct Conda environment."
        )
    if not NNUNET_FOLDS:
        raise ValueError("NNUNET_FOLDS cannot be empty.")
    
    if NNUNET_NUM_PROCESSES < 1:
        raise ValueError(
            f"NNUNET_NUM_PROCESSES must be >= 1, got {NNUNET_NUM_PROCESSES}."
        )

    print("Configuration validation passed.")
    print("RGB input mode: one three-channel case_id_0000.png per case")

    print(f"Preprocessing / export processes: {NNUNET_NUM_PROCESSES}")
    print(f"Test-time augmentation disabled: {NNUNET_DISABLE_TTA}")


# ============================================================
# 11. Main
# ============================================================

def main():
    validate_configuration()
    FINAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stage_1_prepare_data()
    stage_2_run_inference()
    stage_3_postprocess()

    if not KEEP_TEMP_FILES:
        print("\nCleaning temporary files...")
        shutil.rmtree(TEMP_NNUNET_INPUT, ignore_errors=True)
        shutil.rmtree(TEMP_NNUNET_OUTPUT, ignore_errors=True)

    print("\nAll operations completed.")
    print("Results are saved at:")
    print(FINAL_OUTPUT_DIR.resolve())
    if KEEP_TEMP_FILES:
        print("\nTemporary quality-control files were retained at:")
        print(TEMP_ROOT_DIR.resolve())


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nPipeline interrupted by user.")
        sys.exit(130)
    except Exception as error:
        print(f"\n[Pipeline error] {type(error).__name__}: {error}")
        sys.exit(1)
