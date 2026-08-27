# -*- coding: utf-8 -*-
import os
import shutil
import subprocess
import cv2
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import re

# ====================================================================================
# Global Configurations
# ====================================================================================

INPUT_ROOT_DIR = Path("input_images_path") # Replace with your input images path
FINAL_OUTPUT_DIR = Path("masks_path") # Replace with your preferred path for masks


TEMP_NNUNET_INPUT = Path("temp_pipeline/nnunet_input")
TEMP_NNUNET_OUTPUT = Path("temp_pipeline/nnunet_output")

# --- nnU-Net Model Specific Settings ---
# Please download the model weights from huggging face OR finetune your model using nnUNet.
# Please ensure NNUNET_RESULTS_DIR is the root folder containing the "Dataset00X_..." folder.

NNUNET_RESULTS_DIR = Path("nnUNet_results") # Replace with your nnUNet results path

NNUNET_MODEL_ID = 5                     
NNUNET_CONFIG = "2d"                    
NNUNET_FOLD = "all"                     
CHECKPOINT_NAME = "checkpoint_best.pth" 


ID2COLOR = {
    0: (0, 0, 0),       # Background
    1: (0, 255, 0),     # Optic Disc
    2: (0, 0, 255),     # Peripapillary atrophy
    3: (0, 255, 255),   # Patchy Chorioretinal Atrophy
    4: (0, 165, 255)    # Diffuse Chorioretinal Atrophy
}

WORKERS = 8             
PNG_COMPRESSION = 1     
KEEP_TEMP_FILES = False 
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def save_channel(img, path, compression):
    cv2.imwrite(str(path), img, [cv2.IMWRITE_PNG_COMPRESSION, compression])

def process_one_input(src_path, dest_dir, compression):
    try:
        fname = src_path.name
        stem = src_path.stem
        
        if re.search(r"_\d{4}$", stem):
            shutil.copy2(src_path, dest_dir / fname)
            return f"Copied: {fname}"
        
        img = cv2.imread(str(src_path), cv2.IMREAD_UNCHANGED)
        if img is None: return f"Error: Cannot read {src_path}"

        if img.ndim == 2: img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4: img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        
        b, g, r = cv2.split(img)
        save_channel(r, dest_dir / f"{stem}_0000.png", compression)
        save_channel(g, dest_dir / f"{stem}_0001.png", compression)
        save_channel(b, dest_dir / f"{stem}_0002.png", compression)
        return None
    except Exception as e:
        return f"Error processing {src_path}: {e}"

def stage_1_prepare_data():
    print(f"\n[Stage 1/3] Preparing data...")
    if TEMP_NNUNET_INPUT.exists(): shutil.rmtree(TEMP_NNUNET_INPUT)
    TEMP_NNUNET_INPUT.mkdir(parents=True, exist_ok=True)

    all_files = []
    for root, _, files in os.walk(INPUT_ROOT_DIR):
        for f in files:
            if Path(f).suffix.lower() in IMG_EXTS:
                all_files.append(Path(root) / f)
    
    print(f"  - Found {len(all_files)} files. Starting conversion/copy...")
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        futures = [ex.submit(process_one_input, p, TEMP_NNUNET_INPUT, PNG_COMPRESSION) for p in all_files]
        for fut in tqdm(as_completed(futures), total=len(all_files), desc="Preprocessing", unit="img"):
            res = fut.result()
            if res and res.startswith("Error"): print(res)


def stage_2_run_inference():
    print(f"\n[Stage 2/3] Executing nnU-Net inference...")
    if TEMP_NNUNET_OUTPUT.exists(): shutil.rmtree(TEMP_NNUNET_OUTPUT)
    TEMP_NNUNET_OUTPUT.mkdir(parents=True, exist_ok=True)

    # Restored -d and -c flags as required by nnUNetv2_predict
    cmd = [
        "nnUNetv2_predict",
        "-i", str(TEMP_NNUNET_INPUT),
        "-o", str(TEMP_NNUNET_OUTPUT),
        "-d", str(NNUNET_MODEL_ID),
        "-c", NNUNET_CONFIG,
        "-f", str(NNUNET_FOLD),
        "-chk", CHECKPOINT_NAME,
        "--disable_progress_bar"
    ]

    print(f"  - Executing command: {' '.join(cmd)}")
    
    # Environment copy: Injecting nnUNet_results so the model can be found
    env = os.environ.copy()
    env["nnUNet_results"] = str(NNUNET_RESULTS_DIR)
    
    # Provide dummy paths for raw and preprocessed to avoid validation warnings
    env["nnUNet_raw"] = str(TEMP_NNUNET_INPUT)
    env["nnUNet_preprocessed"] = str(TEMP_NNUNET_INPUT)

    if "LD_LIBRARY_PATH" in env:
        del env["LD_LIBRARY_PATH"]

    try:
        process = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            print(line.strip())
        process.wait()
        
        if process.returncode != 0:
            raise RuntimeError(f"nnU-Net inference failed with return code: {process.returncode}")
            
    except Exception as e:
        print(f"  [ERROR] An error occurred during inference: {e}")
        exit(1)

def colorize_mask(mask_path, output_path, compression):
    try:
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if mask is None: return
        
        max_id = max(ID2COLOR.keys())
        lut = np.zeros((max_id + 1, 3), dtype=np.uint8)
        for k, v in ID2COLOR.items(): lut[k] = v
        
        mask = np.clip(mask, 0, max_id)
        color_img = lut[mask]
        
        cv2.imwrite(str(output_path), color_img, [cv2.IMWRITE_PNG_COMPRESSION, compression])
    except Exception as e:
        print(f"Colorize error {mask_path}: {e}")

def stage_3_postprocess():
    print(f"\n[Stage 3/3] Restoring structure and generating visualizations...")
    stem_to_relpath = {}
    
    print("  - Parsing original directory structure...")
    for root, _, files in os.walk(INPUT_ROOT_DIR):
        for f in files:
            if Path(f).suffix.lower() in IMG_EXTS:
                p = Path(f)
                stem = p.stem
                m = re.search(r"(_\d{4})$", stem)
                if m: stem = stem[: -len(m.group(1))]
                stem_to_relpath[stem] = os.path.relpath(root, INPUT_ROOT_DIR)

    pred_files = list(TEMP_NNUNET_OUTPUT.glob("*.png")) + list(TEMP_NNUNET_OUTPUT.glob("*.tif"))
    print(f"  - Found {len(pred_files)} prediction results. Starting processing...")
    
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        futures = []
        for pred_path in pred_files:
            stem = pred_path.stem
            rel_dir = stem_to_relpath.get(stem)
            
            target_dir = FINAL_OUTPUT_DIR / "_Unmatched" if rel_dir is None else FINAL_OUTPUT_DIR / rel_dir
            target_dir.mkdir(parents=True, exist_ok=True)
            output_path = target_dir / f"{stem}_mask.png"
            
            futures.append(ex.submit(colorize_mask, pred_path, output_path, PNG_COMPRESSION))
        
        for _ in tqdm(as_completed(futures), total=len(futures), desc="Colorizing", unit="img"): pass


if __name__ == "__main__":
    if shutil.which("nnUNetv2_predict") is None:
        print("[Error] 'nnUNetv2_predict' command not found. Please ensure the conda environment is activated.")
        exit(1)

    stage_1_prepare_data()
    stage_2_run_inference()
    stage_3_postprocess()
    
    if not KEEP_TEMP_FILES:
        print("\nCleaning up temporary files...")
        shutil.rmtree(TEMP_NNUNET_INPUT, ignore_errors=True)
        shutil.rmtree(TEMP_NNUNET_OUTPUT, ignore_errors=True)
    
    print(f"\nAll operations completed! Results are saved at: {FINAL_OUTPUT_DIR.resolve()}")