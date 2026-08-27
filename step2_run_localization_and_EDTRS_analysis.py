# -*- coding: utf-8 -*-
import os
import glob
import torch
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import albumentations as A
from albumentations.pytorch import ToTensorV2
import timm
import torch.nn as nn
from tqdm import tqdm
from datetime import datetime
import math
import cv2
import shutil

# --- 1. Analysis Configuration ---
class AnalysisConfig:
    def __init__(self):
        self.NNUNET_PREDICTION_DIR = 'masks_path' # Replace with the masks path you set in step 1
        self.NNUNET_CLASS_MAP = {
            1: "optic disc",
            2: "Peripapillary atrophy",         
            3: "Patchy Chorioretinal Atrophy", 
            4: "Diffuse Chorioretinal Atrophy" 
        }

        self.LOCALIZATION_MODEL_PATH = "localization_model_weight/best_model.pth" # Replace with the path to your localization model weights
        self.INPUT_BASE_DIRS = "input_images_path" # Replace with your input images path
        
        date_time_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.RESULT_ROOT = os.path.join("output_path", f"{date_time_str}_ETDRS_Results") # Replace with your preferred output path
        self.DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.BATCH_SIZE = 8 
        self.LOC_IMG_SIZE = (224, 224)
        self.IMG_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        
        self.LOC_MODEL_NAME = 'vit_large_patch16_224'
        self.NUM_COORDINATES = 4

        
        self.SEG_COLORS_RGB = {
            "optic disc": (0, 255, 0), # Green
            "Peripapillary atrophy": (255, 0, 0), # Red
            "Patchy Chorioretinal Atrophy": (255, 255, 0), # Yellow
            "Diffuse Chorioretinal Atrophy": (255, 165, 0) # Orange
        }
        self.VIZ_COLORS = {
            "optic_disc": "rgba(0, 255, 0, 180)",
            "PPA": "rgba(255, 0, 0, 100)",
            "PCA": "rgba(255, 255, 0, 120)",
            "DCA": "rgba(255, 165, 0, 110)",
            "etdrs_ring": "blue", "etdrs_line": "blue",
            "macula": "magenta", "optic_disc_centre": "cyan"
        }
        self.TEXT_COLOR = (255, 255, 255)
        self.FONT_SIZE = 24


# --- 2. Model Definitions ---
class ViTLocalizer(nn.Module):
    def __init__(self, num_coordinates=4, model_name='vit_large_patch16_224'):
        super().__init__()
        self.vit = timm.create_model(model_name, pretrained=False)
        self.vit.head = nn.Linear(self.vit.head.in_features, num_coordinates)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        return self.sigmoid(self.vit(x))


# --- 3. Helper and Calculation Functions ---
def load_localization_model(cfg):
    print("Loading localization model...")
    models = {}
    models['localization'] = ViTLocalizer(num_coordinates=cfg.NUM_COORDINATES, model_name=cfg.LOC_MODEL_NAME).to(cfg.DEVICE)
    models['localization'].load_state_dict(torch.load(cfg.LOCALIZATION_MODEL_PATH, map_location=cfg.DEVICE))
    models['localization'].eval()
    print("Localization model loaded successfully.")
    return models

def get_severity_level(seg_mask, etdrs_masks_rings):
    if not np.any(seg_mask): return "Null"
    if np.any(np.logical_and(seg_mask, etdrs_masks_rings['center'])): return 3
    if np.any(np.logical_and(seg_mask, etdrs_masks_rings['inner_ring'])): return 2
    if np.any(np.logical_and(seg_mask, etdrs_masks_rings['outer_ring'])): return 1
    return 0

def calculate_detailed_etdrs_metrics(final_masks, loc_points, h, w):
    macula_centre, disc_centre = loc_points
    results = {}
    results['image_width'] = w
    results['image_height'] = h
    
    optic_disc_mask = final_masks.get("optic disc", np.zeros((h,w), dtype=bool))
    optic_disc_points_y, optic_disc_points_x = np.where(optic_disc_mask)
    
    fovea_to_disc_distance = 0
    if macula_centre and optic_disc_points_x.size > 0:
        optic_disc_points = np.vstack((optic_disc_points_x, optic_disc_points_y)).T
        macula_point = np.array(macula_centre)
        distances = np.linalg.norm(optic_disc_points - macula_point, axis=1)
        fovea_to_disc_distance = np.min(distances)

    etdrs_radii = [fovea_to_disc_distance, fovea_to_disc_distance / 2, fovea_to_disc_distance / 6]
    
    y_grid, x_grid = np.ogrid[:h, :w]
    dist_from_macula = np.sqrt((x_grid - macula_centre[0])**2 + (y_grid - macula_centre[1])**2)
    
    etdrs_rings = {
        'center': dist_from_macula < etdrs_radii[2],
        'inner_ring': (dist_from_macula >= etdrs_radii[2]) & (dist_from_macula < etdrs_radii[1]),
        'outer_ring': (dist_from_macula >= etdrs_radii[1]) & (dist_from_macula < etdrs_radii[0])
    }

    angles = np.arctan2(y_grid - macula_centre[1], x_grid - macula_centre[0])
    q_top = (angles > np.pi/4) & (angles <= 3*np.pi/4)
    q_left = (angles > 3*np.pi/4) | (angles <= -3*np.pi/4)
    q_bottom = (angles > -3*np.pi/4) & (angles <= -np.pi/4)
    q_right = (angles > -np.pi/4) & (angles <= np.pi/4)
    
    etdrs_9_zones = {
        'center': etdrs_rings['center'],
        'inner_top': etdrs_rings['inner_ring'] & q_top, 'inner_left': etdrs_rings['inner_ring'] & q_left,
        'inner_bottom': etdrs_rings['inner_ring'] & q_bottom, 'inner_right': etdrs_rings['inner_ring'] & q_right,
        'outer_top': etdrs_rings['outer_ring'] & q_top, 'outer_left': etdrs_rings['outer_ring'] & q_left,
        'outer_bottom': etdrs_rings['outer_ring'] & q_bottom, 'outer_right': etdrs_rings['outer_ring'] & q_right,
    }

    atrophy_masks = {
        'PPA': final_masks.get("Peripapillary atrophy", np.zeros((h,w), dtype=bool)),
        'DCA': final_masks.get("Diffuse Chorioretinal Atrophy", np.zeros((h,w), dtype=bool)),
        'PCA': final_masks.get("Patchy Chorioretinal Atrophy", np.zeros((h,w), dtype=bool))
    }

    for name, mask in atrophy_masks.items():
        results[f'{name}_area'] = np.sum(mask)
        results[f'{name}_severity'] = get_severity_level(mask, etdrs_rings)
        
        lesion_points_y, lesion_points_x = np.where(mask)
        if lesion_points_x.size > 0:
            lesion_points = np.vstack((lesion_points_x, lesion_points_y)).T
            results[f'{name}_to_macula_dist'] = np.min(np.linalg.norm(lesion_points - np.array(macula_centre), axis=1))
            results[f'{name}_to_disc_centre_dist'] = np.min(np.linalg.norm(lesion_points - np.array(disc_centre), axis=1))
        else:
            results[f'{name}_to_macula_dist'] = None
            results[f'{name}_to_disc_centre_dist'] = None
            
        for zone_name, zone_mask in etdrs_9_zones.items():
            results[f'{name}_in_{zone_name}_area'] = np.sum(np.logical_and(mask, zone_mask))
            
    results['optic_disc_area'] = np.sum(optic_disc_mask)
    if optic_disc_points_x.size > 0:
        results['optic_disc_h_diameter'] = optic_disc_points_x.max() - optic_disc_points_x.min()
        results['optic_disc_v_diameter'] = optic_disc_points_y.max() - optic_disc_points_y.min()
    else:
        results['optic_disc_h_diameter'], results['optic_disc_v_diameter'] = 0, 0
        
    results['macula_to_optic_disc_centre_dist'] = math.sqrt((macula_centre[0] - disc_centre[0])**2 + (macula_centre[1] - disc_centre[1])**2)
    results['etdrs_radii_for_viz'] = etdrs_radii
    return results

def process_and_save_results(models, image_paths, mask_lookup, cfg):
    imagenet_mean, imagenet_std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    transform_loc = A.Compose([A.Resize(*cfg.LOC_IMG_SIZE), A.Normalize(mean=imagenet_mean, std=imagenet_std), ToTensorV2()])
    all_results_data = []
    
    processed_count = 0
    skipped_count = 0

    for i in tqdm(range(0, len(image_paths), cfg.BATCH_SIZE), desc="Processing image batches"):
        batch_paths = image_paths[i:i + cfg.BATCH_SIZE]
        batch_tensors_loc, original_images, original_sizes = [], [], []
        batch_basenames = []
        
        for img_path in batch_paths:
            image = Image.open(img_path).convert('RGB')
            original_images.append(image)
            original_sizes.append(image.size)
            batch_basenames.append(os.path.splitext(os.path.basename(img_path))[0])
            
            image_np = np.array(image)
            batch_tensors_loc.append(transform_loc(image=image_np)['image'])

        if not batch_tensors_loc:
            continue
            
        batch_loc = torch.stack(batch_tensors_loc).to(cfg.DEVICE)

        with torch.no_grad():
            loc_preds_raw = models['localization'](batch_loc)
        loc_preds = loc_preds_raw.cpu().numpy()

        for j, current_path in enumerate(batch_paths):
            orig_w, orig_h = original_sizes[j]
            basename = batch_basenames[j]
            
            expected_normalized_key = f"{basename.lower()}_mask"
            mask_path = mask_lookup.get(expected_normalized_key)

            if not mask_path:
                fallback_key = basename.lower()
                if mask_lookup.get(fallback_key):
                    print(f"WARNING：CAN'T FIND {expected_normalized_key}，BUT FIND {fallback_key}。")
                    print(f"PLEASE CHECK IF YOUR nnU-Net OUTPUTS HAVE THE '_mask' SUFFIX. SKIPPING FILE: {basename}")
                else:
                    print(f"WARNING：IN THE MASK LOOKUP TABLE (TOTAL {len(mask_lookup)} ITEMS) COULD NOT FIND KEY '{expected_normalized_key}'. SKIPPING FILE: {basename}")
                skipped_count += 1
                continue
            
            if not os.path.exists(mask_path):
                print(f"WARNING：THE PATH {mask_path} IN THE LOOKUP TABLE IS INVALID. SKIPPING FILE: {basename}")
                skipped_count += 1
                continue

            color_mask_bgr = cv2.imread(mask_path, cv2.IMREAD_COLOR)
            
            if color_mask_bgr is None:
                print(f"WARNING：FAILED TO READ MASK FILE {mask_path}. SKIPPING FILE: {basename}")
                skipped_count += 1
                continue
                
            color_mask_rgb = cv2.cvtColor(color_mask_bgr, cv2.COLOR_BGR2RGB)

            if color_mask_rgb.shape[:2] != (orig_h, orig_w):
                multiclass_mask = cv2.resize(color_mask_rgb, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
            else:
                multiclass_mask = color_mask_rgb
            
            final_masks = {}
            for class_name, rgb_tuple in cfg.SEG_COLORS_RGB.items():
                color_to_find = np.array(rgb_tuple, dtype=np.uint8)
                final_masks[class_name] = (multiclass_mask == color_to_find).all(axis=2)

            if "optic disc" in final_masks:
                authoritative_disc_mask = final_masks["optic disc"]
                for class_name in final_masks.keys():
                    if class_name != "optic disc":
                        final_masks[class_name][authoritative_disc_mask] = False
            
            loc_pred = loc_preds[j]
            macula_pt = (loc_pred[0] * orig_w, loc_pred[1] * orig_h)
            disc_pt_predicted = (loc_pred[2] * orig_w, loc_pred[3] * orig_h)
            
            disc_pt = disc_pt_predicted 
            optic_disc_mask = final_masks.get("optic disc") 
            
            if optic_disc_mask is not None and np.any(optic_disc_mask):
                mask_uint8 = optic_disc_mask.astype(np.uint8)
                moments = cv2.moments(mask_uint8)
                if moments['m00'] > 0:
                    cx = int(moments['m10'] / moments['m00'])
                    cy = int(moments['m01'] / moments['m00'])
                    disc_pt = (cx, cy)

            
            etdrs_results = calculate_detailed_etdrs_metrics(final_masks, (macula_pt, disc_pt), orig_h, orig_w)
            etdrs_results = {
                'filename': os.path.basename(current_path),
                 **etdrs_results
                 }
            all_results_data.append(etdrs_results)

            relative_path = os.path.relpath(current_path, start=os.path.dirname(os.path.commonprefix(cfg.INPUT_BASE_DIRS)))
            color_mask_img = np.zeros((orig_h, orig_w, 3), dtype=np.uint8)
            for name, mask in final_masks.items():
                if name in cfg.SEG_COLORS_RGB: 
                    color_mask_img[mask] = cfg.SEG_COLORS_RGB[name]
            
            mask_save_path = os.path.join(cfg.RESULT_ROOT, "color_masks", os.path.splitext(relative_path)[0] + "_mask.png")
            os.makedirs(os.path.dirname(mask_save_path), exist_ok=True)
            Image.fromarray(color_mask_img).save(mask_save_path)

            try: font = ImageFont.truetype("arial.ttf", cfg.FONT_SIZE)
            except IOError: font = ImageFont.load_default()
            
            viz_img = original_images[j].copy()
            overlay_pil = Image.new('RGBA', viz_img.size)
            draw = ImageDraw.Draw(overlay_pil)
            
            draw_order = ["atrophy area", "atrophy area (diffuse)", "atrophy area (patchy)", "optic disc"]
            for name in draw_order:
                mask = final_masks.get(name)
                if mask is not None and np.any(mask):
                    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
                    viz_key = name.replace(" (", "_").replace(")", "").replace(" ", "_")
                    for contour in contours:
                        squeezed_contour = contour.squeeze()
                        if squeezed_contour.ndim == 1:
                            draw.point(tuple(squeezed_contour), fill=cfg.VIZ_COLORS[viz_key])
                        elif squeezed_contour.shape[0] >= 2:
                            polygon_points = [tuple(p) for p in squeezed_contour]
                            draw.polygon(polygon_points, fill=cfg.VIZ_COLORS[viz_key])

            viz_img.paste(overlay_pil, (0,0), overlay_pil)
            draw_final = ImageDraw.Draw(viz_img, 'RGBA')

            etdrs_radii = etdrs_results['etdrs_radii_for_viz']
            if etdrs_radii[0] > 0:
                for radius in etdrs_radii:
                    draw_final.ellipse([(macula_pt[0]-radius, macula_pt[1]-radius), (macula_pt[0]+radius, macula_pt[1]+radius)], outline=cfg.VIZ_COLORS["etdrs_ring"], width=2)
                r_outer, _, r_center = etdrs_radii
                cx, cy = macula_pt
                offset = 1 / math.sqrt(2)
                draw_final.line([(cx-r_outer*offset, cy-r_outer*offset), (cx-r_center*offset, cy-r_center*offset)], fill=cfg.VIZ_COLORS["etdrs_line"], width=2)
                draw_final.line([(cx+r_center*offset, cy+r_center*offset), (cx+r_outer*offset, cy+r_outer*offset)], fill=cfg.VIZ_COLORS["etdrs_line"], width=2)
                draw_final.line([(cx-r_outer*offset, cy+r_outer*offset), (cx-r_center*offset, cy+r_center*offset)], fill=cfg.VIZ_COLORS["etdrs_line"], width=2)
                draw_final.line([(cx+r_center*offset, cy-r_center*offset), (cx+r_outer*offset, cy-r_outer*offset)], fill=cfg.VIZ_COLORS["etdrs_line"], width=2)
            
            draw_final.ellipse((macula_pt[0]-5, macula_pt[1]-5, macula_pt[0]+5, macula_pt[1]+5), fill=cfg.VIZ_COLORS["macula"])
            draw_final.ellipse((disc_pt[0]-5, disc_pt[1]-5, disc_pt[0]+5, disc_pt[1]+5), fill=cfg.VIZ_COLORS["optic_disc_centre"])
            
            text_lines = [
                f"File: {etdrs_results['filename']}",
                f"Image Size: {orig_w} x {orig_h} px",
                f"Optic Disc Area: {etdrs_results['optic_disc_area']:.2f} px²",
                f"Macula-Disc Centre Distance: {etdrs_results.get('macula_to_optic_disc_centre_dist', 0):.2f} px",
                "-" * 30
            ]
            for name in ['PPA', 'DCA', 'PCA']:
                text_lines.extend([
                    f"--- Quantification Analysis ({name.upper()}) ---",
                    f"Total Area: {etdrs_results[f'{name}_area']:.2f} px² | Severity Level: {etdrs_results[f'{name}_severity']}",
                    "Area Distribution in ETDRS Zones (px²):",
                    f"   Center: {etdrs_results.get(f'{name}_in_center_area', 0):.2f}",
                    f"  Inner Ring: Top={etdrs_results.get(f'{name}_in_inner_top_area', 0):.2f}, Bottom={etdrs_results.get(f'{name}_in_inner_bottom_area', 0):.2f}, Left={etdrs_results.get(f'{name}_in_inner_left_area', 0):.2f}, Right={etdrs_results.get(f'{name}_in_inner_right_area', 0):.2f}",
                    f"  Outer Ring: Top={etdrs_results.get(f'{name}_in_outer_top_area', 0):.2f}, Bottom={etdrs_results.get(f'{name}_in_outer_bottom_area', 0):.2f}, Left={etdrs_results.get(f'{name}_in_outer_left_area', 0):.2f}, Right={etdrs_results.get(f'{name}_in_outer_right_area', 0):.2f}",
                    "-" * 20
                ])
            
            text_height = (cfg.FONT_SIZE + 5) * len(text_lines) + 20
            combined_img = Image.new('RGB', (orig_w, orig_h + text_height), color='black')
            combined_img.paste(viz_img, (0, 0))
            draw_combined = ImageDraw.Draw(combined_img)
            y_offset = orig_h + 10
            for line in text_lines:
                draw_combined.text((10, y_offset), line, fill=cfg.TEXT_COLOR, font=font)
                y_offset += cfg.FONT_SIZE + 5

            viz_save_path = os.path.join(cfg.RESULT_ROOT, "visualizations", os.path.splitext(relative_path)[0] + "_report.png")
            os.makedirs(os.path.dirname(viz_save_path), exist_ok=True)
            combined_img.save(viz_save_path)
            
            processed_count += 1 

    return all_results_data, processed_count, skipped_count

if __name__ == "__main__":
    cfg = AnalysisConfig()
    os.makedirs(cfg.RESULT_ROOT, exist_ok=True)

    print("--- Step 1: Loading Localization Model ---")
    models = load_localization_model(cfg)
    
    print("\n--- Step 2: Collecting Original Image Files (for localization and visualization) ---")
    all_image_files = []
    for base_dir in cfg.INPUT_BASE_DIRS:
        for ext in cfg.IMG_EXTENSIONS:
            all_image_files.extend(glob.glob(os.path.join(base_dir, '**', f'*{ext}'), recursive=True))
    
    all_image_files = sorted(list(set(all_image_files))) 
            
    if all_image_files:
        print(f"\n  {len(all_image_files)} original images found.")
        
        print("\n--- Step 3: Pre-scanning and Building Mask Lookup Table (Case-Insensitive) ---")
        mask_lookup = {}
        all_mask_files = glob.glob(os.path.join(cfg.NNUNET_PREDICTION_DIR, '**', f'*.png'), recursive=True)
        print(f"We found {len(all_mask_files)} .png files in {cfg.NNUNET_PREDICTION_DIR} (and subdirectories).")
        
        for mask_path in all_mask_files:
            mask_basename = os.path.splitext(os.path.basename(mask_path))[0]
            normalized_key = mask_basename.lower()
            
            if normalized_key in mask_lookup:
                print(f"  Warning: Found duplicate normalized Mask key '{normalized_key}'.")
                print(f"   - Old path: {mask_lookup[normalized_key]}")
                print(f"   - New path: {mask_path}")
                print(f"   - Using the first found path.")
            else:
                mask_lookup[normalized_key] = mask_path
        print(f"Mask lookup table built successfully (total {len(mask_lookup)} unique keys).")
        
        print("\n--- Step 4: Starting Integration Analysis and Quantification (Using Mask Lookup Table) ---")
        results, processed, skipped = process_and_save_results(models, all_image_files, mask_lookup, cfg)
        
        if not results:
             print(f"\n[ERROR] Successfully processed 0 files (skipped {skipped} files).")
             print("Please check if your nnU-Net prediction paths and original image paths can be matched (e.g., whether the _mask suffix is correct).")
             print("Also please check if `SEG_COLORS_RGB` in `AnalysisConfig` matches the colors in your mask images *exactly*.")
             exit()

        df = pd.DataFrame(results)
        if 'etdrs_radii_for_viz' in df.columns:
            df = df.drop(columns=['etdrs_radii_for_viz'])
            
        csv_path = os.path.join(cfg.RESULT_ROOT, "etdrs_analysis_summary_detailed.csv")
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        
        print(f"\n--- Processing Complete! All results have been saved to: {cfg.RESULT_ROOT} ---")
        print(f"    Successfully processed: {processed} images")
        print(f"    Skipped (Mask not found): {skipped} images")
        print(f"    Detailed metrics saved to: {csv_path}")
    else:
        print("\n[ERROR] No original image files found in the specified INPUT_BASE_DIRS. Please check your configuration.")