# !pip install ultralytics -q
# !pip install "numpy < 2"

import os
import shutil
import json
import random
import yaml
from tqdm.notebook import tqdm
from ultralytics import YOLO

# ==========================================
# 1. SETUP & DEFINITIONS
# ==========================================
FINAL_DIR = "merged_dataset_v3"
# Clean up previous runs
if os.path.exists(FINAL_DIR):
    shutil.rmtree(FINAL_DIR)

# Create YOLO structure
for split in ['train', 'val']:
    os.makedirs(os.path.join(FINAL_DIR, 'images', split), exist_ok=True)
    os.makedirs(os.path.join(FINAL_DIR, 'labels', split), exist_ok=True)

print(f"Created {FINAL_DIR} structure.")

# ==========================================
# 2. PROCESS DATASET A (DatasetNinja - KNIVES)
# ==========================================
print("\n--- Processing Dataset A (DatasetNinja: Knives) ---")
A_URL = "https://assets.supervisely.com/remote/eyJsaW5rIjogInMzOi8vc3VwZXJ2aXNlbHktZGF0YXNldHMvMjc5Nl9PRC1XZWFwb25EZXRlY3Rpb246IEtuaWZlIERldGVjdGlvbi9vZC13ZWFwb25kZXRlY3Rpb246LWtuaWZlLWRldGVjdGlvbi1EYXRhc2V0TmluamEudGFyIiwgInNpZyI6ICJ5WHQ5bUtCcEc3Z2hXN1ViOUVkSEQ5OWtZZGpQSm1kcDRVeG04S3czbEJFPSJ9?response-content-disposition=attachment%3B%20filename%3D%22od-weapondetection%3A-knife-detection-DatasetNinja.tar%22"

if not os.path.exists("raw_a"):
    os.makedirs("raw_a", exist_ok=True)
    if not os.path.exists("dataset_a.tar"):
        print("Downloading Dataset A...")
        os.system(f'wget -O dataset_a.tar "{A_URL}"')
    print("Extracting Dataset A...")
    os.system('tar -xf dataset_a.tar -C raw_a')

# Find Root
root_a = None
for r, d, f in os.walk("raw_a"):
    if "meta.json" in f:
        root_a = r
        break

# Process A (Map to Class 0)
pairs_a = []
for ds_name in os.listdir(root_a):
    img_d = os.path.join(root_a, ds_name, "img")
    ann_d = os.path.join(root_a, ds_name, "ann")
    if os.path.isdir(img_d):
        for img in os.listdir(img_d):
            pairs_a.append((os.path.join(img_d, img), os.path.join(ann_d, img+".json")))

print(f"Dataset A: Found {len(pairs_a)} images")

for img_path, ann_path in tqdm(pairs_a):
    with open(ann_path) as f:
        data = json.load(f)
    
    h_img, w_img = data['size']['height'], data['size']['width']
    lines = []
    
    for obj in data['objects']:
        if 'points' in obj and 'exterior' in obj['points']:
            pts = obj['points']['exterior']
            x_vals = [p[0] for p in pts]
            y_vals = [p[1] for p in pts]
            
            # YOLO Calc
            x_c = (min(x_vals) + max(x_vals)) / 2.0 / w_img
            y_c = (min(y_vals) + max(y_vals)) / 2.0 / h_img
            bw = (max(x_vals) - min(x_vals)) / w_img
            bh = (max(y_vals) - min(y_vals)) / h_img
            
            # FORCE CLASS 0 (Knife)
            lines.append(f"0 {x_c} {y_c} {bw} {bh}")
            
    if lines:
        split = 'train' if random.random() < 0.8 else 'val'
        fname = "A_" + os.path.basename(img_path)
        shutil.copy(img_path, os.path.join(FINAL_DIR, 'images', split, fname))
        with open(os.path.join(FINAL_DIR, 'labels', split, os.path.splitext(fname)[0] + ".txt"), 'w') as f:
            f.write("\n".join(lines))

# ==========================================
# 3. PROCESS DATASET B (Kaggle - GUNS & KNIVES)
# ==========================================
print("\n--- Processing Dataset B (Kaggle: Guns & Knives) ---")
BASE_B = "/kaggle/input/guns-knives-object-detection/guns-knives-yolo/guns-knives-yolo"
# Mapping: Already 0=Knife, 1=Pistol. No change needed.

if os.path.exists(BASE_B):
    splits_mapping = {'train': 'train', 'valid': 'val', 'test': 'val'}
    
    for src_split, target_split in splits_mapping.items():
        src_img_dir = os.path.join(BASE_B, src_split, 'images')
        src_lbl_dir = os.path.join(BASE_B, src_split, 'labels')
        
        if not os.path.exists(src_img_dir): continue
        
        images = os.listdir(src_img_dir)
        print(f"Dataset B ({src_split}): Merging {len(images)} images...")
        
        for img_name in images:
            fname = "B_" + img_name
            dst_img_path = os.path.join(FINAL_DIR, 'images', target_split, fname)
            dst_lbl_path = os.path.join(FINAL_DIR, 'labels', target_split, os.path.splitext(fname)[0] + ".txt")
            
            # Copy Image
            shutil.copy(os.path.join(src_img_dir, img_name), dst_img_path)
            
            # Copy Label (Direct copy, classes are already 0 and 1)
            src_lbl = os.path.join(src_lbl_dir, os.path.splitext(img_name)[0] + ".txt")
            if os.path.exists(src_lbl):
                shutil.copy(src_lbl, dst_lbl_path)
else:
    print("WARNING: Dataset B path not found. Is the Kaggle dataset added?")

# ==========================================
# 4. PROCESS DATASET C (Roboflow - MASKS)
# ==========================================
print("\n--- Processing Dataset C (Roboflow: Masks) ---")

# Create a clean folder for C
if os.path.exists("raw_c"): shutil.rmtree("raw_c")
os.makedirs("raw_c", exist_ok=True)

# Download and Unzip inside raw_c
print("Downloading Roboflow data...")
os.system('cd raw_c && curl -L "https://app.roboflow.com/ds/fiSW55k8si?key=CCZFmhOr0c" > roboflow.zip && unzip -q roboflow.zip && rm roboflow.zip')

# Define our Roboflow Mapping logic
# We only want Class 5 (Mask) -> Map to Master Class 2
ROBOFLOW_TARGET_CLASS = 5
MASTER_MASK_ID = 2

for split in ['train', 'valid', 'test']:
    # Roboflow structure: raw_c/train/images
    rf_split = split
    if split == 'valid': rf_split = 'valid' # just being explicit
    
    src_img_dir = os.path.join("raw_c", rf_split, "images")
    src_lbl_dir = os.path.join("raw_c", rf_split, "labels")
    
    # Map 'valid' and 'test' to 'val' for our final set
    target_split = 'train' if split == 'train' else 'val'
    
    if not os.path.exists(src_img_dir): continue
    
    images = os.listdir(src_img_dir)
    print(f"Dataset C ({split}): Scanning {len(images)} images...")
    
    count_c = 0
    for img_name in images:
        lbl_name = os.path.splitext(img_name)[0] + ".txt"
        src_lbl = os.path.join(src_lbl_dir, lbl_name)
        
        if not os.path.exists(src_lbl): continue
        
        # Read label file
        with open(src_lbl, 'r') as f:
            lines = f.readlines()
        
        new_lines = []
        for line in lines:
            parts = line.strip().split()
            cls_id = int(parts[0])
            
            # FILTER: We only want Class 5 (The Balaclava/Mask)
            if cls_id == ROBOFLOW_TARGET_CLASS:
                # REMAP: Change 5 -> 2
                new_line = f"{MASTER_MASK_ID} " + " ".join(parts[1:])
                new_lines.append(new_line)
        
        # Only save if we found a mask in this image
        if new_lines:
            fname = "C_" + img_name
            # Copy Image
            shutil.copy(os.path.join(src_img_dir, img_name), 
                        os.path.join(FINAL_DIR, 'images', target_split, fname))
            # Save new label
            with open(os.path.join(FINAL_DIR, 'labels', target_split, os.path.splitext(fname)[0] + ".txt"), 'w') as f:
                f.write("\n".join(new_lines))
            count_c += 1
            
    print(f"Dataset C ({split}): Added {count_c} images containing masks.")

# ==========================================
# 5. TRAIN FINAL MODEL
# ==========================================
print("\n--- Starting Final Training ---")

yaml_content = f"""
train: {os.path.abspath(os.path.join(FINAL_DIR, 'images', 'train'))}
val: {os.path.abspath(os.path.join(FINAL_DIR, 'images', 'val'))}

nc: 3
names: ['knife', 'pistol', 'mask']
"""

with open('final_data_v3.yaml', 'w') as f:
    f.write(yaml_content)

# Use Medium model
model = YOLO("yolo11n.pt") 

model.train(
    data="final_data_v3.yaml",
    epochs=50, 
    imgsz=640,
    batch=16,
    name="weapon_and_mask_detector"
)