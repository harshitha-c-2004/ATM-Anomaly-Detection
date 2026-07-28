# -----------------------------
# 0. INSTALL & PREPARE ENVIRONMENT
# -----------------------------
# !pip install ultralytics
# !pip install "numpy<2.0"   

import os
import shutil
import zipfile
import xml.etree.ElementTree as ET
import random
import yaml
from glob import glob
from pathlib import Path
from tqdm import tqdm
from ultralytics import YOLO

# -----------------------------
# 1. DOWNLOAD DATASETS
# -----------------------------
print("⬇️ Downloading datasets...")

# A. Clone Weapon Datasets
if not os.path.exists("OD-WeaponDetection"):
    print("Cloning Weapon data...") 
    # !git clone https://github.com/ari-dasci/OD-WeaponDetection.git

# B. Download Intruder Dataset (Roboflow)
if not os.path.exists("Intruder_Dataset"):
    print("Downloading Intruder data...")
    # !curl -L "https://app.roboflow.com/ds/ufwmejgksR?key=hjWo5K3vZC" > roboflow.zip
    print("Extracting Intruder data...")
    with zipfile.ZipFile("roboflow.zip", 'r') as zip_ref:
        zip_ref.extractall("Intruder_Dataset")
    os.remove("roboflow.zip")

# ==========================================
# 2. CONFIGURATION
# ==========================================

BASE_DIR = "OD-WeaponDetection"
INTRUDER_DIR = "Intruder_Dataset"
OUTPUT_DIR = "datasets/final_weapon_dataset"

# XML Mapping (For the original 3 datasets)
CLASS_MAP = {
    "pistol": 0, "arma": 0,
    "knife": 1,
    "smartphone": 2, "celular": 2,
    "billete": 3,
    "monedero": 4, "cartera": 4, "purse": 4,
    "tarjeta": 5
}

# Final YOLO Names (IDs 0 to 6)
YOLO_NAMES = {
    0: 'pistol',
    1: 'knife',
    2: 'smartphone',
    3: 'bill',
    4: 'wallet',
    5: 'card',
    6: 'intruder'  # <--- NEW CLASS ADDED
}

# Source Configuration
SOURCES = [
    # Original XML Datasets
    {"name": "pistol_ds", "type": "xml", "path": os.path.join(BASE_DIR, "Pistol detection/xmls"), "img": os.path.join(BASE_DIR, "Pistol detection/Weapons"), "recursive": False},
    {"name": "knife_ds",  "type": "xml", "path": os.path.join(BASE_DIR, "Knife_detection/annotations"), "img": os.path.join(BASE_DIR, "Knife_detection/Images"), "recursive": False},
    {"name": "mixed_ds",  "type": "xml", "path": os.path.join(BASE_DIR, "Weapons and similar handled objects"), "img": os.path.join(BASE_DIR, "Weapons and similar handled objects"), "recursive": True},
    
    # New Roboflow Dataset (TXT format)
    {"name": "intruder_ds", "type": "roboflow", "path": INTRUDER_DIR, "img": INTRUDER_DIR, "recursive": True}
]

# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================

def convert_box(size, box):
    """Normalizes VOC box to YOLO."""
    dw = 1. / size[0]; dh = 1. / size[1]
    x = (box[0] + box[1]) / 2.0
    y = (box[2] + box[3]) / 2.0
    w = box[1] - box[0]
    h = box[3] - box[2]
    return (x * dw, y * dh, w * dw, h * dh)

def find_image_file(filename, search_path, recursive=False):
    """Finds image files ignoring case/extensions."""
    valid_exts = ['.jpg', '.jpeg', '.png', '.bmp']
    basename = os.path.splitext(filename)[0]
    if recursive:
        for root, _, files in os.walk(search_path):
            for f in files:
                if os.path.splitext(f)[0] == basename and os.path.splitext(f)[1].lower() in valid_exts:
                    return os.path.join(root, f)
    else:
        for ext in valid_exts:
            for attempt in [basename + ext, basename + ext.upper()]:
                full = os.path.join(search_path, attempt)
                if os.path.exists(full): return full
    return None

def prepare_dataset():
    if os.path.exists(OUTPUT_DIR): shutil.rmtree(OUTPUT_DIR)
    for s in ['train', 'val']:
        os.makedirs(f"{OUTPUT_DIR}/{s}/images", exist_ok=True)
        os.makedirs(f"{OUTPUT_DIR}/{s}/labels", exist_ok=True)

    print("🚀 Merging Datasets...")
    count_saved = 0

    for source in SOURCES:
        print(f"   📂 Processing {source['name']} ({source['type']})...")
        
        # --- STRATEGY A: PROCESS XML (Weapons) ---
        if source['type'] == "xml":
            xml_files = glob(os.path.join(source['path'], "**", "*.xml"), recursive=source['recursive'])
            for xml_file in tqdm(xml_files):
                try:
                    tree = ET.parse(xml_file); root = tree.getroot()
                    size = root.find('size')
                    if not size: continue
                    w = int(size.find('width').text); h = int(size.find('height').text)
                    if w == 0 or h == 0: continue

                    labels = []
                    for obj in root.findall('object'):
                        name = obj.find('name').text.lower().strip()
                        if name in CLASS_MAP:
                            cid = CLASS_MAP[name]
                            bbox = obj.find('bndbox')
                            b = (float(bbox.find('xmin').text), float(bbox.find('xmax').text), float(bbox.find('ymin').text), float(bbox.find('ymax').text))
                            bb = convert_box((w, h), b)
                            labels.append(f"{cid} {bb[0]:.6f} {bb[1]:.6f} {bb[2]:.6f} {bb[3]:.6f}")

                    if not labels: continue
                    
                    # Find Image
                    img_name = root.find('filename').text or os.path.basename(xml_file)
                    src_img = find_image_file(img_name, source['img'], source['recursive'])
                    if not src_img: continue
                    
                    # Save
                    save_data(source['name'], src_img, labels)
                    count_saved += 1
                except: continue

        # --- STRATEGY B: PROCESS ROBOFLOW TXT (Intruders) ---
        elif source['type'] == "roboflow":
            # Find all txt files recursively in the folder
            txt_files = glob(os.path.join(source['path'], "**", "*.txt"), recursive=True)
            for txt_file in tqdm(txt_files):
                if "classes.txt" in txt_file or "README" in txt_file: continue
                
                try:
                    labels = []
                    with open(txt_file, 'r') as f:
                        lines = f.readlines()
                        for line in lines:
                            parts = line.strip().split()
                            if len(parts) >= 5:
                                # Roboflow Class 0 (Intruder) -> Map to ID 6
                                if parts[0] == '0': 
                                    new_id = 6
                                    labels.append(f"{new_id} {parts[1]} {parts[2]} {parts[3]} {parts[4]}")
                    
                    if not labels: continue

                    # Find Corresponding Image (Roboflow keeps them in same folder usually)
                    img_base = os.path.splitext(txt_file)[0]
                    src_img = None
                    for ext in ['.jpg', '.jpeg', '.png']:
                        if os.path.exists(img_base + ext):
                            src_img = img_base + ext
                            break
                    
                    if not src_img: continue
                    
                    # Save
                    save_data(source['name'], src_img, labels)
                    count_saved += 1
                except: continue

    print(f"\n✅ Total Images Ready: {count_saved}")

def save_data(source_name, img_path, labels):
    split = "train" if random.random() < 0.8 else "val"
    unique_name = f"{source_name}_{os.path.basename(img_path)}"
    
    shutil.copy(img_path, f"{OUTPUT_DIR}/{split}/images/{unique_name}")
    txt_name = os.path.splitext(unique_name)[0] + ".txt"
    with open(f"{OUTPUT_DIR}/{split}/labels/{txt_name}", "w") as f:
        f.write("\n".join(labels))

# ==========================================
# 4. EXECUTION
# ==========================================

# 1. Run Data Prep
prepare_dataset()

# 2. Config File
yaml_content = {
    'path': os.path.abspath(OUTPUT_DIR),
    'train': 'train/images',
    'val': 'val/images',
    'nc': len(YOLO_NAMES),
    'names': YOLO_NAMES
}
with open("weapon_config.yaml", "w") as f: yaml.dump(yaml_content, f)

# 3. Cleanup & Train
print("\n🔥 Starting Training...")
print(f"   Classes: {YOLO_NAMES}")

for f in ["yolo11n.pt", "yolov8n.pt"]:
    if os.path.exists(f): os.remove(f)

model = YOLO('yolov8n.pt') 

model.train(
    data='weapon_config.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    name='unified_weapon_intruder_detector',
    patience=10,
    amp=False  # Prevents crash
)