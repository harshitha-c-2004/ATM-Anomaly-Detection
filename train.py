import os
import glob
import yaml
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from collections import Counter

# --- 1. Intelligent Path Setup ---
# Start from the absolute root of the input to ensure we don't miss files
search_root = '/kaggle/input'
print(f"--- Scanning {search_root} recursively for configuration files ---")

# Find any YAML or classes.txt file that might hold class names
yaml_files = glob.glob(os.path.join(search_root, '**', 'data.yaml'), recursive=True)
txt_class_files = glob.glob(os.path.join(search_root, '**', 'classes.txt'), recursive=True)

class_names = []
found_config = False

# Try to load from data.yaml (Standard YOLO/Roboflow)
if yaml_files:
    config_path = yaml_files[0]
    print(f"✅ Found Config: {config_path}")
    try:
        with open(config_path, 'r') as f:
            data_config = yaml.safe_load(f)
            if 'names' in data_config:
                class_names = data_config['names']
                print(f"   Classes Found: {class_names}")
                found_config = True
    except Exception as e:
        print(f"   Error reading YAML: {e}")

# If YAML failed, try classes.txt
if not found_config and txt_class_files:
    config_path = txt_class_files[0]
    print(f"✅ Found Classes File: {config_path}")
    with open(config_path, 'r') as f:
        class_names = [line.strip() for line in f.readlines() if line.strip()]
    print(f"   Classes Found: {class_names}")
    found_config = True

# Fallback: If we still don't have names, we will infer them from the labels
if not found_config:
    print("⚠️ No configuration file found. Class names will be generated as IDs (0, 1, 2...)")

# --- 2. Locate Images and Labels ---
# We need to find the 'train' folder automatically
train_dirs = glob.glob(os.path.join(search_root, '**', 'train'), recursive=True)
if not train_dirs:
    print("❌ Critical Error: Could not find a 'train' folder.")
else:
    # Use the first valid train folder found
    train_path = train_dirs[0]
    images_path = os.path.join(train_path, 'images')
    labels_path = os.path.join(train_path, 'labels')
    
    print(f"\n--- Analyzing Training Data at: {train_path} ---")
    
    # --- 3. Analyze Class Distribution ---
    label_files = glob.glob(os.path.join(labels_path, '*.txt'))
    class_counts = Counter()
    
    print(f"   Parsing {len(label_files)} label files...")
    
    for l_file in label_files:
        with open(l_file, 'r') as f:
            lines = f.readlines()
            for line in lines:
                parts = line.strip().split()
                if len(parts) > 0:
                    class_id = int(parts[0])
                    class_counts[class_id] += 1
    
    # Map IDs to Names (or create placeholder names)
    distribution = {}
    sorted_ids = sorted(class_counts.keys())
    
    # If we didn't find a config, create dummy names based on max ID found
    if not class_names:
        max_id = max(sorted_ids) if sorted_ids else 0
        class_names = [str(i) for i in range(max_id + 1)]
        
    for cid in sorted_ids:
        name = class_names[cid] if cid < len(class_names) else f"Class_{cid}"
        distribution[name] = class_counts[cid]
        
    # Plotting
    if distribution:
        df_dist = pd.DataFrame.from_dict(distribution, orient='index', columns=['Count'])
        print("\n--- Class Balance ---")
        print(df_dist.sort_values(by='Count', ascending=False))
        
        df_dist.sort_values(by='Count', ascending=True).plot(
            kind='barh', figsize=(10, 6), title="Weapon Frequency in Dataset", color='skyblue'
        )
        plt.xlabel("Number of Annotations")
        plt.show()
    
    # --- 4. Visualize Ground Truth ---
    # Grab image files
    img_files = glob.glob(os.path.join(images_path, '*.jpg')) + \
                glob.glob(os.path.join(images_path, '*.png')) + \
                glob.glob(os.path.join(images_path, '*.jpeg'))
                
    if img_files:
        import random
        sample_img_path = random.choice(img_files)
        filename = os.path.basename(sample_img_path)
        # Construct label path
        label_name = os.path.splitext(filename)[0] + '.txt'
        sample_label_path = os.path.join(labels_path, label_name)
        
        print(f"\n--- Visualizing Sample: {filename} ---")
        
        try:
            im = Image.open(sample_img_path)
            fig, ax = plt.subplots(1, figsize=(10,10))
            ax.imshow(im)
            img_w, img_h = im.size
            
            if os.path.exists(sample_label_path):
                with open(sample_label_path, 'r') as f:
                    for line in f.readlines():
                        parts = line.strip().split()
                        cls_id = int(parts[0])
                        x_c, y_c, w, h = map(float, parts[1:5])
                        
                        # Un-normalize coordinates
                        x_min = (x_c - w/2) * img_w
                        y_min = (y_c - h/2) * img_h
                        box_w = w * img_w
                        box_h = h * img_h
                        
                        # Draw Box
                        rect = patches.Rectangle((x_min, y_min), box_w, box_h, linewidth=2, edgecolor='#00FF00', facecolor='none')
                        ax.add_patch(rect)
                        
                        # Draw Label
                        label_txt = class_names[cls_id] if cls_id < len(class_names) else f"ID {cls_id}"
                        plt.text(x_min, y_min - 5, label_txt, color='black', fontsize=12, weight='bold',
                                 bbox=dict(facecolor='#00FF00', edgecolor='none', alpha=0.8))
            else:
                print("Note: This specific image has no labels (empty text file or missing).")
                
            plt.axis('off')
            plt.show()
        except Exception as e:
            print(f"Error displaying image: {e}")