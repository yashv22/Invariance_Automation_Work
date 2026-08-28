import os
import sys
import glob
import json
import cv2
import numpy as np
from datetime import datetime
from pathlib import Path
from ultralytics import YOLO
import argparse
import time
from shapely.geometry import Point, box as shapely_box
import math

# Configuration - Update these according to your model
#CLASS_NAMES = ['Capacitor','Diode','IC','LED','Mosfet','Pad','Resistor']
CLASS_NAMES = ['Bad','Good_1','Good_2']
PAD_CLASS_ID = 0  # Index of 'pad' in CLASS_NAMES

# Path configuration
MODEL_PATH = r"C:/Users/YASH/Documents/PCB_intern_project/week2/my_model_detector/my_model.pt"
SOURCE_DIR = r"C:\Users\YASH\Documents\PCB_intern_project\week1\scan_results\20250808_164613"
#SOURCE_DIR = r"C:\Users\YASH\Documents\PCB_intern_project\week1\scan_results\20250715_184357"
OUTPUT_DIR = os.path.join(r"C:/Users/YASH/Documents/PCB_intern_project/week2/my_model_detector", 
                         f"output_images_detect_{datetime.now().strftime('%Y%m%d_%H%M%S')}")

def run_pcb_detection():
    """
    Run YOLOv8 inference on PCB scan images with PCB coordinate conversion.
    Output includes:
    - Pixel coordinates (bbox)
    - Normalized coordinates (bbox_normalized)
    - PCB coordinates in mm (pcb_bbox_mm)
    """
    # Create output directories
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    json_dir = os.path.join(OUTPUT_DIR, 'annotations')
    os.makedirs(json_dir, exist_ok=True)
    img_dir = os.path.join(OUTPUT_DIR, 'annotated_images')
    os.makedirs(img_dir, exist_ok=True)

    # Load model
    try:
        model = YOLO(MODEL_PATH)
        print(f"✅ Loaded model from {MODEL_PATH}")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        sys.exit(1)

    # Get sorted list of scan images (r0_c0.png, r0_c1.png, etc.)
    image_paths = sorted(
        glob.glob(os.path.join(SOURCE_DIR, 'r*.[jp][pn]g')),
        key=lambda x: (int(Path(x).stem.split('_')[0][1:]),  # row number
                      int(Path(x).stem.split('_')[1][1:]))   # column number
    )
    
    if not image_paths:
        print(f"❌ Error: No images found in {SOURCE_DIR}")
        sys.exit(1)

    print(f"🔍 Found {len(image_paths)} PCB scan images to process")
    
    # Process each image
    for img_idx, img_path in enumerate(image_paths):
        image_name = os.path.basename(img_path)
        base_name = Path(img_path).stem
        print(f"\n🔄 Processing {img_idx+1}/{len(image_paths)}: {image_name}")
        
        # Load corresponding grid metadata
        grid_meta_path = os.path.join(SOURCE_DIR, f"{base_name}.json")
        try:
            with open(grid_meta_path) as f:
                grid_meta = json.load(f)
            print(f"✅ Loaded grid metadata for {base_name}")
        except Exception as e:
            print(f"⚠️ Warning: No grid metadata found for {base_name}: {e}")
            grid_meta = None
        
        # Load image
        frame = cv2.imread(img_path)
        if frame is None:
            print(f"❌ Error: Could not read image {img_path}")
            continue
            
        # Run inference
        results = model(frame, imgsz=640, conf=0.5, verbose=False)
        result = results[0]
        
        # Prepare annotation data
        img_w, img_h = result.orig_shape[1], result.orig_shape[0]
        
        coco_data = {
            "info": {
                "description": "PCB Component Detection with PCB Coordinates",
                "date_created": datetime.now().isoformat(),
                "grid_metadata": grid_meta  # Include full grid metadata
            },
            "image_info": {
                "file_name": image_name,
                "width": img_w,
                "height": img_h,
                "scan_position": base_name
            },
            "detections": [],
            "categories": [{"id": i, "name": name} for i, name in enumerate(CLASS_NAMES)]
        }

        # Process detections
        detection_counts = {name: 0 for name in CLASS_NAMES}
        
        for box in result.boxes:
            cls_id = int(box.cls)
            cls_name = CLASS_NAMES[cls_id]
            conf = float(box.conf)
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            
            # Calculate normalized coordinates
            x1_norm, y1_norm = x1 / img_w, y1 / img_h
            x2_norm, y2_norm = x2 / img_w, y2 / img_h

            detection = {
                "class": cls_name,
                "confidence": round(conf, 4),
                "bbox": [round(x, 2) for x in [x1, y1, x2, y2]],
                "bbox_normalized": [
                    round(x1_norm, 4),
                    round(y1_norm, 4),
                    round(x2_norm, 4),
                    round(y2_norm, 4)
                ],
                "area": round((x2 - x1) * (y2 - y1), 2)
            }
            
            if grid_meta and "pcb_coords" in grid_meta:
                # Calculate rotation from adjacent grid positions
                rotation_deg = 0.0
                
                try:
                    # Get current grid position
                    row = grid_meta["grid_position"]["row"]
                    col = grid_meta["grid_position"]["col"]
                    
                    # Get adjacent grid metadata (same row, next column)
                    next_col_meta_path = os.path.join(SOURCE_DIR, f"r{row}_c{col+1}.json")
                    if os.path.exists(next_col_meta_path):
                        with open(next_col_meta_path) as f:
                            next_meta = json.load(f)
                            
                        # Get current and next grid centers
                        current_center = grid_meta["machine_coords"]["center"]
                        next_center = next_meta["machine_coords"]["center"]
                        
                        # Calculate vector between adjacent centers
                        dx = next_center[0] - current_center[0]
                        dy = next_center[1] - current_center[1]
                        if dx < 0:
                            dx = -dx
                            dy = -dy
                        # Calculate angle (in radians) and convert to degrees
                        rotation_rad = math.atan2(dy, dx)
                        rotation_deg = math.degrees(rotation_rad)
                        
                        print(f"Calculated rotation: {rotation_deg:.2f}° from grid ({row},{col}) to ({row},{col+1})")
                except Exception as e:
                    print(f"⚠️ Could not calculate rotation: {e}")
                    rotation_deg = 0.0

                # Now use this rotation in your conversion
                theta = math.radians(rotation_deg)
                cos_t = math.cos(theta)
                sin_t = math.sin(theta)
                
                # Get FOV corners in PCB coordinates (Y+ up)
                top_left = grid_meta["pcb_coords"]["top_left"]
                top_right = grid_meta["pcb_coords"]["top_right"]
                bottom_left = grid_meta["pcb_coords"]["bottom_left"]
                
                # Calculate FOV dimensions in PCB space
                fov_width_pcb = top_right[0] - top_left[0]
                fov_height_pcb = (top_left[1] - bottom_left[1])  # Y+ up
                
                # Convert normalized coords to camera-local mm offsets (Y+ down)
                cam_dx_mm = x1_norm * fov_width_pcb
                cam_dy_mm = (y1_norm) * fov_height_pcb
                
                # Rotate these offsets to PCB coordinates (Y+ up)
                pcb_dx = cam_dx_mm * cos_t +( cam_dy_mm * sin_t)
                pcb_dy = cam_dx_mm * sin_t +( cam_dy_mm * cos_t)  # Y+ up
                # Add to top-left corner position
                pcb_x1 = (top_right[0]) - pcb_dx
                pcb_y1 = (bottom_left[1]) + pcb_dy
                
                # Repeat for (x2_norm, y2_norm)
                cam_dx_mm = x2_norm * fov_width_pcb
                cam_dy_mm = (y2_norm) * fov_height_pcb
                pcb_dx = cam_dx_mm * cos_t +( cam_dy_mm * sin_t)
                pcb_dy = cam_dx_mm * sin_t +( cam_dy_mm * cos_t)
                pcb_x2 = (top_right[0]) - pcb_dx
                pcb_y2 = (bottom_left[1]) + pcb_dy
                
                detection["pcb_bbox_mm"] = [
                    round(pcb_x1, 4),
                    round(pcb_y1, 4),
                    round(pcb_x2, 4),
                    round(pcb_y2, 4)
                ]

                # Also store center point for reference
                detection["pcb_center_mm"] = [
                    round((pcb_x1 + pcb_x2) / 2, 4),
                    round((pcb_y1 + pcb_y2) / 2, 4)
                ]

            coco_data["detections"].append(detection)
            detection_counts[cls_name] += 1

            # Draw on image (optional)
            color = (36, 255, 12) if cls_id != PAD_CLASS_ID else (12, 12, 255)
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            label = f"{cls_name}: {conf:.2f}"
            cv2.putText(frame, label, (int(x1), int(y1)-5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # Add detection counts
        coco_data["detection_counts"] = detection_counts

        # Save JSON annotation
        json_path = os.path.join(json_dir, f"{base_name}.json")
        with open(json_path, 'w') as f:
            json.dump(coco_data, f, indent=2)
        print(f"✅ Saved annotations with PCB coordinates: {json_path}")

        # Save annotated image
        output_img_path = os.path.join(img_dir, image_name)
        cv2.imwrite(output_img_path, frame)
        print(f"✅ Saved annotated image: {output_img_path}")

        # Print summary
        print(f"📊 Detections: {', '.join([f'{k}: {v}' for k, v in detection_counts.items() if v > 0])}")

if __name__ == "__main__":
    # Validate paths
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Error: Model file not found at {MODEL_PATH}")
        sys.exit(1)
        
    if not os.path.exists(SOURCE_DIR):
        print(f"❌ Error: Source directory not found at {SOURCE_DIR}")
        sys.exit(1)
    
    print("⚡ Starting PCB Component Detection with PCB Coordinate Conversion")
    print(f"Model: {MODEL_PATH}")
    print(f"Source: {SOURCE_DIR}")
    print(f"Output: {OUTPUT_DIR}")
    
    start_time = time.time()
    run_pcb_detection()
    print(f"\n🎉 Processing completed in {time.time() - start_time:.2f} seconds!")

