import os
import json
import glob
import re
from datetime import datetime
from collections import defaultdict
from pathlib import Path

# Configuration
DEDUPLICATION_THRESHOLD_X_MM = 2.5  # Max X difference to consider same component
DEDUPLICATION_THRESHOLD_Y_MM = 0.9  # Max Y difference to consider same component
GERBER_MATCH_THRESHOLD_X_MM = 1.1    # Max X difference to match with Gerber component
GERBER_MATCH_THRESHOLD_Y_MM = 1.1    # Max Y difference to match with Gerber component
MIN_CONFIDENCE = 0.5  # Minimum confidence to consider a detection

def parse_gerber_file(gerber_path):
    """Parse Gerber file to extract component pad locations."""
    components = defaultdict(list)
    
    try:
        with open(gerber_path, 'r') as f:
            current_component = None
            for line in f:
                # Check for component start
                if line.startswith('%TO.'):
                    current_component = line.split('.')[1].split('*')[0]
                # Check for pad coordinates
                elif current_component and ('D03' in line):
                    # Extract X and Y coordinates (format: X12345678Y-12345678)
                    coords = re.findall(r'X([-+]?\d+)Y([-+]?\d+)', line)
                    if coords:
                        x = float(coords[0][0]) / 1000000  # Convert to mm
                        y = float(coords[0][1]) / 1000000  # Convert to mm
                        components[current_component].append((x, y))
                elif line.startswith('%TD'):
                    current_component = None
    except Exception as e:
        print(f"⚠️ Error parsing Gerber file: {e}")
    
    # Calculate component centers from pads
    component_centers = {}
    for comp, pads in components.items():
        if len(pads) >= 1:  # Need at least one pad
            avg_x = sum(p[0] for p in pads) / len(pads)
            avg_y = sum(p[1] for p in pads) / len(pads)
            component_centers[comp] = (avg_x, avg_y)
    
    return component_centers

def get_fiducial_offset(pos_file_path):
    """Get F1 fiducial coordinates from .pos file."""
    try:
        with open(pos_file_path, 'r') as f:
            for line in f:
                if line.startswith('F1'):
                    parts = line.split()
                    if len(parts) >= 5:
                        return float(parts[3]), float(parts[4])  # F1_x, F1_y
    except Exception as e:
        print(f"⚠️ Error reading .pos file: {e}")
    return 0.0, 0.0  # Default if not found

def generate_final_report():
    # Path configuration
    INPUT_DIR = r"C:\Users\YASH\Documents\PCB_intern_project\week2\my_model_detector\output_images_detect_20250808_175239\annotations"
    GERBER_PATH = r"C:\Users\YASH\Documents\PCB_intern_project\week1\PICK_PLACE_TESTING_PCB-F_Paste[1].gbr.txt"
    POS_FILE_PATH = r"C:\Users\YASH\Documents\PCB_intern_project\week1\PICK_PLACE_TESTING_PCB-top_green.pos"
    
    OUTPUT_DIR = os.path.join(
        r"C:\Users\YASH\Documents\PCB_intern_project\week2\my_model_detector\final_report",
        f"final_report{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    OUTPUT_JSON_PATH = os.path.join(OUTPUT_DIR, "final_report.json")

    # Get F1 offset from .pos file
    f1_x, f1_y = get_fiducial_offset(POS_FILE_PATH)
    print(f"🔍 Fiducial F1 offset: X={f1_x}, Y={f1_y}")

    # Parse Gerber file and adjust coordinates with F1 offset
    gerber_components = parse_gerber_file(GERBER_PATH)
    adjusted_gerber = {}
    for comp, (x, y) in gerber_components.items():
        adjusted_gerber[comp] = (x - f1_x, y - f1_y)
    
    print(f"🔍 Found {len(adjusted_gerber)} components in Gerber file")

    # Get all JSON annotation files
    json_files = glob.glob(os.path.join(INPUT_DIR, 'r*.json'))
    if not json_files:
        print(f"❌ Error: No JSON files found in {INPUT_DIR}")
        return

    print(f"🔍 Found {len(json_files)} annotation files to process")

    # Load all detections
    all_detections = []
    for json_file in json_files:
        with open(json_file) as f:
            data = json.load(f)
            all_detections.extend(data['detections'])

    # Filter by confidence and ensure PCB coordinates exist
    valid_detections = [
        det for det in all_detections 
        if det['confidence'] >= MIN_CONFIDENCE and 'pcb_center_mm' in det
    ]

    # Deduplication process
    final_components = []
    component_groups = defaultdict(list)

    # Group by class first
    for det in valid_detections:
        component_groups[det['class']].append(det)

    # Process each class group
    for class_name, detections in component_groups.items():
        # Sort by confidence (highest first)
        detections.sort(key=lambda x: x['confidence'], reverse=True)
        
        # Compare each detection with others
        while detections:
            current = detections.pop(0)
            duplicates = []
            
            # Find duplicates based on position thresholds
            for i, det in enumerate(detections):
                dx = abs(current['pcb_center_mm'][0] - det['pcb_center_mm'][0])
                dy = abs(current['pcb_center_mm'][1] - det['pcb_center_mm'][1])
                
                if dx <= DEDUPLICATION_THRESHOLD_X_MM and dy <= DEDUPLICATION_THRESHOLD_Y_MM:
                    duplicates.append(i)
            
            # Remove duplicates (from highest to lowest index)
            for i in sorted(duplicates, reverse=True):
                detections.pop(i)
            
            # Add the highest confidence detection to final list
            final_components.append(current)

    # Match with Gerber components
    for comp in final_components:
        comp['component'] = None  # Initialize component name
        cx, cy = comp['pcb_center_mm']
        
        for gerber_comp, (gx, gy) in adjusted_gerber.items():
            dx = abs(cx - gx)
            dy = abs(cy - gy)
            
            if dx <= GERBER_MATCH_THRESHOLD_X_MM and dy <= GERBER_MATCH_THRESHOLD_Y_MM:
                comp['component'] = gerber_comp
                break  # Use first match

    # Generate final report
    final_report = {
        "info": {
            "description": "PCB Component Final Report (Deduplicated)",
            "date_created": datetime.now().isoformat(),
            "parameters": {
                "deduplication_threshold_x_mm": DEDUPLICATION_THRESHOLD_X_MM,
                "deduplication_threshold_y_mm": DEDUPLICATION_THRESHOLD_Y_MM,
                "gerber_match_threshold_x_mm": GERBER_MATCH_THRESHOLD_X_MM,
                "gerber_match_threshold_y_mm": GERBER_MATCH_THRESHOLD_Y_MM,
                "min_confidence": MIN_CONFIDENCE,
                "fiducial_offset": {"F1_x": f1_x, "F1_y": f1_y}
            }
        },
        "statistics": {
            "total_images_processed": len(json_files),
            "total_detections_before_deduplication": len(all_detections),
            "total_valid_detections": len(valid_detections),
            "total_components_after_deduplication": len(final_components),
            "components_with_gerber_match": sum(1 for c in final_components if c['component'] is not None),
            "components_by_class": defaultdict(int)
        },
        "components": []
    }

    # Populate components and counts
    for comp in final_components:
        final_report["statistics"]["components_by_class"][comp['class']] += 1
        component_data = {
            "class": comp['class'],
            "confidence": comp['confidence'],
            "pcb_center_mm": comp['pcb_center_mm'],
            "pcb_bbox_mm": comp['pcb_bbox_mm'],
        }
        if comp['component']:
            component_data["component"] = comp['component']
        final_report["components"].append(component_data)

    # Convert defaultdict to regular dict for JSON serialization
    final_report["statistics"]["components_by_class"] = dict(final_report["statistics"]["components_by_class"])

    # Save final report
    with open(OUTPUT_JSON_PATH, 'w') as f:
        json.dump(final_report, f, indent=2)
    
    print(f"✅ Final report generated with {len(final_components)} unique components")
    print(f"Saved to: {OUTPUT_JSON_PATH}")

    # Print summary
    print("\n=== Deduplication Summary ===")
    print(f"Total detections: {len(all_detections)}")
    print(f"Valid detections: {len(valid_detections)}")
    print(f"Unique components: {len(final_components)}")
    print(f"Components matched with Gerber: {final_report['statistics']['components_with_gerber_match']}")
    print("\nComponent counts:")
    for class_name, count in final_report["statistics"]["components_by_class"].items():
        print(f"- {class_name}: {count}")

if __name__ == "__main__":
    generate_final_report()