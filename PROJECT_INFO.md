# Project Information

## Internship
**Role:** Mechatronics Engineering Intern  
**Organization:** Invariance Automation Pvt. Ltd., Kanpur  
**Duration:** May 2025 – July 2025

## CV project statement

- Engineered a 3-fiducial-guided optical inspection system to automate solder-joint defect detection on rotated PCBs.
- Applied multi-point SVD transformation and adaptive thresholding for 96% fiducial-detection accuracy; coupled YOLO-based solder-joint detection with JSON coordinate metadata for 94% defect traceability.
- Reached 94% detection accuracy vs an 80% manual baseline while sustaining 15+ PCBs/hr batch throughput.

## Source files supplied

| Repository file | Supplied source |
|---|---|
| `src/fiducial_alignment/pcb_rotated_scan.py` | `final_rot_code.py` |
| `src/fiducial_alignment/fiducial_detector.py` | `unified_code_fid_det.py` |
| `src/inspection/yolo_pcb_detection.py` | `yolo_model_updated.py` |
| `src/reporting/final_report.py` | `final_report.py` |
| `models/my_model.pt` | `my_model.pt` |

## Implementation highlights

### Fiducial alignment
The main scanner contains:
- `PCBTransformCalculator`
- `ArenaCamera`
- `FiducialDetector`
- `GantryController`

The transformation calculator collects fiducial measurements, flips PCB Y to match machine orientation, computes an SVD-based rotation matrix, handles reflections, extracts rotation, and stores scale/offset information.

### Fiducial image processing
The detector contains black-mask and adaptive-threshold pipelines. Circularity is calculated from contour area and perimeter. The black-mask route additionally evaluates a symmetry score; adaptive routes evaluate local contrast. The live detector chooses the highest-circularity result and uses a short averaging buffer.

### Scan planning
The scanner parses `.pos` data relative to `F1`, computes board dimensions from component coordinates, generates an overlapping field-of-view grid, rotates the grid for a rotated board, and stores per-grid metadata.

### Inspection
The YOLO stage writes both pixel-space and PCB-space annotations to JSON and stores annotated images. The supplied model uses the classes:
- `Bad`
- `Good_1`
- `Good_2`

### Reporting
The final report parses Gerber pad coordinates, reads the `F1` offset from the POS file, filters detections, performs class-wise spatial deduplication, and attempts Gerber-coordinate association.

## Scope and evidence

This repository is a packaging of the supplied internship artifacts. Performance figures in the CV statement are preserved as project-reported results; this repository creation step does not independently reproduce or validate those benchmark values.
