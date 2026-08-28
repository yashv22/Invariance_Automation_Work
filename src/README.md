# Source Code

The files in this directory are copies of the source files supplied for this repository build.

- `fiducial_alignment/pcb_rotated_scan.py` — integrated camera, gantry, fiducial alignment, coordinate transformation, grid generation, and scan acquisition.
- `fiducial_alignment/fiducial_detector.py` — standalone fiducial image-processing implementation.
- `inspection/yolo_pcb_detection.py` — YOLO inference and PCB-coordinate conversion.
- `reporting/final_report.py` — confidence filtering, deduplication, Gerber matching, and JSON report generation.

The code has intentionally not been silently rewritten so that the repository remains faithful to the supplied internship implementation.
