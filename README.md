# Automated PCB Optical Inspection & Rotated-Board Scanning

**Mechatronics Engineering Internship — Invariance Automation Pvt. Ltd., Kanpur**  
**May 2025 – July 2025**

An automated optical-inspection pipeline for scanning rotated PCBs, locating fiducials, converting image detections into PCB coordinates, and associating detected solder-joint classes with manufacturing coordinate data.

> **Portfolio note:** This repository contains the code and trained model artifacts shared from the internship project. Hardware-specific paths, serial-port settings, camera identifiers, and controller commands are retained where they appeared in the supplied source.

## Project at a glance

- **3-fiducial PCB alignment** using multi-point SVD-based rigid transformation.
- **Robust fiducial detection** using black masking plus adaptive-threshold variants, morphological processing, circularity, symmetry/contrast scoring, and temporal averaging.
- **Automated XY gantry scanning** through serial G-code control with homing, soft-zeroing, coordinate limits, and emergency-stop handling.
- **Rotation-aware scan-grid generation** with overlapping camera fields of view and serpentine/zig-zag traversal.
- **YOLO-based solder-joint inspection** with classes `Bad`, `Good_1`, and `Good_2`.
- **Pixel-to-PCB coordinate conversion** using scan-grid metadata and board rotation.
- **Gerber/POS cross-referencing** to associate detected locations with component references.
- **Deduplication and final reporting** using PCB-coordinate proximity thresholds.

## Pipeline

```text
                         ┌──────────────────────┐
                         │  PCB + 3 Fiducials   │
                         └──────────┬───────────┘
                                    │
                                    ▼
                    ┌──────────────────────────────┐
                    │ POS / Gerber reference data  │
                    └──────────────┬───────────────┘
                                   │
                                   ▼
                    ┌──────────────────────────────┐
                    │ Fiducial detection            │
                    │ • Black mask                  │
                    │ • Adaptive threshold          │
                    │ • Inverse threshold           │
                    │ • Morphological closing       │
                    └──────────────┬───────────────┘
                                   │
                                   ▼
                    ┌──────────────────────────────┐
                    │ Multi-point SVD transformation│
                    │ PCB frame ↔ machine frame     │
                    └──────────────┬───────────────┘
                                   │
                                   ▼
                    ┌──────────────────────────────┐
                    │ Rotation-aware scan grid      │
                    │ 25% FOV overlap + serpentine  │
                    └──────────────┬───────────────┘
                                   │
                    ┌──────────────┴──────────────┐
                    ▼                             ▼
          ┌─────────────────┐           ┌────────────────────┐
          │ Arena camera +  │           │ Per-tile metadata  │
          │ XY gantry       │           │ machine/PCB coords │
          └────────┬────────┘           └──────────┬─────────┘
                   │                               │
                   └──────────────┬────────────────┘
                                  ▼
                    ┌──────────────────────────────┐
                    │ YOLO solder-joint detection   │
                    │ Bad / Good_1 / Good_2         │
                    └──────────────┬───────────────┘
                                   │
                                   ▼
                    ┌──────────────────────────────┐
                    │ PCB-coordinate annotations    │
                    │ bbox + center + confidence    │
                    └──────────────┬───────────────┘
                                   │
                                   ▼
                    ┌──────────────────────────────┐
                    │ Deduplication + Gerber match │
                    │ → final JSON inspection data │
                    └──────────────────────────────┘
```

## Repository structure

```text
Invariance-Automation-Work/
├── README.md
├── PROJECT_INFO.md
├── requirements.txt
├── .gitignore
├── .gitattributes
│
├── configs/
│   └── hardware_config.md
│
├── docs/
│   └── system_overview.md
│
├── models/
│   └── my_model.pt
│
└── src/
    ├── fiducial_alignment/
    │   ├── pcb_rotated_scan.py
    │   └── fiducial_detector.py
    │
    ├── inspection/
    │   └── yolo_pcb_detection.py
    │
    └── reporting/
        └── final_report.py
```

## 1. Fiducial detection

The detector evaluates multiple image-processing strategies and selects the candidate with the highest contour circularity.

The supplied implementation includes:

1. HSV black masking for the green PCB.
2. Adaptive thresholding.
3. Inverse adaptive thresholding.
4. Adaptive thresholding with morphological closing.

Candidate filtering uses contour area, minimum enclosing-circle radius, circularity, and either symmetry or local contrast. The live detector also averages recent detections before returning the fiducial position.

This design is useful because the fiducial appearance can change with illumination, board rotation, and image conditions.

## 2. Multi-fiducial alignment

The scanner records board-space and machine-space measurements for fiducials. Relative coordinates are constructed with respect to `F1`, with the PCB Y-axis inverted to match the machine coordinate convention.

The transformation is obtained from the cross-covariance matrix:

```text
H = board_pointsᵀ · machine_points
H = U Σ Vᵀ
R = V Uᵀ
```

The implementation also checks for a reflection case and extracts the resulting rotation angle. The calibrated transform stores rotation, scale, and the machine-space location of `F1`.

## 3. Automated gantry scanning

The scan controller communicates with the XY gantry through serial G-code.

Implemented control operations include:

- serial-port discovery and connection
- `G28 X Y` homing
- absolute XY movement
- `G92 X0 Y0` soft-zeroing
- `M84` motor disable
- `M114` position query
- coordinate-limit checks
- emergency stop through `M112`
- safety-aware movement helper

The scan grid uses a **25% overlap** between adjacent fields of view and follows a serpentine traversal pattern. For rotated boards, grid coordinates are rotated into machine coordinates.

## 4. Image acquisition and metadata

The Arena camera interface initializes the selected camera, configures acquisition, captures frames, converts them into NumPy/OpenCV images, and stores each scan tile as PNG.

Each tile can also receive a JSON metadata file containing:

- machine-space center and corners
- PCB-space corners
- row/column grid position
- field-of-view dimensions

The inspection stage later uses this metadata to recover PCB-space coordinates for detected regions.

## 5. YOLO inspection

The supplied inference script loads `my_model.pt` and runs YOLO inference on the scanned images.

Current classes in the supplied implementation:

```text
Bad
Good_1
Good_2
```

For each detection, the script records:

- class
- confidence
- pixel bounding box
- normalized bounding box
- detection area
- PCB-space bounding box
- PCB-space center

Rotation is estimated from adjacent scan-grid centers and incorporated into the pixel-to-PCB coordinate conversion.

## 6. Gerber/POS association and reporting

The final reporting stage combines detector JSON files with manufacturing coordinate data.

The report code:

1. Parses Gerber component/pad coordinates.
2. Reads the `F1` fiducial offset from the POS file.
3. Adjusts Gerber coordinates relative to `F1`.
4. Loads detector JSON annotations.
5. Filters detections below the configured confidence threshold.
6. Deduplicates detections within X/Y PCB-coordinate tolerances.
7. Matches the resulting component locations against Gerber coordinates.
8. Writes a structured final JSON report with detection statistics and component-level records.

### Supplied matching parameters

| Parameter | Value |
|---|---:|
| Minimum detection confidence | 0.5 |
| Deduplication X tolerance | 2.5 mm |
| Deduplication Y tolerance | 0.9 mm |
| Gerber X matching tolerance | 1.1 mm |
| Gerber Y matching tolerance | 1.1 mm |

## Project metrics

The following figures are the **internship/CV-reported project results** supplied with this repository and are not independently re-benchmarked by this packaging step:

| Metric | Reported result |
|---|---:|
| Fiducial-detection accuracy | 96% |
| Defect traceability | 94% |
| Overall detection accuracy | 94% |
| Manual baseline | 80% |
| Batch throughput | 15+ PCBs/hr |

## Running the components

The supplied scripts were developed around the original Windows workstation, camera SDK, serial controller, PCB data files, and local output directories. They therefore are **not plug-and-play on a new machine**.

Typical dependency installation:

```bash
pip install -r requirements.txt
```

### Fiducial detector

```bash
python src/fiducial_alignment/fiducial_detector.py
```

This script currently contains an example image path and opens an OpenCV display window.

### Full rotated-board scanner

```bash
python src/fiducial_alignment/pcb_rotated_scan.py
```

This requires the Arena camera SDK, a compatible serial-connected gantry/controller, the expected `.pos` file, and the physical setup.

### YOLO inspection

```bash
python src/inspection/yolo_pcb_detection.py
```

Update the model and scan-image paths before execution.

### Final report

```bash
python src/reporting/final_report.py
```

The reporting script expects detector JSON annotations plus the corresponding Gerber and POS files.

## Hardware/software stack

**Hardware / interfaces**
- Industrial/area-scan camera accessed through Arena SDK
- XY gantry
- Serial motion-controller interface
- PCB under optical inspection

**Software**
- Python
- OpenCV
- NumPy
- Pandas
- PySerial
- Arena SDK / `arena_api`
- Ultralytics YOLO
- Shapely

## Important reproducibility notes

The original source contains machine-specific values such as:

- Windows absolute paths
- camera serial number
- COM port
- camera resolution and calibration values
- gantry travel limits
- hard-coded F1 approach coordinates

These are preserved in the source to maintain fidelity to the supplied internship implementation. For a new deployment, move them into a local configuration layer and validate every motion limit before operating the hardware.

**Do not execute the gantry-control script on hardware without first checking coordinate conventions, travel limits, homing behavior, emergency-stop behavior, and the physical work envelope.**

## Portfolio framing

A concise description suitable for a CV/portfolio:

> **Automated PCB Optical Inspection:** Engineered a 3-fiducial-guided optical inspection pipeline for rotated PCBs, combining multi-point SVD alignment, adaptive fiducial detection, rotation-aware XY scanning, YOLO solder-joint classification, PCB-coordinate mapping, and Gerber-based component association.
