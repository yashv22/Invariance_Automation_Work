# System Overview

## Data flow

```text
POS file
  │
  ├── fiducial coordinates
  └── component coordinates
           │
           ▼
   PCB-relative coordinate frame
           │
           ▼
Camera + Gantry ──► Fiducial detector
           │              │
           │              └── image-space F1/F2/F3 measurements
           │
           ▼
   Multi-point SVD transform
           │
           ▼
   Rotation-aware scan grid
           │
           ├── PNG scan tiles
           └── JSON grid metadata
                         │
                         ▼
                   YOLO inference
                         │
                         ├── class/confidence
                         ├── pixel bbox
                         └── PCB bbox/center
                         │
                         ▼
                    Final report
                         │
                         ├── confidence filtering
                         ├── spatial deduplication
                         └── Gerber matching
```

## Coordinate conventions

The supplied implementation explicitly distinguishes PCB and machine coordinate conventions. PCB coordinates use a Y-up convention while machine coordinates use Y-down in the fiducial transformation logic. The scanner consequently applies Y inversion at the appropriate stages.

The transformation implementation is based on measurements relative to `F1`. The scanner first establishes the actual F1 location and sets a new machine zero there, then records additional fiducial measurements for the multi-point transformation.

## Fiducial detector scoring

The detector computes contour circularity:

```text
circularity = 4πA / P²
```

where `A` is contour area and `P` is contour perimeter.

For black-mask detections, a symmetry metric compares overall ROI variance with variance measured over concentric rings. For adaptive-threshold detections, an inside-vs-outside contrast metric is used.

The unified detector evaluates all routes and selects the candidate with maximum circularity. The live detector additionally averages recent `(x, y, radius)` estimates.

## Scan-grid logic

The supplied scanner uses:

- camera FOV: 25 × 20 mm
- overlap: 25%
- scan speed: 3000 mm/min
- settling delay: 2 s
- zig-zag row traversal
- a rotation angle derived from the calibrated fiducial transform

The grid metadata stores both machine and PCB coordinate representations for each scan tile.

## Inspection coordinate mapping

YOLO detections begin in image pixels. The inference script normalizes bounding-box coordinates, obtains the corresponding scan-grid FOV dimensions, estimates the board rotation from adjacent grid centers, rotates local offsets, and maps them into PCB coordinates.

This makes the final JSON useful beyond visual annotation: detections can be compared with manufacturing-coordinate data.

## Gerber association

The reporting script extracts component pad coordinates from Gerber records marked with component attributes, computes component centers, adjusts them using the `F1` position from the POS file, and compares these coordinates with deduplicated YOLO detections.

