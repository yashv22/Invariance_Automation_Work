# Hardware Configuration Notes

The source scripts contain the original workstation-specific configuration. Important values include:

- Arena camera serial identifier
- serial port (`COM6` in the supplied scanner)
- 115200 baud serial communication
- camera resolution of 640 × 480
- 25.6 px/mm X calibration
- 24 px/mm Y calibration
- 25 × 20 mm camera FOV
- ±350 mm X/Y software movement limits
- F1 approach position used by the original setup

Before adapting this project:

1. Replace absolute Windows paths with local configuration.
2. Verify camera calibration experimentally.
3. Verify PCB and machine axis conventions.
4. Verify gantry travel limits against the physical machine.
5. Test G-code with motors disabled or in a safe simulation mode first.
6. Validate emergency-stop behavior.
7. Confirm the POS/Gerber coordinate origin and units.

The model file is included as the supplied `my_model.pt`.
