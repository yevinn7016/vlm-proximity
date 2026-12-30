#!/usr/bin/env python3
"""Machine Tending dataset runner with the common V19 balancing/QC pipeline."""
import runpy
import sys

defaults = {
    "--worker": "tests/nvidia_examples/tutorial_19_machine_tending_integrated_qc.py",
    "--source-root": "outputs/nvidia_machine_tending/dataset",
    "--expected-process": "machine_tending",
    "--output": "outputs/nvidia_machine_tending/v1_pilot",
    # CNC front faces world -Y. Negative azimuth places the camera in the
    # worker aisle looking through the front opening instead of at the rear.
    "--camera-azimuth-range-deg": ["-70.0", "-40.0"],
    # Pull back enough to keep animated feet and head inside the 16 px QC
    # margin even at the closest/highest randomized camera view.
    "--camera-distance-range-m": ["4.4", "5.2"],
    "--camera-target-x-range": ["0.50", "0.80"],
    "--camera-target-y-range": ["-0.10", "0.12"],
    # A lower look target shifts the worker upward in the image and prevents
    # feet from being clipped at the bottom edge.
    "--camera-target-z-range": ["0.90", "1.08"],
    # Include front and side/rear service aisles.  Side anchors allow the CNC
    # enclosure/door to create measurable, natural Human occlusion.
    "--human-x-range": ["-0.75", "1.90"],
    "--human-y-range": ["-1.80", "0.85"],
    "--obstacle-count-range": ["0", "2"],
    # Bounded Machine Tending-only retries.  Final QC thresholds are unchanged.
    "--machine-obstacle-resample-attempts": "4",
    "--machine-reference-render-attempts": "3",
    "--machine-semantic-repair-attempts": "2",
    "--machine-human-position-resample-attempts": "12",
    "--machine-camera-resample-attempts": "6",
    "--machine-cell-failure-streak-limit": "4",
    "--machine-cell-cooldown-runs": "12",
}
present = {arg for arg in sys.argv[1:] if arg.startswith("--")}
for option, value in defaults.items():
    if option not in present:
        sys.argv.append(option)
        sys.argv.extend(value if isinstance(value, list) else [value])
runpy.run_path("run_v19_dataset.py", run_name="__main__")
