#!/usr/bin/env python3
"""Palletizing dataset runner with common balancing and strict QC gates."""
import runpy
import sys

defaults = {
    "--worker": "tests/nvidia_examples/tutorial_20_palletizing_integrated_qc.py",
    "--source-root": "outputs/nvidia_palletizing/dataset",
    "--expected-process": "palletizing",
    "--output": "outputs/nvidia_palletizing/v1_smoke",
    "--camera-azimuth-range-deg": ["30.0", "58.0"],
    "--camera-elevation-range-deg": ["18.0", "30.0"],
    "--camera-distance-range-m": ["4.6", "5.6"],
    "--camera-target-x-range": ["0.45", "0.78"],
    "--camera-target-y-range": ["-0.20", "0.20"],
    "--camera-target-z-range": ["0.85", "1.25"],
    "--human-x-range": ["-0.75", "1.85"],
    "--human-y-range": ["-1.55", "0.95"],
    "--obstacle-count-range": ["0", "2"],
    "--light-intensity-range": ["350.0", "900.0"],
}
present = {arg for arg in sys.argv[1:] if arg.startswith("--")}
for option, value in defaults.items():
    if option not in present:
        sys.argv.append(option)
        sys.argv.extend(value if isinstance(value, list) else [value])
runpy.run_path("run_v19_dataset.py", run_name="__main__")
