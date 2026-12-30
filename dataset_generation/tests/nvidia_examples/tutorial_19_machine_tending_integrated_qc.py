#!/usr/bin/env python3
"""Machine Tending entry point using the common validated V18/V19 QC worker."""
import os
import runpy
from pathlib import Path

os.environ["ISAAC_DATASET_PROCESS"] = "machine_tending"
worker = Path(__file__).with_name("tutorial_18_pick_place_integrated_qc.py")
runpy.run_path(str(worker), run_name="__main__")
