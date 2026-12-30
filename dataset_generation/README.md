# Dataset generation research archive

This directory preserves 32 selected source/configuration files byte-for-byte.
No recovery, merge, runner, QC, sampling or split code was fixed for this upload.
See `../docs/SOURCE_MANIFEST.csv` for source SHA-256 and copy verification.

Run scripts from this directory. The source runners use relative paths and
default to `.venv-isaacsim/bin/python`; configure `--python` as appropriate.
Importing the runners or worker entry points can start Isaac Sim and write files.
Do not use broad test discovery across the historical simulation entry points.

## Contents

- `run_v19_dataset.py`: common runner and Pick & Place entry point.
- `run_machine_tending_dataset.py`, `run_palletizing_dataset.py`: process defaults.
- `tests/nvidia_examples/tutorial_18_pick_place_integrated_qc.py`: shared worker.
- `data_tools/`, `utils/`: sampling, recovery, merge and distance helpers.
- `tools/`: split, ID, Crop and reproduction utilities.
- `config/`, `configs/`, `dataset_schema/`: original configuration and schema.
- `history/pre_upload_review/`: unmodified duplicate copies of the two reviewed
  recovery/merge files. These are historical originals, not improved versions.

## Data history

Pick & Place v63 has 1,000 accepted images; recorded attempted seeds are
70000–73552. Machine Tending completed combines 479 base images, 10 recovered
images and 11 final supplement images. Attempted seed ranges were 69000–71437,
72000–72038 (72039 started without a completed record), and 80000–80029.
Seed ranges include rejected attempts, not just accepted images.

Palletizing is experimental. Some one-image smoke runs passed; full 500-image
and complete stage/risk coverage have not been established.

Exact source/config/asset hashes were not recorded for every historical run.
Current code plus a seed does not establish pixel-identical reproduction.

## CPU tests

With compatible dependencies installed, run only these named tests:

```bash
PYTHONPATH=data_tools python -B -m unittest discover -s tests -p test_distances.py
PYTHONPATH=data_tools python -B -m unittest discover -s tests -p test_mesh_geometry.py
PYTHONPATH=data_tools python -B -m unittest discover -s tests -p test_machine_tending_v4.py
```

No generation command is executed by this archive preparation. Before running
recovery/merge, review `docs/KNOWN_ISSUES.md`: these original tools retain known
limitations and can write to configured dataset locations.

Assets, environments, per-image GT JSON, RGB, masks and overlays are not bundled.
