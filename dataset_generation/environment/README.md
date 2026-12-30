# Observed environment and portability

Recorded server package metadata: Python 3.12.3, Isaac Sim 6.2.0.0,
PyTorch 2.11.0, NumPy 2.3.1, SciPy 1.17.0, Pillow 12.3.0,
python-fcl 0.7.0.11, warp-lang 1.20.0.dev20261108.
These describe the inspected environment, not a verified historical lockfile.

Observed GPU: NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition;
driver 580.95.05; reported VRAM 97,887 MiB.
CUDA toolkit/build version is not established by that driver number.

Install Isaac Sim and its matching Kit extensions using NVIDIA's supported
installation instructions. Plain pip installation of postprocessing libraries
does not supply Isaac Sim, USD, Pink IK, Pinocchio, RTX or Replicator.
No package installation was performed during archive preparation.

Execute from `dataset_generation/`. Existing wrappers use runpy with relative
paths. Worker subprocesses receive a PYTHONPATH containing that working directory.
Machine Tending and Palletizing wrappers set ISAAC_DATASET_PROCESS.

Original defaults refer to `.venv-isaacsim/bin/python`. The Human model manifest
also refers to an exact Replicator extension-cache path. This path must exist
on the target machine or be configured in a separate working copy; the archived
original has intentionally not been edited.

`installed-packages.txt` is an observed inventory, not a portable pip lockfile.
Review `requirements-postprocess.txt` separately from the Isaac environment.
