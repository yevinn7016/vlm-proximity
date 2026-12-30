# External Asset setup

No NVIDIA or Mixamo assets are included.
Install the NVIDIA Isaac Sim asset pack compatible with the inspected version.
The shared Worker resolves the assets root through Isaac Sim storage APIs and
references official UR10 and UR10e/gripper assets and their dependent materials.

The original Human manifest expects the NVIDIA Worker USD in the Replicator
extension cache and nine local Human USD files under assets/humans/.
Animation discovery reads assets/animations/mixamo/ for USD/USDA/USDC files.
Obtain licensed originals through NVIDIA/Adobe channels and preserve their
texture/material references, skeletons, joint prefixes, units and offsets.
Exact asset hashes and historical download versions remain unrecorded.

Project-use permission must not be treated as permission to publish raw assets.
Review the applicable installed-version asset terms before any redistribution.
