# Preserved QC criteria

- Danger: distance <0.5 m; Caution: 0.5 m <= distance <1 m; Safe: >=1 m.
- Skinned audit must be measured; Proxy–Skinned error <=5 cm and labels agree.
- Independent GT audit and collision checks must pass.
- Robot–obstacle and CNC–robot clearance >=2 cm where applicable.
- Human workbench/obstacle checks and process-stage checks must pass.
- RGB, segmentation and GT must share verified frame/timestamp evidence.
- Pixel alignment, framing and visibility state restoration must pass.
- Required masks must exist, match resolution and be binary; visibility counts
  must agree with isolated references.

The original recovery and merge checks are not fully equivalent to the common
Runner; see KNOWN_ISSUES. No criteria were changed in archive preparation.
Saved QC records are evidence of recorded execution, not a new simulation audit.
