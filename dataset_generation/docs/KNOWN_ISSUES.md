# Known issues in the preserved original code

No issue below was fixed in this archive. This is source preservation, not a
new dataset-generation version or a newly validated release.

## Recovery

The original recovery validator is shorter than the common Runner validator.
Missing or weaker checks include expected Human USD identity/membership,
finite visual scale XYZ and ground correction, material variant, visual yaw,
some placement-stage/status/distance checks, camera-vector finite values and
azimuth/elevation/distance finite values, domain-enabled/obstacle configuration
checks, cutting implementation flag, and full reproduction equivalence for
Human USD, animation, camera, lighting, background and effective obstacles.

The previously recovered 10 images are not rejected by this document; however,
the recovery code alone does not prove exact Runner-equivalent acceptance.
The additional dataset audit started during preparation was cancelled before
completion. No new all-500 or recovered-10 validation conclusion is claimed.

## Merge

The original merge tool does not explicitly block promotion when the returned
integrity issue_count exceeds zero. Final metadata paths are changed after
promotion, without a complete final-state revalidation in the same operation.
Input/group ordering should be fixed explicitly for deterministic splitting.
The historical completed dataset also received a subsequent path audit; not all
of that report-update procedure is represented by this original script alone.
Output-exists guards exist, but they do not replace the missing integrity gate.

## Portability and provenance

Hard-coded relative dataset locations, CWD-dependent runpy, venv Python and
extension-cache Worker USD locations remain unchanged. TCP calibration config
is marked provisional. Production GT in the Worker and the independent
data_tools/distances.py test API are different implementations.
Do not interpret config hash round-trip as pixel-identical replay validation.
