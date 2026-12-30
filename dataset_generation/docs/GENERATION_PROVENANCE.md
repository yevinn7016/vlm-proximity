# Historical generation provenance

The archived 32 files are the current server originals at copy time, not proven
source snapshots of every historical dataset run. SHA-256 inventory is supplied
in the upload root docs. Existing research code and datasets were not modified.

| Dataset component | Accepted | Recorded attempted seeds |
|---|---:|---|
| Pick & Place v63 | 1000 | 70000–73552 |
| Machine Tending base | 479 | 69000–71437 |
| Machine Tending recovered | 10 | 72000–72038; 72039 started |
| Machine Tending final supplement | 11 | 80000–80029 |
| Machine Tending completed | 500 | CPU merge of the preceding three components |

Historical sequence: common runner generation; bounded Machine Tending
supplement generation; recovery after runner/worker raw-path mismatch;
remaining quota generation; CPU merge and family-grouped split.
Pick & Place v63 also used Payload-mask recovery and an approved split candidate.

Source/config/asset hashes were not linked to every worker run. The preserved
current scripts do not guarantee the same accepted seeds, splits or RGB bytes.
Palletizing is experimental; single-sample approvals do not establish broad QC
or 500-image dataset validation. Consult KNOWN_ISSUES before executing originals.
