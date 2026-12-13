# Archived H200 evidence

The archive covers one stock-versus-candidate reference sweep and two separate cold commands at `4096x1`. The [Golden Solution](../../GOLDEN_SOLUTION.md#replay-the-archived-report) gives the measured revisions, reproduction steps and offline replay commands.

| Path | Contents |
| --- | --- |
| [report.txt](report.txt) | Stock report and its manifest `result:` block |
| [reference/result.json](reference/result.json) | Stock result used to regenerate the report |
| [reference/](reference/) | All 87 launches, including 25 stock fit probes, two warm-ups and 60 scheduled repeats. Each has a clock and log. All 74 completed launches have recordings. The remaining 13 logs show OOM, including all six 32k repeats. |
| [data/](data/) | The six stock SHA-256 sidecars. The public dataset is pinned in the guide, and canonical training rows are rebuilt from it. |
| [run.txt](run.txt), [status.json](status.json), [device-check.txt](device-check.txt) | Sweep transcript, runtime and exit summary, and four device regression checks |
| [cold.json](cold.json), [cold-base.txt](cold-base.txt), [cold-head.txt](cold-head.txt) | Cold clocks and both `REFERENCE_RESULT` records. Separate trainer logs are [base](cold-base-launch.log) and [candidate](cold-head-launch.log). |
| [SHA256SUMS](SHA256SUMS) | Checksums for all 264 archived benchmark files in this directory |

The temporary guest path prefix was replaced by `/tmp/[run-root]` in 89 launch logs, three console transcripts and the launch directory fields of `reference/result.json`. All 87 launch clocks, all 74 training recordings, the six data hashes and the stock report retain their original bytes. The modified directory fields are provenance strings. Find each launch by its point and side in `reference/`.

The raw capture, account and service identifiers, and private receipts are outside this archive. Stock report replay uses the retained result. Verifying the original capture or running the training commands again requires its own inputs and access.
