# Replay the manuscript's synthetic experiments

`scripts/` contains the generators and audit scripts recovered from
`EDR_Computer_Networks.zip`. `reference-records.zip` contains the archived
synthetic traces and results, including the corrected multiscale comparator run.
`provenance.json` records the source archive hash and the expected script and CSV
hashes. Script and CSV bytes were checked against the source package's manifest.

From the repository root, using the installed core dependencies:

```bash
python reproduction/replay.py --output-dir runs/manuscript_replay
```

The replay executes the archived programs in a new directory and compares every
regenerated CSV to the corresponding reference hash. Each program's output and
the comparison report remain in that directory. The archived programs can also
produce their own table fragments in the replay directory. The reference ZIP
provides the historical summaries as well as the CSVs.

| Result | CSV in the replay output |
| --- | --- |
| Table IV | `simulation/matching_metrics.csv`, `simulation/associations.csv` |
| Fig. 5 | `iteration_data/query_ledger.csv` |
| Fig. 6 | `corrected_data/<run>/scorer_metrics.csv`, pooled rows with `Trigram LM matched multiscale` for the trigram column and `q1_rate` for top-1 retrieval |
| Table V | `certification_data/metrics.csv`, pooled rows |
| Table VI | `advanced_data/logic_models.csv`, aggregate F1 and acceptance by setting and budget |

The Table VI archive models response drift by reversing the observed binary
signature while preserving the latent labels. The current
`shieldbreaker simulate adaptation` implementation uses the same experiment
draws with synthetic API token sequences. Swapping the two response symbols
produces the same inversion under the original decoder. The token-level run
recreates the published mean F1 and acceptance count for all 20 Table VI cells.
