# Commercial EDR figures and supporting records

This collection accompanies Figures 2–4 and Table II of *ShieldBreaker: Differential Analysis of Black-Box EDR Runtime Behaviors*. The table identifies the manuscript artwork, the historical plotting inputs and the extent to which those inputs support each published result.

| Result | Available material | What can be checked |
|---|---|---|
| Figure 2, trace-level p99.5 | [Three Overleaf panels](figure-2/overleaf/) and an [earlier Top-10 study](figure-2/historical-top10/) | The Overleaf panels show all nine published medians. The historical CSVs use a different statistic. Recomputing the submitted distributions requires the final p99.5 score per trace, product and condition. |
| Figure 3, one-second bins around behavior end | [Submitted panel](figure-3/submitted-panel.png), [Overleaf figure](figure-3/overleaf/three_edr_event_p995.pdf), [three historical CSVs](figure-3/historical-v10/data/) and [v10 plotting script](figure-3/historical-v10/plot_curves.py) | The historical median, Q1 and Q3 match the submitted curves at all 61 bins for Elastic and Falcon, and at 59 of 61 bins for Kaspersky. The final Kaspersky values and Falcon threshold calibration need their source records. |
| Figure 4, aligned heatmaps | [Three Overleaf panels](figure-4/overleaf/) and the [earlier v7 plotting bundle](figure-4/historical-v7/) | The three Overleaf heatmap images match the embedded images on page 7 pixel for pixel. The final score matrices and sample selection for the reported 2,000 training samples per product remain unavailable. |
| Table II, alert and anomaly status for paired variants | [Counts reported in the manuscript](table-II/manuscript_contingency_counts.csv) and [historical case summary](table-II/three_edr_variant_anomaly_disappearance_standard.csv) | The expected alert field reproduces the published no-alert totals and intersections. Verifying the alert–anomaly contingency requires the observed alert and anomaly decisions for each case and product. |

## Figure 2

The median labels in the submitted panels, in baseline, benign, malware order, are 3.54, 4.11 and 5.94 for Falcon, 6.55, 7.76 and 9.26 for Kaspersky, and 3.28, 4.49 and 6.17 for Elastic. The earlier boxplots average the ten largest window-level maxima of event NLL within each trace. For example, the Falcon medians under that definition are 9.05, 9.62 and 11.45. Each historical CSV retains the condition and score used by the plotting script. The source filenames and trace identifiers have been omitted.

## Figure 3

The submitted panel comes from page 6 of the manuscript. The Overleaf PDF preserves an earlier axis label. The comparison below uses the vector curves in the submitted PDF, calibrated against the five horizontal score ticks. The absolute comparison tolerance is 0.005 score units.

| Kaspersky time bin | Historical CSV median | Submitted median read from the curve |
|---|---:|---:|
| −30 s | 9.0104 | ≈7.4104 |
| −26 s | 9.4146 | ≈7.8146 |

Q1 and Q3 in the submitted panel are also about 1.60 lower than the archived values in these two bins. The Figure 3 script redraws the Falcon threshold at 5.52, the value labeled in the submitted panel. The historical exports in `plots/` used 4.924742305279. The final calibration record and the source of the two revised Kaspersky bins remain unavailable.

## Figure 4

Each v7 CSV has 16 rows and 61 one-second bins from −30 s to +30 s. The script plots −20 s to +20 s with a shared color scale. The manuscript panels use product-specific scales. The historical CSVs preserve row order and scores, with local sample identifiers replaced by row labels.

## Table II

Each of the three products has 16 case records. Grouping rows where `variant_alert_expected` equals `no` gives 14 for Falcon, 6 for Kaspersky and 4 for Elastic. Matching the case indices across products yields 5 for Falcon/Kaspersky, 3 for Falcon/Elastic and 0 for Kaspersky/Elastic, with no three-way intersection. The `var_anomaly_disappeared` field records a historical disappearance criterion. The observed alerts and the exact anomaly criterion used for Table II still need to be linked to these case indices.

[Manuscript contingency counts](table-II/manuscript_contingency_counts.csv) transcribes the four joint counts per product from Section V-E and Table II (pages 6–7). For Kaspersky the manuscript reports six variants with no alert, two with no anomaly and four with an anomaly. It gives no case IDs for these four observations. The case CSV reserves `table_ii_observed_alert` and `table_ii_anomaly_present` for the final decisions (`yes` or `no`); a blank means the decision has not been verified for that product and case. Use `edr` and the shared `row` as the lookup key.

## Historical plots

The [May 2026 plotting-session excerpts](plotting-session-excerpts/) preserve nine Top-10 boxplot records, 21 one-second summary records and nine heatmap rows. Each excerpt links to the corresponding historical input and explains its relationship to the submitted figure.

The historical scripts use Matplotlib and NumPy. Input and output paths in the Figure 2 and Figure 3 script copies are relative to their respective folders. The Figure 4 script uses the directory layout from the v7 bundle. Historical plot exports are included alongside the inputs. The Figure 2 and Figure 3 scripts write new plots to `redrawn/`. The v7 script writes to its existing `output/` directory.

## Other commercial results

The [Table I workbook](../../examples/table-i/) contains synthetic examples of the candidate inventory and held-out matches. Recomputing Table I requires the historical records for the proposed and random methods. The [repository README](../../README.md#commercial-evidence-and-audit) identifies the original RQ2 prompt and describes the 50-case evidence needed to review the human ratings. The original timing and peak-memory measurements for Table III also remain unavailable here.
