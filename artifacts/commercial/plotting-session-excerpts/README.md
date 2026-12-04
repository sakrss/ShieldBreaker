# Historical plotting-session excerpts

These three CSVs preserve values printed while inspecting the plotting inputs in May 2026. Each row matches one row in the linked historical data on all shared measurement fields. Product names follow the original input directories. Dates below use China Standard Time (UTC+8).

| Excerpt | Source and scope | How to locate a row |
|---|---|---|
| [Figure 2 boxplots](figure-2-top10-excerpt.csv) | May 14–15. Nine samples from the earlier Top-10 analysis, including the total window count and the requested and actual numbers of windows. | Select the product in the [Top-10 data](../figure-2/historical-top10/data/) and use `source_data_row`, counting the first data row as 1. |
| [Figure 3 time curves](figure-3-bin-summary-excerpt.csv) | May 18. Seven one-second bins per product, from −30 to −24 s, with the number of contributing samples and the original summary statistics. | Match the product and `relative_time_bin` in the [61-bin historical summaries](../figure-3/historical-v10/data/). |
| [Figure 4 heatmaps](figure-4-heatmap-excerpt.csv) | May 18. The first three samples per product, each with 61 time columns. Empty cells preserve missing values in the source. | Match the product and its public `sample_id` in the [16-sample matrices](../figure-4/historical-v7/data/). |

## Relation to the manuscript

Figure 2 uses per-trace p99.5 scores. The historical boxplots use the mean of the ten largest window-level maxima, or all available windows when fewer than ten exist.

For Figure 3, the Kaspersky excerpt records medians of 9.010392287 at −30 s and 9.414553974 at −26 s, with six contributing samples at each time. The corresponding manuscript values read from the curve are about 7.41 and 7.81. The May 14 run recorded a Falcon threshold of 4.924742305278782. The manuscript figure labels it 5.52.

For Figure 4, the May 14 output recorded 16 samples and zero skipped samples per product. The May 25 session recorded the transfer of those matrices into the v7 plotting bundle. The manuscript reports 2,000 selected training samples per product. The matrices and selection list for that version remain unavailable.

For Table I, the session search located the six aggregate rows in a manuscript translation. It also located a proposed filename for held-out matches in an experimental plan. The historical candidate inventory and trace-level match decisions needed to recompute those six rows remain unavailable. The [Table I workbook](../../../examples/table-i/) illustrates the fields with synthetic data.
