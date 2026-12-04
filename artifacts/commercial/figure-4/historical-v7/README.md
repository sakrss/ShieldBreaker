# Final Heatmap v7 Reproducible Bundle

This directory contains the code and input data used to reproduce the final three heatmaps in:

`split_combined_v7_font12_sample_index_bottom_up`

## Final Figure Settings

- Figure size: `5.5 x 4.5`
- Time range: `-20s` to `20s`
- Font family: `Times New Roman`
- Global font size: `12`
- Y-axis label: `Sample index`
- Y-axis ordering: bottom-up (`1, 5, 10, 15, 16`)
- No dashed grid lines
- No vertical dotted attack-end line
- Common color scale across the three EDR heatmaps

## Files

- `plot_final_heatmaps_v7.py`
- `data/elastic_event_nll_p99.5_bin1_m30_p30_matrix.csv`
- `data/falcon_event_nll_p99.5_bin1_m30_p30_matrix.csv`
- `data/kaspersky_event_nll_p99.5_bin1_m30_p30_matrix.csv`

## Reproduction

```bash
python3 plot_final_heatmaps_v7.py
```

Outputs are written to `output/`.
