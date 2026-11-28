# MapNet — Best training run per scene

- Selection criterion: `position_mean_m`
- Number of scenes compared: **4**

## Selected runs

| Scene | Best experiment | Position mean (m) | Position std (m) | Orientation mean (°) | Orientation std (°) | Images |
|---|---|---:|---:|---:|---:|---:|
| v2_0 | bebop_mapnet_wd1e-4 | 0.5575 | 0.2552 | 18.6149 | 31.5135 | 264 |
| v2_2 | bebop_mapnet_wd1e-4_2000 | 0.3477 | 0.2267 | 8.3944 | 15.1640 | 508 |
| v2_3 | bebop_mapnet_500 | 0.3322 | 0.2260 | 10.9258 | 23.1161 | 508 |
| v3_1 | bebop_mapnet_baseline | 0.3773 | 0.1802 | 12.8874 | 22.3480 | 1553 |

## Interpretation

- Each scene contributes its best evaluated training run.
- The default selection criterion is the lowest mean position error.
- Standard deviation describes the dispersion of per-image errors.
- Position errors are expressed in meters.
- Orientation errors are expressed in degrees.
- The error distributions are calculated from per-image evaluation CSV files.
- The scenes have different validation datasets; results are not a direct image-by-image comparison.
- Error bars in the comparison plots represent standard deviation, not confidence intervals.
