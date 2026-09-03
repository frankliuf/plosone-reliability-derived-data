# Frozen confirmatory extension summary

Sites 13, 6, and 5 were selected before outcomes by the frozen eligible-site rule.
This report is generated directly from `frozen_summary.json` for each site.

## Site-level results

| Site | n | Sentinel | Nested Dice (mean ± SD) | Pearson r (95% CI) | Spearman rho | AUC |
|---:|---:|---:|---:|---:|---:|---:|
| 13 | 35 | 0 | 0.743 ± 0.140 | 0.377 (0.057, 0.668) | 0.386 | 0.643 |
| 6 | 34 | 0 | 0.822 ± 0.097 | 0.478 (0.278, 0.704) | 0.597 | 0.841 |
| 5 | 22 | 0 | 0.802 ± 0.146 | 0.603 (0.313, 0.800) | 0.622 | 0.694 |

## Review-policy endpoints

| Site | Endpoint | TP/FP/FN/TN | Sensitivity (95% CI) | Specificity | PPV | NPV |
|---:|---|---:|---:|---:|---:|---:|
| 13 | lowest_quintile_class_index_dice | 3/4/4/24 | 0.429 (0.099, 0.816) | 0.857 | 0.429 | 0.857 |
| 13 | nested_dice_below_0.60 | 4/3/2/26 | 0.667 (0.223, 0.957) | 0.897 | 0.571 | 0.929 |
| 13 | tc_dice_below_0.60 | 1/6/0/28 | 1.000 (0.025, 1.000) | 0.824 | 0.143 | 1.000 |
| 13 | et_dice_below_0.60 | 5/2/15/13 | 0.250 (0.087, 0.491) | 0.867 | 0.714 | 0.464 |
| 13 | fn_volume_at_least_5ml | 7/0/18/10 | 0.280 (0.121, 0.494) | 1.000 | 1.000 | 0.357 |
| 6 | lowest_quintile_class_index_dice | 4/3/3/24 | 0.571 (0.184, 0.901) | 0.889 | 0.571 | 0.889 |
| 6 | nested_dice_below_0.60 | 0/7/0/27 | NA (NA, NA) | 0.794 | 0.000 | 1.000 |
| 6 | tc_dice_below_0.60 | 1/6/0/27 | 1.000 (0.025, 1.000) | 0.818 | 0.143 | 1.000 |
| 6 | et_dice_below_0.60 | 3/4/5/22 | 0.375 (0.085, 0.755) | 0.846 | 0.429 | 0.815 |
| 6 | fn_volume_at_least_5ml | 4/3/12/15 | 0.250 (0.073, 0.524) | 0.833 | 0.571 | 0.556 |
| 5 | lowest_quintile_class_index_dice | 1/4/4/13 | 0.200 (0.005, 0.716) | 0.765 | 0.200 | 0.765 |
| 5 | nested_dice_below_0.60 | 1/4/3/14 | 0.250 (0.006, 0.806) | 0.778 | 0.200 | 0.824 |
| 5 | tc_dice_below_0.60 | 0/5/0/17 | NA (NA, NA) | 0.773 | 0.000 | 1.000 |
| 5 | et_dice_below_0.60 | 1/4/4/13 | 0.200 (0.005, 0.716) | 0.765 | 0.200 | 0.765 |
| 5 | fn_volume_at_least_5ml | 4/1/10/7 | 0.286 (0.084, 0.581) | 0.875 | 0.800 | 0.412 |
