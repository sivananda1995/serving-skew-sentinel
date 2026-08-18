| skew | cause named | deviating side | features | worst mismatch | decisions changed | AUC gap |
|---|---|---|---:|---:|---:|---:|
| no skew (control) | nothing (correct) | n/a | 0 | 0.0% | 0 (0.00%) | +0.0000 |
| seconds against milliseconds | `unit_mismatch` | serving | 1 | 100.0% | 59 (4.92%) | +0.2577 |
| the training set saw the future | `time_travel_leak` | training | 3 | 88.7% | 21 (1.75%) | +0.0338 |
| the serving window is shorter | `window_mismatch` | serving | 3 | 67.6% | 4 (0.33%) | +0.0013 |
| the serving store is fifteen minutes behind | `stale_features` | serving | 4 | 2.0% | 0 (0.00%) | +0.0000 |
| the fill value is applied on one side only | `default_value_mismatch` | serving | 1 | 9.2% | 3 (0.25%) | +0.0015 |
| a sentinel instead of a missing value | `sentinel_value` | serving | 1 | 9.2% | 106 (8.83%) | +0.0495 |
| the winsorisation is applied on one side only | `transform_missing` | serving | 1 | 8.1% | 41 (3.42%) | +0.0060 |
| two defaults for one failed lookup | `lookup_default_mismatch` | serving | 1 | 1.8% | 0 (0.00%) | +0.0024 |
| rounded crossing a serialisation boundary | `rounding_at_boundary` | serving | 1 | 90.2% | 1 (0.08%) | +0.0001 |
| two feature slots filled in the wrong order | `feature_slot_swap` | serving | 2 | 99.8% | 105 (8.75%) | +0.2296 |
| float32 in the serving runtime | nothing (correct) | n/a | 0 | 0.0% | 0 (0.00%) | +0.0000 |
| the same float32, judged with no tolerance | `precision_loss` | serving | 2 | 98.2% | 0 (0.00%) | +0.0000 |
| a category the vocabulary has never seen | `unseen_category` | n/a | 0 | 0.0% | 0 (0.00%) | +0.0000 |
| the world moved and both paths agree | nothing (correct) | n/a | 0 | 0.0% | 0 (0.00%) | +0.0000 |
| the world moved and the paths disagree | `unit_mismatch` | serving | 1 | 100.0% | 94 (7.83%) | +0.2398 |
