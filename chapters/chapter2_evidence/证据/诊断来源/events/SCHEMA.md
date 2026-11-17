# events.parquet

One row per (log line, event type, cell). Built by `scripts/build_event_table.py`
from the unique `pressure_supply/iterations.jsonl` files listed in `survey/inventory.csv`.

| column | meaning |
|---|---|
| file_id | row index into `log_files.csv` |
| line_no | 1-based line in that log file |
| event_type | `infeasible` (infeasible_storage_ids), `new_negative` (new_negative_ids), `release` (release_ids), `cycle` (limited_ids on a line reporting an active-set cycle) |
| cell_id | PyFrac element id on the run's mesh |
| case_depth_m | perforation depth from the run config (`injection_depth_m`) |
| kernel_fingerprint | code fingerprint of the run directory (see `kernels/lineage.json`) |
| call, iteration | `PressureSupply.solve` call counter and active-set iteration |
| old_time_s | solver time of the accepted parent state |
| dt_s | attempted time step |
| accepted_EHL_return | logged value; null when the line did not record it |
| min_fluid_pressure_pa | minimum fluid pressure over the crack at that iteration |
| n_limited | size of the pressure-limited set at that iteration |
| x_m, depth_m | cell centre; depth = depth_reference_m - y |
| cell_in_mesh | false if the id exceeds nx*ny or the mesh could not be resolved |
| parent_npz | accepted full state at old_time_s, empty if not saved |
| parent_match | `exact`, `within_1e-9`, `unmatched`, `no_parent_index`, `no_time` |

The same failure is usually logged on several iterations of one call, so rows are not
independent events. Aggregate to (file_id, old_time_s) or to the case before testing.
