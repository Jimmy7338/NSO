# TARE sampler sensitivity on the registered four-floor comparison

Five assigned sampler seeds per floor. Same frozen start, observations, shared executor, return rule, and 192-action budget.
The original unknown-seed TARE and fixed NSO comparators are retained separately. Each floor is the unit of comparison.

| Floor | Checkpoint | Measurements / 5 | C mean | Surface P mean | Surface R mean | F1 mean | J mean | J sample SD | J range | Matched NSO J difference (pp) | Actual returns | A95 reached |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| ind26_vertical_spine | paid_96 | 5/5 | 94.31% | 99.52% | 60.60% | 75.26% | 71.09% | 8.99% | 56.43%–78.42% | -0.75 | 5/5 | 4/5 |
| ind26_vertical_spine | terminal | 5/5 | 98.02% | 99.77% | 73.48% | 84.31% | 82.76% | 8.62% | 71.78%–90.68% | +7.60 | 5/5 | 4/5 |
| ind26_vertical_spine | return | 5/5 | 98.02% | 99.77% | 73.48% | 84.31% | 82.76% | 8.62% | 71.78%–90.68% | +7.60 | 5/5 | 4/5 |
| ind26_bent_corridor | paid_96 | 5/5 | 79.20% | 99.83% | 58.56% | 73.80% | 58.48% | 2.89% | 54.38%–61.99% | +9.40 | 5/5 | 0/5 |
| ind26_bent_corridor | terminal | 5/5 | 89.75% | 99.91% | 74.78% | 85.53% | 76.75% | 1.12% | 75.27%–78.24% | +2.31 | 5/5 | 0/5 |
| ind26_bent_corridor | return | 5/5 | 89.75% | 99.91% | 74.78% | 85.53% | 76.75% | 1.12% | 75.27%–78.24% | +2.31 | 5/5 | 0/5 |
| ind26_offset_ring | paid_96 | 5/5 | 88.67% | 99.67% | 72.98% | 84.22% | 74.71% | 3.71% | 71.31%–80.23% | +7.15 | 5/5 | 4/5 |
| ind26_offset_ring | terminal | 5/5 | 98.59% | 99.81% | 91.04% | 95.18% | 93.90% | 5.41% | 84.25%–96.88% | +4.85 | 5/5 | 4/5 |
| ind26_offset_ring | return | 5/5 | 98.59% | 99.81% | 91.04% | 95.18% | 93.90% | 5.41% | 84.25%–96.88% | +4.85 | 5/5 | 4/5 |
| ind26_double_loop | paid_96 | 5/5 | 60.15% | 99.63% | 56.20% | 71.85% | 43.23% | 1.29% | 42.14%–45.25% | +28.03 | 5/5 | 0/5 |
| ind26_double_loop | terminal | 5/5 | 64.80% | 99.62% | 60.51% | 75.21% | 48.91% | 7.07% | 43.03%–59.63% | +47.70 | 5/5 | 0/5 |
| ind26_double_loop | return | 5/5 | 64.80% | 99.62% | 60.51% | 75.21% | 48.91% | 7.07% | 43.03%–59.63% | +47.70 | 5/5 | 0/5 |

Original single-run floor-equal NSO–TARE difference in p96 J was +6.19 percentage points.
The repeated sample gives +10.96 percentage points across 4/4 represented floors and 20/20 valid same-floor exact-clock comparisons.
Return measurements require departure and an exact terminal anchor pose. Return clocks may differ. Terminal observations and early stops remain in the tables.
Complete 4-floor seed blocks: 5/5.
Missing checkpoints carry no imputed values. Each reported SD is a descriptive sample SD among the available seeds on that floor.

[Per-run results](episodes.csv) · [Paired measurements](pairs.csv) · [All failures and missing outcomes](failures.csv) · [Artifact index](log_index.csv) · [Equal-floor seed blocks](seed_blocks.csv)
