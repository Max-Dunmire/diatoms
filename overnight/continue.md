**Phase 2 completed and verified.** The best recipe achieved 62.67% validation macro F1 across three seeds, improving over the matched reference by 17.58 percentage points.

| Grouped validation | Macro F1 | Top 3 |
|---|---:|---:|
| ResNet-18 reference | 28.95% | 82.31% |
| Frozen DINOv2, five neighbors | 32.46% | 79.65% |

The free T4 disconnected during P3-06. Its first epoch is exported and verified. Repeated replacement requests failed.

Independent work advanced through Phase 8, including calibration, error analysis, feature extraction, and an [offline preview](data/preview-p300.html). All 16 tests passed.

**Next:** Resume P3-06 at epoch 2 when a free T4 becomes available.

[Status and remaining work](overnight/STATUS.md) · [Resume instructions](RESUME.md) · [Experiment results](reports/comparison.md)

The overall plan remains incomplete. No completion marker was created.