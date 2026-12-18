# Small-model results · grouped validation

[Protocol](protocol.md) · [Scores](scores.csv) · [Paired changes](paired.csv) · [Per-species changes](species.csv) · [Learning curves](history.csv) · [Seed summary](seeds.csv)

All model selection uses 10,755 validation crops from 48 grouped parents. The same validation data inform multiple choices. These numbers are development estimates. The grouped test and D25 final reserve remain sealed.

## B1 · When does adding frozen DINOv2 help?

**Keep the standalone 224 px ConvNeXt as the reference.** Adding the three frozen DINOv2 MLP heads helped at 96 px. At 224 px it recovered only three additional top-three hits overall on net, lost 26 rare-species hits and more than doubled median inference time. The paired 95% interval for the change in macro F1 was −3.17 to +0.13 percentage points. The top-three interval was −0.28 to +0.33 points. Both include zero.

| CPU model | Macro F1 | Top three | Rare hits / 624 | Mean list length | Visible | Short lists on unknowns / 396 | Median ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 96 px | 52.25% | 93.64% | 445 | 3.77 | 96.32% | 96 | 23 |
| 96 px + DINO | 54.60% | 94.42% | 424 | 3.71 | 97.02% | 91 | 108 |
| 160 px | 55.75% | 94.67% | 453 | 3.79 | 97.08% | 86 | 44 |
| 160 px + DINO | 55.23% | 94.91% | 426 | 3.73 | 97.26% | 88 | 128 |
| 224 px | 58.08% | 95.11% | 473 | 3.76 | 97.28% | 93 | 75 |
| 224 px + DINO | 56.73% | 95.14% | 447 | 3.72 | 97.47% | 95 | 159 |

Visible means the correct species appeared in the displayed three or five candidates. The 224 px single model reached 86.38% visible coverage on rare species. The blend reached 85.90%. Unsupported crops always get incorrect names, even when the list expands. The display rule is unsuitable as a species rejection rule. Keep human review mandatory.

The second encoder and heads increase parameter memory from 106.4 to 192.0 MiB. Peak process memory at 224 px was about 903 MiB in both cases, including imports and checkpoint loading. The same-host timing excludes retrieval. [Detailed CPU metrics](blends.csv) · [Timing and memory](latency.csv)

## B2 · Supervised transformer results

GPU mixed precision can change close calls relative to CPU FP32. The GPU reference used throughout B2–B4 is 58.02% macro F1 and 95.08% top-three.

Moving pretrained DeiT-Small from 96 to 224 px increased macro F1 from 46.10% to 56.15%, a gain of 10.05 percentage points (paired 95% interval +8.05 to +13.13). Top-three rose from 90.80% to 94.30%. The larger input helped DeiT considerably, but at 224 px it trailed ConvNeXt by 1.87 points in macro F1 (−3.40 to −0.14) and 0.78 in top-three (−1.24 to −0.37). These comparisons use seed 42. The historical scratch run with accidental pretrained initialization is excluded. Its corrected replacement remains in the scores table.

| Model at 224 px | Best epoch | Macro F1 | Top one | Top three | Rare top three | Common top three | Rare Sellaphora misses / 149 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ConvNeXt-Tiny | 11 | 58.02% | 79.89% | 95.08% | 75.48% | 97.10% | 45 |
| DeiT-Small | 12 | 56.15% | 79.15% | 94.30% | 74.36% | 96.66% | 53 |
| DINOv2 frozen | 10 | 43.82% | 70.78% | 88.59% | 47.12% | 93.73% | 118 |
| DINOv2 last two blocks | 12 | 51.58% | 76.59% | 93.26% | 63.14% | 96.82% | 86 |
| DINOv2 full | 11 | 57.27% | 79.44% | 94.54% | 70.99% | 97.39% | 60 |

**Updating the encoder mattered.** Compared with frozen DINOv2 under the same schedule, the last two blocks added 7.76 macro F1 points (+6.03 to +9.83) and full tuning added 13.45 (+11.45 to +15.93). Full tuning exceeded partial tuning by 5.69 points (+4.05 to +7.55). The original cached linear probe scored 41.39% at seed 42. The matched frozen run is the more informative comparison for update depth.

Full tuning used 9.29 GiB peak GPU memory and 694 seconds of epoch time. The difference from ConvNeXt in macro F1 was −0.75 points (−3.21 to +0.72). Top-three was lower by 0.54 points (−1.05 to −0.04). It found more common specimens and fewer rare ones. Full tuning fit comfortably on the A40, so the planned memory-contingent LoRA experiment is deferred. The single-seed comparison cannot resolve training variability.

## B3 · Single changes to ConvNeXt, seed 42

| Change | Macro F1 | Top one | Top three | Rare top three | Common top three | Rare Sellaphora misses |
|---|---:|---:|---:|---:|---:|---:|
| Reference CE | 58.02% | 79.89% | 95.08% | 75.48% | 97.10% | 45 |
| Focal loss | 57.75% | 79.84% | 95.34% | 76.44% | 97.75% | 49 |
| Balanced sampling | 56.87% | 73.94% | 93.78% | 63.78% | 97.01% | 82 |
| Contrast, failed | 0.34% | 20.52% | 30.79% | 0.00% | 39.63% | 149 |

**Focal loss** gained 165 top-three hits and lost 137, including a net gain of six rare hits and 54 common hits. The 95% interval for its top-three gain of 0.26 points was −0.16 to +0.70. It raised rare top-one from 41.19% to 43.27% while losing four top-three hits in the targeted Sellaphora subset. It merits replication.

**Balanced sampling** lost 140 net top-three hits, including 73 rare hits. The overall change was −1.30 points (−1.97 to −0.71). This inverse-frequency sampler with replacement does not merit expansion under this schedule.

**Contrast** predicted the same top class on all 10,755 validation crops. All 12 epochs scored the same macro F1. A fixed-rotation replay on 256 training crops gave standard deviation ratios of 0.900–1.099 against untreated crops, consistent with the intended transform. One failed optimization run does not establish that contrast augmentation is harmful. The independent genus-supervision comparison still needs a reviewed label mapping.

## B4 · Three-seed comparison, 18 December

Use **B3-Stable-d100v1-s42**, epoch 10, as the supervised primary. Keep **P4-02-d100v1-s42** as the inexpensive 96 px alternative (23 ms vs 75 ms for the 224 px architecture on CPU, measured on the original weights). The private preview stays unchanged. The primary has completed development calibration and unknown screening below. The 96 px ResNet-18 serves a different purpose as the small matched A–F transfer control.

| Recipe | Verified seeds | Macro F1 by seed (%) | Mean top three | Mean rare top three |
|---|---|---|---:|---:|
| CE 0.001 | 42–44 | 58.02, 0.34, 0.34 | 50.76% | 25.16% |
| Focal 0.001 | 42–44 | 57.75, 0.34, 0.34 | 50.84% | 25.48% |
| DINOv2 full | 42–44 | 57.27, 57.45, 57.85 | 94.64% | 72.12% |
| CE 0.0003 | 42–44 | 58.67, 57.90, 58.00 | 95.46% | 79.38% |

The [protocol](protocol.md) covered 16 new 12-epoch runs. The lower-rate ConvNeXt averaged **58.19% macro F1** (sample SD 0.42 percentage points), 80.59% top-one and 95.46% top-three. Full DINOv2 averaged 57.53%, 79.51% and 94.64%, respectively. Rare top-three favored ConvNeXt by 7.26 points. Retain DINOv2 as a strong architecture control. The original learning rate of 0.001 produced single-class predictions on two of three seeds for both losses. The lower rate was chosen after seeing instability, so these comparisons are exploratory.

| Seed | Macro F1 change vs DINOv2, pp (95% interval) | Top-three change, pp (95% interval) |
|---|---:|---:|
| 42 | +1.40 (−0.11 to +3.80) | +0.73 (+0.35 to +1.10) |
| 43 | +0.44 (−0.82 to +3.36) | +1.08 (+0.55 to +1.71) |
| 44 | +0.15 (−2.04 to +3.01) | +0.64 (+0.24 to +1.08) |

All three top-three intervals favor ConvNeXt. Each macro F1 interval includes zero. The paired intervals capture source variation for a fixed seed. They omit training variance and repeated model selection. No held-out test labels were consulted.

**Seed 44 replay resolved.** CPU and T4 differed on one fixed-batch logit at (4, 41). The [A40 replay](B3-Stable-d100v1-s44.log) with the original software versions and best-weight digest reproduced all 1,616 scores exactly, including the disputed value. All 16 top-three lists matched. No retraining, changed weights or relaxed tolerances. Keep the original files under data/recovered-1218 with a link from data/baselines/runs. All 16 baseline runs now have verified inventories and fixed-batch replays. [Scores](scores.csv) · [Seed spread](seeds.csv) · [Paired effects](paired.csv)

## P7 · Calibration of the primary

Fresh FP32 CPU replay for B3-Stable seed 42 used the same 224 px preprocessing. Temperature 1.3823 fitted on 2,751 calibration crops reduced grouped validation ECE from 7.93% to 1.50% (15 equal-width bins). Macro F1 reached 58.71%, top-three 95.27% and rare top-three 76.28%. Changes from the original 224 px control were +0.63 macro F1 points (95% −0.79 to +2.01) and +0.16 top-three points (−0.10 to +0.42). Both intervals include zero.

At the median calibration entropy the three-or-five display covered 97.32% of known cases and 86.70% of rare cases, averaging 3.77 labels. **93 of 396 unsupported examples still received short lists**, including 76 of 309 in familiar genera and 17 of 87 in unfamiliar genera. Every unsupported label is wrong. Keep human review mandatory. No device test, preview replacement or decision to accept predictions automatically.

[Calibration, ROC, precision-recall and selective risk](../B3-Stable-d100v1-s42/confidence/curves.png) · [Display metrics](../B3-Stable-d100v1-s42/confidence/display.json) · [Examples for review](../B3-Stable-d100v1-s42/confidence/review_cases.csv)
