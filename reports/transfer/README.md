# Does staged pretraining help diatom identification?

**Direct fine-tuning from ImageNet performed best in this small pilot.** It reached 27.22% macro F1 and 80.86% top-three accuracy. Adding both microscopy and diatom pretraining reduced macro F1 by 3.46 percentage points. We will keep the ImageNet control for scaling and defer larger repeats of these particular SimCLR paths.

Each row uses the same 96 px ResNet-18, the same 4,137 labeled crops and the same 10,755 grouped validation crops from 48 parent images. There are 101 classes. The frozen probe trains a linear classifier while holding the encoder fixed. The other columns measure the best validation checkpoint after supervised fine-tuning of the whole encoder. The [full-label ConvNeXt results](../baselines/README.md) come from a separate experiment.

| Path before supervised fine-tuning | Frozen macro F1 | Tuned macro F1 | Top one | Top three | Rare top three |
|---|---:|---:|---:|---:|---:|
| A · Random initialization | 4.62% | 9.79% | 42.66% | 63.72% | 4.33% |
| B · ImageNet | 15.04% | **27.22%** | **60.92%** | **80.86%** | **34.46%** |
| C · ImageNet → microscopy | 9.74% | 26.69% | 60.27% | 79.40% | 31.57% |
| D · ImageNet → diatoms | 13.36% | 24.51% | 59.63% | 79.05% | 28.69% |
| E · ImageNet → microscopy → diatoms | 10.70% | 23.77% | 58.99% | 79.43% | 28.69% |
| F · Random initialization → diatoms | 5.84% | 8.82% | 40.13% | 61.97% | 4.81% |

![Frozen and fine-tuned ResNet-18 macro F1 across the six paths](transfer.png)

## What the comparisons tell us

All differences below are percentage points of macro F1 after supervised fine-tuning. Intervals resample whole validation parents in pairs 5,000 times. They describe variation across validation sources conditional on the selected checkpoints. The pilot used one training seed. Small differences need replication.

| Comparison | Difference | 95% interval | Interpretation |
|---|---:|---:|---|
| B − A | +17.43 | +15.68 to +19.97 | ImageNet initialization gave the largest observed gain. |
| C − B | −0.53 | −1.93 to +0.52 | This microscopy source gave no clear improvement. |
| D − B | −2.72 | −4.22 to −1.31 | Continuing with diatom SimCLR reduced performance. |
| E − D | −0.74 | −2.33 to +0.67 | Spending half the same budget on microscopy yielded no clear benefit. |
| E − B | −3.46 | −5.24 to −1.92 | The proposed full sequence trailed direct transfer. |
| F − A | −0.97 | −1.56 to −0.31 | Without ImageNet the diatom stage also failed to improve fine-tuning. |
| D − F | +15.69 | +13.92 to +17.95 | ImageNet retained considerable value after identical diatom SSL. |

**How long to adapt.** The halfway D checkpoint scored 25.64%. Six more epochs reduced macro F1 by 1.13 points (−2.02 to −0.42). The data offer no reason to lengthen this run. The final F probe improved over random features by 1.22 points, yet supervised fine-tuning ended below A. Probe accuracy alone would have been misleading.

**What might explain the result.** C reduced effective rank from 57.5 to 21.1 and nearest-neighbor accuracy from 35.37% to 24.05%. D retained rank 51.1 but reached only 31.89% nearest-neighbor accuracy. The features still varied. The [input audit](inputs.json) estimates roughly 19 same-species examples among 255 other crops per diatom batch. SimCLR treats those images as negatives. This is one possible source of difficulty that this experiment cannot isolate.

**Where the evidence stops.** The microscopy stage used 1,393 transmitted-light animal crops from 99 fields in BBBC010. C reuses each crop about 356 times on average. This limited, low-magnification sample leaves the broader cell-microscopy hypothesis open. The [source review](microscopy.md) explains why we deferred the pooled CytoImageNet collection. No class labels entered SSL. B reused the archived RTX A5000 control with an older PyTorch version. Other paths used free Colab T4s. We have no independent microscope results, and grouped test and reserved unknowns remain sealed.

## Compute and reproducibility

C, D, E and F each scheduled 1,944 SimCLR updates over 496,224 draws or 992,448 augmented views, with 289–308 seconds of recorded T4 epoch time per complete path. C and E share the first six epochs, including one skipped AMP update. D and F skipped none. Each fine-tune scheduled 204 updates. F completed 12 epochs and selected epoch 12, with two skipped updates. The final model and optimizer were exported, hash-checked and reloaded. The interrupted overnight pretraining state was reused without duplicating SSL.

[Protocol](protocol.md) · [All scores and feature diagnostics](scores.csv) · [Paired intervals](paired.csv) · [Compute, skips and checkpoint hashes](compute.csv) · [Export receipts](exports.jsonl) · [MAE compatibility review](mae.md)
