# P5-C · ConvNeXt-Tiny at 96, 160 and 224 pixels

**Carry 224 px into calibration and preview evaluation.** It gave the best macro F1 and top-three accuracy on 10,755 grouped validation crops. The packaged preview still uses the 96 px blend. The final grouped test and final D25 reserve remain sealed.

| Input | Best epoch | Macro F1 | Top one | Top three | Rare top three | CPU median | Peak GPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| 96 px | 11 | 52.25% | 77.26% | 93.64% | 71.15% | 24 ms | 3.84 GiB |
| 160 px | 12 | 55.75% | 79.29% | 94.65% | 72.60% | 43 ms | 9.35 GiB |
| 224 px | 11 | 58.02% | 79.89% | 95.08% | 75.48% | 74 ms | 17.64 GiB |

The extra resolution recovered 323 top-three hits and lost 168 against 96 px, for 155 fewer misses. Across 5,000 paired source resamples, 224 px improved macro F1 by 5.77 percentage points (95% interval +3.37 to +7.79) and top-three by 1.44 points (+0.82 to +2.14). Compared with 160 px, the macro F1 gain was 2.27 points (+0.57 to +3.64). The top-three gain was less certain at 0.43 points (−0.01 to +0.91). These intervals cover variation across validation sources with one training seed.

The 224 px model missed 153 of 624 rare crops, down from 180 at 96 px. On the three rare Sellaphora species, the 96, 160 and 224 px models missed 52, 63 and 45 of 149 respectively. The improvement over 96 px for this small subset remains uncertain. Matching by source and species showed no clear difference in benefit between small and large original crops.

The standalone 224 px scores exceeded the previous 96 px + DINOv2 blend by 3.43 points in macro F1 and 0.66 points in top-three. This secondary comparison mixes GPU and CPU predictions. Next, use the [handoff](../../RESUME.md) to score the 224 px model locally and compare it with its own DINOv2 blend before changing the preview.

![Learning curves and paired changes](comparison.png)

[Protocol and reproduction](protocol.md) · [Scores](scores.csv) · [Paired intervals](paired.csv) · [Subgroups](strata.csv) · [Matched crop sizes](matched_geometry.csv) · [Previous blend comparison](vs_blend.csv) · [160 px CPU blend](blend-160.csv)

## Checkpoint and compute record

Both training runs completed 12 epochs and saved seven verified files each under `data/p5c/runs/`. Each local CPU replay matched the saved top-three order on 16 of 16 fixed crops and passed the logit tolerance. The original control used an RTX A5000. Both new runs used a single A40 in CA-MTL-1 with the Runpod PyTorch 2.8.0 template image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`. CPU timing used two threads on the same host and excludes reference lookup.

The A40 Pod `u52xbc8jpgd2em` ran about 24 minutes at $0.59/hour. Epoch timers totaled 412 s at 160 px and 752 s at 224 px. Input transfers took 121 and 217 s, respectively, with the second overlapping training. Exports took about 11 and 10 s. The 10 GB temporary network volume `ineaaztjxp` mounted at /workspace cost $0.14/GB-month while present. Both resources were deleted and both inventories were empty afterward. Estimated GPU cost was $0.24. The observed prepaid balance went from $19.2360 to $19.0235 at cleanup, a $0.21 decrease before any delayed charges.
