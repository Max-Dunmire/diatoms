# Small-model comparison protocol · 2026-12-18

## Data and selection

Use the [P5-C protocol](../P5-C/protocol.md) with 41,352 training crops, 10,755 validation crops from 48 parent images and 101 labels. The grouped test and final D25 reserve stay sealed. Calibration and development-only unknowns enter B1 locally. For B2 and B3 the GPU sees only training and validation. Select the highest grouped validation macro F1 checkpoint from 12 epochs. For each comparison report top-one, top-three, rare top-three (fewer than 100 training examples), common top-three (at least 300) and top-three misses on the three previously flagged rare Sellaphora species. Source intervals use the same 5,000 paired parent resamples as P5-C. They condition on checkpoint selection. Report training-seed spread separately.

All new training uses a grayscale image padded to 224 px with its original mean, replicated to RGB and normalized using ImageNet statistics. Apply a uniform quarter turn on each training draw. Use AdamW with cosine decay and weight decay 0.0001. Use AMP fp16 with dynamic scaling. The history logs include the number of nonfinite gradient norms. Keep all runs, including regressions.

## B1 · Value of a second encoder

Calibrate each ConvNeXt on the same 2,751 calibration crops. Average the separately temperature-scaled ConvNeXt and frozen DINOv2 three-head MLP logits with equal weights, then recalibrate. Open ranks four and five when entropy reaches the median calibration entropy for that model. Measure known-species coverage, expansion frequency and the count of 396 unsupported crops receiving a short list. All unsupported names are errors regardless of list length. Measure latency in separate two-thread CPU processes using the same 30 validation crops after three warm-ups. Include decoding, preprocessing, inference and ranking. Exclude retrieval, reference reads and model startup. Peak process memory includes loading and library costs.

## B2 · Transformer comparisons

- **DeiT-Small/16** uses the exact P4-03b ImageNet weights and optimizer settings at native 224 px. Keep its original 14 × 14 patch positions. Use batch 128 and learning rate 0.0001. Compare to the corrected 96 px run. Exclude the historical mislabeled scratch run that loaded pretrained weights.
- **DINOv2-S/14** uses the same downloaded checkpoint as the P4-01 probes. Fit a fresh linear head on the CLS token. Compare the frozen encoder, the last two blocks plus final normalization, and the whole encoder. Use batch 128, encoder learning rate 0.00001 and head rate 0.001. These three runs share the same augmentation and schedule. The older cached probes use different training procedures and provide context.

## B3 · One change per run

Use the existing P5-C-224 ConvNeXt-Tiny checkpoint as the seed 42 cross-entropy reference. Keep batch 256 and learning rate 0.001. Compare focal loss with gamma 2 and no class weights, inverse-frequency sampling with replacement for the original number of training draws per epoch, and intensity contrast drawn uniformly from 0.90 to 1.10 about the crop mean, clipped to the valid range. Contrast varies visibility of fine structures while preserving outlines in the previously confused species. Do not combine interventions in this screen. Genus supervision awaits review of the mapping.

## B4 · Repeat policy

Repeat the reference and the strongest challenger on seeds 43 and 44 when feasible. Choose the challenger on seed 42 macro F1, using rare and overall top-three scores to resolve close results. Compare the means and individual paired seed differences. Prefer the simpler model when costs rise without clear gains. Keep a lower-cost recipe based on measured inference or training cost. No tuning on final data or promotion of the preview follows from this screen.

## Reproduction

Run from the project root. Stage with `python stage_baselines.py`, then copy `baseline_trial.py` to `data/baselines/`. The staging script edits an isolated copy of the archived trainer. Stage only the resulting inputs and the original smoke marker on the provider. The dependency versions are PyTorch 2.8.0+cu128, torchvision 0.23.0, timm 1.0.22, transformers 4.57.3, safetensors 0.8.0, pandas 2.2.3 and OpenCV 4.11.0. Each run records its own versions, hyperparameters, code hashes and checkpoint source.

From that staged directory use `python baseline_trial.py train --recipe B2-DeiT --seed 42`, then `validate` with the same flags. Use `python bundle.py runs/B2-DeiT-d100v1-s42` to save the inventory and archive. Check the archive digest and inventory locally and run `verify` with the same recipe and seed in a fresh process. Keep its successful output in `reports/baselines/<run>.log` under the project root. From the root run `python baseline_report.py` for scores, per-class regressions, paired changes and seed summaries. For B1 use `resolution_cpu.py 224`, `resolution_blend.py 224` `baseline_latency.py` and `baseline_blends.py` in order.

Fingerprint sources are [the 224 px manifest](../../data/baselines/manifests/active-224.json) and the config and SHA256 inventory in each [run directory](../../data/baselines/runs/). Every result row is matched to its specimen, parent source image and label before recomputing metrics.

### Replication and instability follow-up

After the seed 42 screen, focal loss had the highest challenger macro F1 and led on top-three. Repeat it and full DINOv2 (the strongest transformer) with 43 and 44. A single-class prediction in the contrast run and a similarly poor initial cross-entropy epoch on seed 43 motivated one follow-up. Keep cross-entropy, architecture, rotations and all other controls unchanged and lower the initial rate from 0.001 to 0.0003 across seeds 42–44. This is exploratory tuning after seeing a failure. Preserve failed runs in the means. For this recipe only, use the staged `stable_trial.py` with `--recipe B3-Stable`. The staging command creates both runners.
