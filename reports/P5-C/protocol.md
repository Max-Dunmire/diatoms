# P5-C · ConvNeXt-Tiny resolution comparison

## Design

The control is the existing P4-02 run at 96 px. P5-C-160 and P5-C-224 resize each native grayscale PNG independently with OpenCV area interpolation. The longer side sets the scale. Center padding uses the rounded image mean. Only the grouped training and validation pixels entered the training archives. The compact manifests preserve the original relative order, source, parent, class and annotation ID in each split.

All three use ImageNet V1 weights, a 101-class head, replicated grayscale, ImageNet normalization and uniform quarter-turns. AdamW uses an initial learning rate of 0.001, weight decay of 0.0001, cosine decay and unweighted cross entropy. Each run uses seed 42, 12 epochs and 162 batches per epoch with a maximum of 256 crops per batch. The CPU batch sampler has its own generator. AMP scaling can skip updates and results can vary across GPUs. The stored control used an RTX A5000. The two larger runs share one A40 and PyTorch 2.8.0 with CUDA 12.8. The initial Torchvision checkpoint SHA-256 on the A40 was `983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d`.

Select each run's epoch by highest grouped validation macro F1. Report top-three, top-one, top-five, rare top-three and rare recall on that checkpoint. Every validation prediction is paired by specimen on 10,755 crops from 48 parent images. Rare classes have fewer than 100 grouped training examples. The rare Sellaphora subset was motivated by earlier blend errors and contains 149 crops across 12 parent images. These are exploratory comparisons on one seed with repeated model selection. Physical slide identities remain uncertain.

The paired 95% percentile intervals resample 48 parent IDs with replacement 5,000 times, seed 42. Each resample retains all crops from each sampled parent, with multiplicity. Macro F1 uses labels with positive support in each draw. Subset hit rates omit draws with zero subgroup support. Confidence intervals condition on the selected models and omit training variation. No final test or reserved unknown-species results enter this comparison.

An exploratory size diagnostic splits native crops at 224 pixels on the long side. Within each parent and species containing both sizes, compare the gain in top-three hit rate over the 96 px control. Weight the two size groups equally within each cell, then weight each cell by its smaller group count. Bootstrap whole parents to estimate the interval for the difference between gains. The cutoff was examined after inspecting descriptive counts.

## Reproduction

From the project root, build each cache with the same environment used for the control. The archived runner sources under `data/runpod-p306` are required because they include the RunPod provider check and exact code hashes. The revised trial refuses a mismatch in control training settings.

```bash
python resolution_cache.py 160
python resolution_cache.py 224
cp resolution_trial.py data/p5c/
```

Use a clean staging folder containing the copied scripts, control configuration, recipe file, compact manifests, pixel arrays and prior smoke record. Keep the completed runs out of new input archives. Inside that folder on the training GPU, run the following sequence for each size. A partially completed run resumes from its own last checkpoint. Never reuse a checkpoint at another size.

```bash
python resolution_trial.py train --recipe P5-C-160 --through 12
python resolution_trial.py validate --recipe P5-C-160
python bundle.py runs/P5-C-160-d100v1-s42
python resolution_trial.py train --recipe P5-C-224 --through 12
python resolution_trial.py validate --recipe P5-C-224
python bundle.py runs/P5-C-224-d100v1-s42
```

Each epoch saves the resumable state and best checkpoint on the mounted network volume. After each run, verify the exported archive against the remote SHA-256, extract under `data/p5c/runs` and verify its seven files against the included SHA256 index. Recompute paired scores, then record inference timing with the following commands from the project root.

```bash
python resolution_report.py 160 224
python resolution_latency.py 96 160 224
python resolution_plot.py
```

CPU timings use one crop per call, two PyTorch threads, 20 warm-up crops and 100 timed validation crops in the same order at each resolution. The timer includes tensor normalization and model inference. It excludes PNG decode, resizing, DINOv2, reference lookup and UI. GPU times in scores.csv are the original training environment's synchronized batch-one measurements. The training seconds sum the 12 epoch timers, including validation scoring but excluding setup, checkpoint writes and final export.

## Secondary blend comparison

The fixed 160 px candidate is evaluated locally as a drop-in replacement for the 96 px branch in the research recipe. Use the same three frozen DINOv2 MLP heads and equal weights. Fit temperatures on the separate calibration partition only. This secondary comparison uses local CPU scores and development unknowns. It does not change the packaged preview. The main standalone table uses GPU mixed precision scores, so closely ranked predictions can differ slightly.

```bash
python resolution_cpu.py 160
python resolution_blend.py 160
```

The [CPU branch comparison](blend-160.csv) showed a tradeoff. Adding DINOv2 to the new 160 px ConvNeXt improved overall top-three hit rate from 94.67% to 94.91%, while rare top-three fell from 72.60% to 68.27%. Compared with the *previous 96 px blend*, the new blend gained 0.49 percentage points in top-three accuracy (95% paired interval +0.03 to +1.01) and 0.63 points in macro F1 (−1.05 to +2.49).

Using the existing adaptive display recipe with the new blend's own calibration median expanded 36.69% of lists. The visible candidates covered 97.26% of known specimens and 84.62% of rare specimens. However, 88 of the 396 development examples belonging to unsupported taxa would still receive a short list. Review remains mandatory. The current preview expects 96 px for the ConvNeXt branch. Its preprocessing, thresholds and package must be updated together before using a new resolution.
