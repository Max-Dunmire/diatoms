**Paused 2026-12-18 · [Plankton experiment handoff](reports/plankton/RESUME.md)** — ConvNeXt epoch 8/12 saved. Resume this before scaling.

## 2026-12-18 · Baselines and transfer pilot complete

No training, replay or export needs resumption. Start with [baseline results](reports/baselines/README.md), [pretraining results](reports/transfer/README.md) and the [scaling shortlist](PLAN.md#3-select-directions-and-study-scaling). Earlier handoffs below are historical.

- The supervised primary is B3-Stable-d100v1-s42 epoch 10 at 224 px. The three-seed mean was 58.19% macro F1. Seed 44 reproduced all 1,616 fixed scores exactly on the A40. Its original files remain in data/recovered-1218 and are linked into data/baselines/runs. Preserve both when archiving.
- The final T-F-12-d100v1-s42 export is verified. All six 10% paths and their probes are scored. Direct ImageNet fine-tuning led. No additional SSL stage earned a full-label repeat in this pilot.
- To reproduce the tables on CPU, use the existing /tmp/diaenv environment with OMP_NUM_THREADS=3 and OPENBLAS_NUM_THREADS=1. Run baseline_report.py, transfer_report.py and transfer_summary.py in order from the project root. Preserve the archived staged code.
- No active hardware remains. Scaling and μP have not started. The private preview is unchanged. Independent human and device evaluation remain open. Keep grouped test and final unknowns sealed.

## P5-C handoff · 2026-12-17

Both 12-epoch training runs are complete, exported and verified. The 224 px checkpoint at epoch 11 leads with 58.02% macro F1 and 95.08% top-three on grouped validation. RunPod Pod and volume deleted. No training job needs resumption.

Start here. The resolution study uses the verified P4-02 96 px control and P5-C-160 and P5-C-224. Use [the P5-C report](reports/P5-C/README.md) and [reproduction protocol](reports/P5-C/protocol.md). See `data/p5c/runs/P5-C-{160,224}-d100v1-s42/` for the two new runs. Each includes best.pt for inference, last.pt for optimizer and RNG state, history, config, environment, validation logits and metrics, and a SHA256 inventory. The local caches and exact RunPod runner copies live under data/p5c. Leave grouped test and D25 final reserve sealed.

**Next independent work** — Evaluate the 224 px candidate on the local CPU with calibration, validation and development-only unknowns. From the project root, use the existing environment and cached features. Check overnight/STOP and active work first.

```bash
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
/tmp/diaenv/bin/python resolution_cpu.py 224
/tmp/diaenv/bin/python resolution_blend.py 224
```

Compare reports/P5-C/blend-224.csv against blend-160.csv. Look at overall and rare top-three coverage, macro F1, unknowns receiving short lists, and the cost of the second encoder. The 160 px CPU and blend analyses are finished. No paid GPU is needed for that next comparison. The 96 px preview remains the current package. Before promoting any new model, update blend_model.py and export_blend.py to respect resolution, generate a new calibration rule tied to those weights, and export to a separate versioned directory. Do not reuse the old screen. Keep the unblinded answers separate from the 24-crop offline review. Independent expert and device results are pending.

## Earlier continuation · 2026-12-17

The [shortlist study](reports/convnext-blend/shortlists/README.md) and private panel are ready. From the project root run `/tmp/diaenv/bin/python local_review.py --bundle data/review-convnext-v1 --adaptive` for optional automatic expansion to five. Open `data/blind-review-v1/review.html` separately for blind ratings. Keep the answer key private. No human ratings yet. The next independent experiment is P5-C. Prepare matched 96 and 160 px ConvNeXt training from native crops with the same grouped split, training order, quarter-turns and budget as P4-02. Report overall and rare top-three, macro F1, Sellaphora misses, latency and memory. Reuse the verified 96 px run if the protocol matches. Do not infer a causal size effect from the geometry screen.

P3-06, DINOv2 frozen probes, 10% learning curves, ConvNeXt-Tiny, EfficientNet-B0, ResNet-50, the ConvNeXt+DINO blend and corrected DeiT-Small scratch/pretrained runs are complete on grouped validation. The selected blend remains ConvNeXt-Tiny + three-seed DINOv2 CLS-MLP. See `reports/convnext-blend.csv`, `reports/grouped-models.csv` and the continuation entry at the end of `PLAN.md`. The private loopback-only review bundle is `data/review-convnext-v1` (~1.23 GB); a fresh CPU preview request returned five labels and rejected an untrusted Origin.

P4-03 exports are in `data/runpod-p306/runs/P4-03a-d100v1-s42` and `P4-03b-d100v1-s42`. Both passed fresh-process CPU reload against saved logits. The corrected scratch run was weak (2.96% macro F1); ImageNet initialization reached 46.10% macro F1 and did not significantly differ from P3-06 on paired parent bootstrap. The first mistaken artifacts are quarantined in `P4-03a-invalid-pretrained-init`; do not use them. Runpod Pod and volume were deleted after export; reads confirmed no active Pod or network volume. Exploratory ConvNeXt-branch Grad-CAM, DINO attention, and occlusion analysis is complete on eight validation-selected errors; see `reports/P4-02-d100v1-s42/attribution.*` and PLAN.md. Next: arrange blinded expert review and complete risk/device gates. Final test and D25 reserve remain sealed.

All prior instructions below are historical operational detail. Do not resume the old epoch-2 handoff: the grouped CNN runs and planned local analyses described above have already advanced past it. Preserve the final test split and D25 reserve.

# Resume the grouped comparison

1. Check overnight/STOP, active workers, session inventory, GPU use, and all local and runtime runs. Preserve unrelated kernels. Reuse an idle free standard Colab T4 only. Run one training process at a time. A free subscription or eligible spec does not guarantee capacity.
2. In the project root verify the saved state with the following commands. If a newer verified export exists, prefer it and advance from its history.

```bash
python3 bundle.py runs/P3-06-d100v1-s42 --check
python3 grouped.py verify --recipe P3-06
python3 -m unittest discover -s tests -v
sha256sum -c reports/features.sha256
```

3. In a fresh Colab workspace copy phase2.py, grouped.py, metrics.py, prepare.py, bundle.py, configs/recipes.json, manifests/parent-train-v1.csv.gz, manifests/parent-train-v1.json, data/d100-v1-96.npy, runs/P2-00-d100v1-s42/smoke/ and runs/P3-06-d100v1-s42/. Keep paths relative to the root. Use authenticated Colab file transfer in memory and chunks below 50 MB. Never print connection details. Compare hashes before extraction. Use the existing grouped metadata and preserve the exact source files. A verified checkpoint avoids a new pretrained download.
4. Repeat the first two checks there. With history length 1, run `python3 grouped.py train --recipe P3-06 --through 2`. Follow the export procedure in PHASE2.md with the grouped run ID, using grouped.py for verification. Increment the absolute target by one after each verified export through 12. Check local STOP before each command. On transfer failure re-export the same state before advancing.
5. Run `python3 grouped.py validate --recipe P3-06`, export and verify. Locally run `python3 shift.py`, `python3 errors.py runs/P3-06-d100v1-s42` and `python3 review.py data/features/31d3777a3ee46da05fbf5eea2de0e1a705a76d7dcaff490a7469308b519e7eb0`. The bootstrap counts labels present in each resample. Keep grouped and official scores separate.
6. Next copy probe.py, retrieval.py, frozen.py, prepare.py, metrics.py, manifests/d100-v1.csv.gz, both parent-train-v1 files, reports/features.sha256 and the exact data/features directory to the free T4. Verify the feature checksums. Run `python3 probe.py data/features/31d3777a3ee46da05fbf5eea2de0e1a705a76d7dcaff490a7469308b519e7eb0 cls linear --through 1` then advance one epoch at a time to 12. Export runs/P4-01-cls-linear-s42 after every step with SHA-256 and verify on both machines. The Phase 2 bundler expects a separate best.pt and does not apply to probes. Probe last.pt includes its best head, standardization statistics and optimizer state. Repeating the current --through value verifies the saved best logits without an update. Repeat with mlp. Record validation and compute cost before any additional architecture study.
7. For the selected grouped classifier, rerun confidence.py using its own weights and the fixed calibration partition. Keep the D25 final reserve and grouped test sealed. The review-only preview and provisional reference temperature are specific to P3-00. A validated threshold, real-device trial, permission to use external examples and verified guide links are outstanding.

Use the project environment with Python 3.11+, NumPy 2+, pandas, OpenCV, Pillow, torch, torchvision, matplotlib and transformers 4.57.3. The local environment used /tmp/diaenv/bin/python. All source, manifests, model states, validation logits and cached vectors needed for resumption are in the workspace.

For every P4-01 head export transfer last.pt, metrics.json and validation.npz to staging with matching checksums. From the local project root run `OMP_NUM_THREADS=2 python3 verify_probe.py data/features/31d3777a3ee46da05fbf5eea2de0e1a705a76d7dcaff490a7469308b519e7eb0 staging/P4-01-cls-linear-s42` (substitute actual staged folder). Preserve the previous export until verification passes. The verifier checks training statistics, best-head replay on CPU, IDs and metrics. Only synthetic replay has been tested so far. Use unchanged probe.py for every epoch. With /tmp/diaenv still installed use `export PATH=/tmp/diaenv/bin:$PATH` locally.

## Additional development checks after export

Keep the grouped comparison and the two CLS heads first. All commands below operate locally in the environment above. Repeat the last three commands on a new grouped ResNet only after its own confidence.py analysis and packaging. Keep the old bundle immutable.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python paired.py reports/P4-01/31d3777a3ee46da05fbf5eea2de0e1a705a76d7dcaff490a7469308b519e7eb0
python rejection_review.py P3-00-d100v1-s42
python hierarchy.py P3-00-d100v1-s42
python benchmark_preview.py data/review-v1-P3-00-d100v1-s42
```

For the 10% comparisons, use the saved manifests/curve-10.csv.gz and manifests/curve-10.json in addition to the Phase 3 training inputs. Rebuild only if needed with python learning_curve.py prepare in the original environment, using manifests/parent-nested42.csv. The runner checks the metadata digest on resume. Each recipe uses seed 42, 12 epochs and a distinct folder under runs/. Use learning_curve.py for all actions with P6A-00-10 then P6A-06-10. Recompute metrics using full_counts for frequency bins. Keep the smaller label budget and smaller number of steps explicit.

For the matched architecture trials transfer architectures.py alongside the Phase 3 inputs. Run python architectures.py check first. Use architectures.py for all actions with P4-02, P4-04 or P4-05 if justified. Both runners follow the grouped export procedure. Verify the latest bundle and check STOP before increasing --through. Never use either runner for test evaluation.
