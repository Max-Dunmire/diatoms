# Phase 2 handoff

Start from the project root. Check overnight/STOP, local workers, runs/, Colab runtimes, sessions, GPU processes and /content/diatoms_p2/runs before every launch. Monitor existing work first. Use only one free standard Colab T4. Leave unrelated kernels alone. Keep connection information in memory only. No test evaluation during selection.

## Data

Local data/ude.zip is verified. If missing use python3 prepare.py fetch. Run python3 prepare.py build only for missing data. Preserve the pinned manifests when rebuilding in a staging directory. Compare the split and cache hashes before adoption. Use Python 3.11+ with numpy, pandas, opencv-python-headless, pillow, torch and torchvision. Run python3 inspect_data.py and python3 -m unittest discover -s tests -v. Local CPU tests used /tmp/diaenv/bin/python if still present. No local training.

## Colab

Use the Colab file transfer API to copy the following into /content/diatoms_p2, preserving relative paths. Upload the cache in chunks below 50 MB. Check existing files first. A fresh runtime needs no archive if the cache is transferred.

- phase2.py, metrics.py, prepare.py, bundle.py, configs/recipes.json
- manifests/d100-v1.json, manifests/d100-v1.csv.gz, data/d100-v1-96.npy
- runs/P2-00-d100v1-s42 including smoke and last verified checkpoint if available

Use a fresh Python process in that directory for each command. Check local STOP between commands and after each epoch. If present, export the latest checkpoint and exit. The runner also checks overnight/STOP in its own working directory.

1. Run python3 phase2.py smoke once. Require 16 randomly sampled training examples fitted with zero weight decay, accuracy 1 and loss below 0.05. Inspect smoke/smoke.json and export.
2. Run python3 phase2.py train --through 1 then export. Increment the absolute epoch target by one after each successful export through 12. The runner restores last.pt. Recheck history before retrying any interrupted command. Never overwrite a newer complete checkpoint with an older one.
3. Run python3 phase2.py validate in a fresh process after epoch 12. Export again. Use python3 compare.py locally after verification. Investigate absolute validation macro F1 differences above 1 pp from 47.13% before advancing.
4. Only after control verification use --recipe P2-01 through P2-05b in PLAN order with the correct epoch targets. P2-06 configuration depends on observed results. Keep the seed-42 control smoke file. Use --seed for paired repeats. Review before advancing each time.

## Export after each step

Run python3 bundle.py runs/P2-00-d100v1-s42 on Colab (substitute current run ID as needed). Transfer the resulting tar via the Colab files API to a new staging directory in the workspace. Compare sha256sum against the printed digest before extracting. Run python3 bundle.py staging/P2-00-d100v1-s42 --check on the extracted directory. Keep the previous verified copy until the new one passes. Place the checked directory under runs/ and run python3 phase2.py verify in a fresh local process for every exported best.pt. This compares fixed-batch FP32 logits. Only restore trusted last.pt files from this project. Update PLAN.md and overnight/STATUS.md with progress, hashes, and any blockers. If runtime storage is lost, re-upload the verified directory with the same source files and cache.
