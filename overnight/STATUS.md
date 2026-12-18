## Start · 2026-12-16 · P2-00-d100v1-s42
No prior worker, runtime or checkpoint found. Free standard T4 provisioned. Colab execute_code requires approval and the workspace policy is never. No training or validation. Check STOP, workers, saved artifacts and list_runtimes/list_sessions before retrying. Reuse an idle free T4 when execution is permitted. Data audit underway locally.

Archive saved as data/ude.zip (4,968,458,460 bytes), SHA-256 in manifests/ude.sha256. One-to-one join, unique IDs, species paths and counts.csv checks passed. If interrupted before cache completion, run python3 prepare.py build with numpy, pandas and opencv-python-headless. Use python3 prepare.py fetch only if the archive is missing.

P2-00-d100v1-s42 data milestone. prepare.py and inspect_data.py verified 67,594 unique decoded images, 101 species and official counts. manifests/d100-v1.json pins hashes and train mean/std 0.86740702/0.06814616. manifests/d100-v1.csv.gz retains geometry, annotation_id, type and image_filename including sample information. No separate slide field. 123 genus discrepancies in reports/genus.csv retained as supplied. Species agree with paths. Reviewed reports/grid.png, narrow specimens look faint at 96 pixels and quarter turns preserve framing. Recheck with python3 inspect_data.py before smoke training. GPU execution still blocked.

### P2-00-d100v1-s42 · runner milestone · 0/12 epochs
Seven local CPU tests passed with /tmp/diaenv/bin/python -m unittest discover -s tests -v. Includes the hand-calculated absent prediction, split/cache integrity, transforms and model shapes, untrained fixed-batch reload, RNG recovery, corruption detection and paired arithmetic. No training, GPU smoke, validation scores, real checkpoint exports or test evaluation. The separate gpu-check.md reported T4 success but this worker's Colab execute_code retry still required approval, unavailable under the never policy. No session was opened by this worker.

Next check STOP, active workers, persisted artifacts and existing Colab sessions. Follow [PHASE2.md](../PHASE2.md) for exact transfer, restore and verification steps. On an idle free T4 with execution permitted, run python3 phase2.py smoke then export, python3 phase2.py train --through 1 then export and verify. Increment one epoch per verified export through 12 before python3 phase2.py validate. No later run authorized by the experimental sequence yet. No COMPLETE marker.

#### P3-parent-v1 and P6-A-s42 · metadata milestone
Rebuild with python3 partitions.py. See reports/parent_counts.csv, parent_support.csv and partitions.json for counts, grouped training normalization, digest and actual nested fractions. Removed terminal .ChunkN from source names, merging 308 IDs into 301 parents. Physical slides and repeated views remain unverified. Metadata-only seed 42 search targeted 60/20/20, prioritizing training coverage. Train 41,352/181 parents, validation 13,506/60, test 12,736/60. No singleton species or unsupported crops. Test covers 100 species, train and validation 101 each. Verify with python3 -m unittest discover -s tests -p test_partitions.py. Audit duplicates before grouped training. Nested IDs prepared for both protocols, no learning curves run. P2-00-d100v1-s42 now has idle free GPU access, staging cache. Next verify hashes and run smoke per PHASE2.md.

#### P7-D25-reserve-s42
python3 unknowns.py verified D25 contains all D100 annotation IDs. Remaining 4,811 ID, filename and decoded pixel hashes disjoint from D100. manifests/unknown-d100-v1.csv SHA-256 c5ab93ed6f92d751baa57145903154876d7d072f9598607f232f818a5072d19e. Separate 50 development and 45 final species, splitting novel genera as units. See reports/unknown.csv. 4,808 shared source IDs counted by crop. For grouped experiments restrict development to validation parents and final to test parents. Check synonyms before interpreting novelty. Reserve known calibration data before grouped model selection. No unknown scores or thresholds yet.

P2-00-d100v1-s42 smoke passed on free T4, 16/16 after seven steps with loss 0.03913. Exported smoke/smoke.json and environment. Cache and manifest verified. P3-parent-v1 overlap audit via python3 overlaps.py found 410 same-image pairs with bounding box IoU ≥0.5 including 224 across official splits. All 410 remain together by parent. Top eight non-test pairs in reports/overlap.png visually suggest repeated annotations. Preserve official control, treat it as potentially optimistic. Cross-image duplicate audit still open.

#### P4-01 · input smoke
frozen.py loaded facebook/dinov2-small ed25f3a31f01632728cabb09d1542f84ab7b0056 in eval mode using transformers 4.57.3. Two native PNGs in both training splits returned finite CLS, mean and non-padding-intersecting patch means (2 × 3 × 384) on CPU. Mask retains patches with any real crop pixels. After grouped audit run python3 frozen.py on T4 with archive, manifests and prepare.py, verifying exported data/features shards. No probe scores. P5 study pending source errors, P9 condition unmet.

#### P2-00-d100v1-s42 · 12/12 verified, discrepancy open
Best epoch 12, validation macro F1 44.67%, top 3 86.45%, rare recall 31.16%, warmed batch-one latency 4.21 ms. Difference −2.46 pp from historical 47.13%. See runs/P2-00-d100v1-s42/{SHA256,history.json,validation.json,validation.npz}. Recomputed with python3 compare.py. P3 error screen via python3 errors.py runs/P2-00-d100v1-s42. 354/575 A. jackii called A. minutissimum. Top 1 on 95 training-overlap validation crops 78.95% vs 64.98% on remaining 13,436. Class mix may confound this. P2-00cuda-d100v1-s42 next, python3 cuda_order.py train --recipe P2-00cuda --through 1 then increment and export as in PHASE2.md, using cuda_order.py for verify and validate too. Phase 1 used CUDA permutations, current runner CPU. Hold intervention claims during investigation.

#### P8-preview · P2-00-d100v1-s42
python3 assistant.py runs/P2-00-d100v1-s42 crop.png uses phase2.predict locally, flags all results for review and assumes no scale. Validation IDs 14429205, 12297122 and 13329413 reproduced cached preprocessing exactly and returned five ranked labels. Eleven tests passed with OMP_NUM_THREADS=2 /tmp/diaenv/bin/python -m unittest discover -s tests -v. Target device, calibration, external evaluation, guide verification and training-only retrieval pending. Preview only.

#### P2-00cuda-d100v1-s42 · reproduction verified
CUDA order reproduced the first legacy permutation with a standalone generator. Best epoch 12/12, validation macro F1 47.14%, top 3 87.72%, rare recall 33.36%. Difference +0.01 pp from historical 47.13%, +2.47 pp over CPU order. Consistent with sensitivity to batch order, no causal attribution from one seed. See runs/P2-00cuda-d100v1-s42/validation.json and reports/P2-00cuda-d100v1-s42. Preserve the preregistered dedicated CPU sampler for all matched intervention comparisons against P2-00 at 44.67%. Report both controls. Next P2-01-d100v1-s42, python3 phase2.py train --recipe P2-01 --through 1, increment to 30 per PHASE2.md, then validate. No test inference.

#### P2-01-d100v1-s42 · verified
Epoch 26/30, validation macro F1 44.60%, top 1 64.73%, top 3 84.11%, rare recall 31.32%. Δ vs P2-00 -0.07 pp. T4 1185.7 s across epochs, peak 2221684736 bytes, 3.07 ms per image. See runs/P2-01-d100v1-s42/validation.json and reports/comparison.md. Longer cosine schedule did not improve the primary score. Keep 12 epochs. Next P2-02 per PHASE2.md.

#### P2-02-d100v1-s42 · verified
Epoch 12/12, validation macro F1 50.20%, top 1 70.61%, top 3 90.37%, rare recall 35.86%. Δ vs P2-00 +5.53 pp. T4 478.6 s across epochs, peak 2221685760 bytes, 2.94 ms per image. See runs/P2-02-d100v1-s42/validation.json and reports/comparison.md. Next P2-03 per PHASE2.md.

#### P2-03-d100v1-s42 · verified
Epoch 12/12, validation macro F1 45.52%, top 1 62.42%, top 3 85.31%, rare recall 37.92%. Δ vs P2-00 +0.85 pp. T4 475.9 s across epochs, peak 2221685248 bytes, 3.29 ms per image. See runs/P2-03-d100v1-s42/validation.json and reports/comparison.md. Next P2-04 per PHASE2.md.

#### P2-04-d100v1-s42 · verified
Epoch 12/12, validation macro F1 40.90%, top 1 62.27%, top 3 83.00%, rare recall 26.47%. Δ vs P2-00 -3.76 pp. T4 189.0 s across epochs, peak 1353538560 bytes, 3.37 ms per image. See runs/P2-04-d100v1-s42/validation.json and reports/comparison.md. Next P2-05a per PHASE2.md.

#### P2-05a-d100v1-s42 · verified
Epoch 10/12, validation macro F1 30.10%, top 1 55.83%, top 3 78.38%, rare recall 14.45%. Δ vs P2-04 -10.81 pp. T4 77.9 s across epochs, peak 775823360 bytes, 3.63 ms per image. See runs/P2-05a-d100v1-s42/validation.json and reports/comparison.md. Next P2-05b per PHASE2.md.

#### P2-05b-d100v1-s42 · verified
Epoch 11/12, validation macro F1 53.81%, top 1 71.07%, top 3 89.64%, rare recall 40.83%. Δ vs P2-04 +12.90 pp. T4 190.0 s across epochs, peak 1353538560 bytes, 5.12 ms per image. See runs/P2-05b-d100v1-s42/validation.json and reports/comparison.md. Next P2-06 selection per PHASE2.md.

#### P2-06-d100v1-s42 · decision before run
P2-05b led by validation F1 (53.81%) and rare recall (40.83%). P2-02 improved worst orientation from 40.83% to 49.79% across four turns, and led top 3 at 90.37%. Add quarter turns only to full ImageNet fine-tuning. Compare to P2-05b. No extra tuning. Run python3 phase2.py train --recipe P2-06 --through 1 and increment through 12 per PHASE2.md, then validate. Repeat control and finalists with seeds 43 and 44.

#### P2-06-d100v1-s42 · verified
Epoch 12/12, validation macro F1 62.78%, top 1 76.50%, top 3 94.01%, rare recall 53.91%. Δ vs P2-05b +8.97 pp. T4 190.5 s across epochs, peak 1353538560 bytes, 4.50 ms per image. See runs/P2-06-d100v1-s42/validation.json and reports/comparison.md. Paired repeats per PHASE2.md.

P2 repeats in order for each seed 43 then 44, P2-00, P2-05b, P2-06. Use python3 phase2.py train --recipe RECIPE --seed SEED --through N, increment N from latest verified epoch + 1 to 12, export per PHASE2.md, validate with same flags excluding --through. Then rerun compare.py. Group reference and winner after repeats.

#### P3-parent-v1-cal12 · frozen before grouped training
python3 audit_views.py screened 16-pixel thumbnails across image IDs at correlation >0.985 after clipping dark borders. Twelve candidates, five across partitions. Max cross-partition correlation 0.874 after replacing pixels below 120 by crop median at 96px. See reports/views.csv and training-only views.png. No confirmed cross-parent repeats. Screen may miss rotated views. All same-image overlaps stay together. python3 grouped.py prepare reserved 12 validation parents for calibration while preserving 101 validation species. reports/grouped.csv records 2,751 calibration crops (87 species), 10,755 validation (101), train and test unchanged from parent-v1. Frozen manifests/parent-train-v1.csv.gz SHA-256 81a862ea1dc04b6b8f22a084d29fe8b94ca89ab38d27141147aaf2e49d2428f4. Use stored manifest and JSON, grouped.py and Phase 2 files after repeats. Run python3 grouped.py train --recipe P3-00 --through 1, increment through 12 per PHASE2.md using grouped.py also for verify and validate, then P3-06 if confirmed. Run suffix d100v1 denotes cache only. Frozen extraction now uses these exact partitions. Official and parent partitions overlap by design, grouped evaluation requires fresh initialization and excludes all official model weights.

#### P2-00-d100v1-s43 · verified
Epoch 12/12, validation macro F1 45.16%, top 1 66.00%, top 3 86.51%, rare recall 29.42%.  T4 478.9 s across epochs, peak 2221684736 bytes, 3.24 ms per image. See runs/P2-00-d100v1-s43/validation.json and reports/comparison.md. Paired repeats per PHASE2.md.

#### P2-05b-d100v1-s43 · verified
Epoch 11/12, validation macro F1 54.64%, top 1 71.09%, top 3 89.93%, rare recall 42.67%.  T4 189.9 s across epochs, peak 1353538560 bytes, 3.53 ms per image. See runs/P2-05b-d100v1-s43/validation.json and reports/comparison.md. Paired repeats per PHASE2.md.

#### P2-06-d100v1-s43 · verified
Epoch 12/12, validation macro F1 62.68%, top 1 76.75%, top 3 94.15%, rare recall 51.70%. Δ vs P2-05b +8.04 pp. T4 190.5 s across epochs, peak 1353538560 bytes, 3.04 ms per image. See runs/P2-06-d100v1-s43/validation.json and reports/comparison.md. Paired repeats per PHASE2.md.

#### P2-00-d100v1-s44 · verified
Epoch 12/12, validation macro F1 45.45%, top 1 66.64%, top 3 86.84%, rare recall 29.54%.  T4 476.9 s across epochs, peak 2221684736 bytes, 3.08 ms per image. See runs/P2-00-d100v1-s44/validation.json and reports/comparison.md. Paired repeats per PHASE2.md.

#### P2-05b-d100v1-s44 · verified
Epoch 12/12, validation macro F1 54.97%, top 1 71.80%, top 3 89.90%, rare recall 41.72%.  T4 187.0 s across epochs, peak 1353538560 bytes, 2.94 ms per image. See runs/P2-05b-d100v1-s44/validation.json and reports/comparison.md. Paired repeats per PHASE2.md.

#### P2-06-d100v1-s44 · verified
Epoch 12/12, validation macro F1 62.56%, top 1 76.68%, top 3 93.81%, rare recall 53.23%. Δ vs P2-05b +7.59 pp. T4 189.1 s across epochs, peak 1353538560 bytes, 3.25 ms per image. See runs/P2-06-d100v1-s44/validation.json and reports/comparison.md. Paired repeats per PHASE2.md.

#### P2 verified · P3-00 and P3-06 next
All 15 runs exported with checksums and fresh-process reload. python3 compare.py recomputed official validation scores from logits. See reports/comparison.md. Across seeds 42–44 P2-06 averaged 62.67% ± 0.11 pp, P2-05b 54.47% ± 0.60, reference 45.09% ± 0.40. Paired gain vs reference 17.58 ± 0.51 pp. Retrain P3-00 then P3-06 with seed 42 per grouped.py instructions above. No test inference.

Per-epoch export SHA-256 records moved to reports/exports.md.

#### P3-00-d100v1-s42 verified · P3-06-d100v1-s42 paused at 1/12
Free T4 disconnected before epoch 2 export, replacement standard T4 failed precondition. First P3-00 epoch transfer retried and passed. P3-00 epoch 12 grouped validation macro F1 28.95%, top 3 82.31%, balanced accuracy 31.35%. Group mix differs from official. See runs/P3-00-d100v1-s42/validation.json. Resume after checking STOP, workers, artifacts, sessions and free quota. Restore PHASE2.md files plus grouped.py, manifests/parent-train-v1.{csv.gz,json}, verified runs/P3-06-d100v1-s42 and runs/P2-00-d100v1-s42/smoke. Check python3 bundle.py runs/P3-06-d100v1-s42 --check and python3 grouped.py verify --recipe P3-06. Run python3 grouped.py train --recipe P3-06 --through 2, export each epoch through 12 using grouped.py for verify, then python3 grouped.py validate --recipe P3-06 and export. Run python3 shift.py locally. No winner grouped score yet. Final best and last states retained for all completed runs, temporary Phase 2 staging checkpoints cleared after hash checks.
P4-01 frozen inference in progress locally. Resume with HF_HOME=$PWD/data/huggingface HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 python3 frozen.py using transformers==4.57.3 and cached weights. Omit offline flag only if pinned weights missing.

#### P3-00-d100v1-s42 · source error screen
Run python3 errors.py runs/P3-00-d100v1-s42. Grouped reference validation had no same-image overlaps with train. Top 3 is 40.87% on 624 crops with fewer than 100 training examples per class vs 90.39% on 8,357 common crops. Review 204/316 A. jackii classified as A. minutissimum and 97/253 Luticola frequentissima classified as Cocconeis placentula. Class mix differs. Prioritize rare-species retrieval over more capacity. See reports/P3-00-d100v1-s42. P4-01 cache key 31d3777a3ee46da05fbf5eea2de0e1a705a76d7dcaff490a7469308b519e7eb0. Once complete run python3 retrieval.py data/features/KEY. On free T4 after P3-06 use python3 probe.py data/features/KEY cls linear --through 1, increment through 12 with exports, then mlp. Probe unverified.

#### P4-01 / P7 / P8 preparation
Free T4 precondition still failed at 13:20 UTC. Frozen CPU extraction live at 57/103 shards. Check reports/frozen.log before resuming. Tests for calibration.py cover synthetic temperature, ties, AUROC and selective risk. No fitted temperature, decision threshold or unknown performance. MODEL_CARD.md and preview.py prepared for local demo after training shards finish. Keep guides and external evaluation pending.

#### P8-preview · grouped training index verified
data/preview-p300.html generated locally from grouped validation ID 14924593. Verified five cards, all 101 supported labels, six embedded images and no external URLs. All five retrieved IDs were grouped training crops, one per label. A. jackii ranked first on this single example. No browser or device validation. See MODEL_CARD.md for usage, limitations and the local-only requirement. Offline preview contains UDE images, keep private. No guide links verified under the network restriction.

#### P4-01-frozen / P6-A-centroid · verified grouped validation
103/103 shards verified by sha256sum -c reports/features.sha256. 41,352 grouped train and 10,755 validation IDs only. python3 retrieval.py data/features/* and python3 efficiency.py data/features/* generated comparison.csv and nested.csv under reports/P4-01/31d3777a3ee46da05fbf5eea2de0e1a705a76d7dcaff490a7469308b519e7eb0. CLS k=5 led macro F1 at 32.46%, top 3 79.65%, rare recall 19.98%. Patch mean k=5 19.79%, excluding fully padded patches 21.19%. Votes tie by closest appearance, unvoted labels ordered by centroid. Source exclusion automatic. CLS centroid F1 23.63% at 4,137 labels vs 24.05% at 41,352. Single subset seed. No head training or unlabeled local pretraining.
python3 review.py data/features/* checked training references. See reports/P3-00-d100v1-s42/review.md. Paired k5 vs reference +3.51 pp macro F1 (95% parent bootstrap +1.09 to +5.13), top 3 −2.66 pp (−5.11 to +0.59). Bootstrap evaluates present classes in 5,000 draws of 48 parents. Exploratory after selecting k on validation. T4 still unavailable. Next resume P3-06 at 2 and then frozen linear and MLP probes.

#### P7-reference · exploratory development only
HF_HOME=$PWD/data/huggingface HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 python3 confidence.py runs/P3-00-d100v1-s42 data/features/* then python3 plot_confidence.py reports/P3-00-d100v1-s42/confidence. Grouped reference CPU FP32 inference. Temperature 1.38997 on 2,751 separate calibration crops. On validation NLL 1.4087 → 1.3627, Brier 0.5246 → 0.5182 and ECE 7.98% → 4.39% (15 equal bins). See confidence/results.json, curves.png and score tables. Of D25 development species on validation parents, 309 crops in known genera (2.79% prevalence) and 87 in unfamiliar genera (0.80%). 1 − max probability AUROC 0.701/0.681, CLS distance 0.589/0.768. Low average precision. No final unknowns used. No chosen threshold or external claims. New microscopes and unusable examples unavailable. Keep all predictions under review. P5-A angle diagnostic on official validation underway, motivated by orientation differences in gallery and P2-02 gain.

#### P8-review-v1-P3-00-d100v1-s42 · local candidate
data/review-v1-P3-00-d100v1-s42/SHA256 digest 4c2b4ec95f600507e50b2cb339e6cbb4425aef723726f50fc41cd4e32c475217. OMP_NUM_THREADS=1 python3 verify_preview.py data/review-v1-P3-00-d100v1-s42 checked 13 files and identical shortlist outputs from fresh processes on grouped validation IDs 14924593, 14870998 and 14206558. Rebuild only in a fresh location with package_preview.py runs/P3-00-d100v1-s42 data/features/KEY. Contains provisional calibration, taxonomy fields and always-review mode, no accepted risk target or numeric rejection threshold. Retrieval depends on local project archive, manifests, cached weights and feature shards. Target device and independent use study pending.

#### P3 padding / P5-A / P6-B diagnostics
python3 padding_audit.py found 10,754/10,755 validation crops with matching training padding geometry. Ranking by training counts at the same fitted dimensions reached 26.13% top 1 vs 20.52% using global counts. Padding carries label information but this does not show model reliance. See reports/padding.json.
OMP_NUM_THREADS=3 python3 angles.py evaluated two saved models on the same 1,024 official validation crops, sample seed 42. See reports/angles.csv. Across exact quarter turns P2-00 worst top 1 was 62.11%, P2-02 69.24%. At 90° the prediction changed for 29.39% vs 9.86%. Worst off-axis scores were 33.01% and 39.45%. Shrinking alone to fit the diagonal gave 37.60% and 45.31%, so interpolation and size confound off-axis sensitivity. Four-view averaging cost about 4× CPU inference time. Top 1 moved from 66.31% to 68.36% for the control and stayed 71.09% for P2-02. No evidence to adopt four views for the augmented recipe.
python3 representation.py data/features/KEY saved pca.png, pca.npz and pca.json beside comparison.csv. Training-only CLS covariance effective rank 63.15. First two axes explain 24.96%. Validation retrieval hit 55.55% species at 1 and 80.49% at 5, genus at 1 was 74.38%. This measures neighbor hits, separate from k-neighbor voting.

## Current handoff · 2026-12-16 13:59 UTC

**Next run is P3-06-d100v1-s42 epoch 2.** The free T4 disconnected after the epoch 1 export. No remaining runtime was listed. Free replacement requests returned a failed precondition, most recently at 13:58 UTC. After checking STOP, workers, artifacts and sessions, restore the verified epoch 1 checkpoint on a free standard T4 and run `python3 grouped.py train --recipe P3-06 --through 2`. Follow RESUME.md through epoch 12, validate, compare by parent, then run P4-01 CLS linear and MLP probes. No training job left running.

- Phase 2 complete. P2-06 ImageNet fine-tuning plus quarter turns averaged 62.67% official validation macro F1 across seeds 42–44. Paired gain over the matched reference was 17.58 ± 0.51 pp. See reports/comparison.md.
- Grouped validation reference 28.95% macro F1, 82.31% top 3. DINOv2 CLS five-neighbor voting 32.46%, 79.65%. The grouped winner remains unscored. Source mix and training size differ across protocols.
- Local preview at data/preview-p300.html uses the grouped reference with mandatory review. See MODEL_CARD.md. Exploratory calibration, retrieval, error review, angle and label-efficiency analyses are saved. No external validation, approved threshold, verified guide links or target-device study. Phase 9 lacks a trigger.
- 16 unit tests passed in reports/tests.log. All 16 completed run inventories, interrupted checkpoint, 103 feature shards and review bundle verified. No new test-set scoring, paid resources, sharing, commits or scheduling changes. Plan incomplete.

#### P6-C-audit · 6h slot
P2-00 and 14 other official runs recorded in reports/comparison.md. P3-06-d100v1-s42 epoch 1 inventory and fixed-batch reload passed. No other worker or assigned Colab runtime at slot start. Free standard T4 request unsuccessful. Follow RESUME.md step 3 onward after rechecking availability. P4-01 heads remain queued.
Run python expansion.py with /tmp/diaenv/bin on PATH. reports/expansion.csv and manifests/d{50,25}-audit.csv.gz verify nested annotation IDs, image IDs, coordinates, crop names and species against D100 and reserved metadata. D50 added 2,973 crops across 43 species, D25 another 1,838 across 52. Three D25 crops lack a grouped assignment. No new trainable labels under the frozen D100 reserve policy. Audit only, no independent rehash of shared PNGs or expanded classifier. Next evaluate frozen CLS on 500 seeded 10-way development episodes with one query per species and nested 1/5/10 supports from different parents than the queries.

#### P3-00-d100v1-s42 · matched occlusion
Run HF_HOME=$PWD/data/huggingface HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 python attribution.py P3-00-d100v1-s42. See reports/P3-00-d100v1-s42/attribution.{png,csv,npz}. Rows follow gallery.csv. Columns show crop, mean absolute layer 4 response, predicted-class Grad-CAM, frozen DINOv2 last-layer mean CLS attention, and decrease in the reference model's wrong logit when replacing a 16×16 tile with image mean. Brighter values are higher within each panel. Across eight selected validation errors the average drop over all tiles was 0.181, vs 0.549 for the six highest Grad-CAM tiles and 0.716 for the six highest attention tiles per image. In 14924501 attention highlights a neighboring valve at lower left while the largest logit drop is above it. In 14870998 both highlighted sets increased the wrong logit on average when removed. These interventions can introduce artifacts. No general claim of reliance on debris. Repeat on the grouped winner once validated. Next GPU step remains RESUME.md step 3.

#### P7-P3-00-d100v1-s42 · exploratory coverage
Run python operating_points.py P3-00-d100v1-s42. See reports/P3-00-d100v1-s42/confidence/exploratory.csv. Thresholds use only known calibration score quantiles. Rejecting at or above median entropy rejected 50.26% of known validation crops. Among 5,350 accepted, 17.85% missed top 1 and 4.19% missed top 3. Unknown false acceptance was 18.12% for familiar genera and 18.39% for novel genera. At the 90th percentile those rose to 76.38% and 75.86%. Keep mandatory review. No acceptable risk target or deployment threshold chosen. Repeat after calibration of selected grouped model.

#### P6-C-dev-s42 · frozen DINOv2 episodes
HF_HOME=$PWD/data/huggingface HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python fewshot.py data/features/* uses 38 eligible development species, 1,685 crops, train parents for support and validation parents for queries. reports/P6-C-dev-s42 includes pool.csv, draws.npy (query followed by ten nested support IDs per class), episodes.csv and summary.csv. In 500 ten-way episodes with one query per class, centroid top 1 averaged 40.84%, 59.54%, 64.08% at 1/5/10 shots, with episode SD 14.92, 15.38, 14.77 pp. Top 3 reached 66.94%, 84.66%, 88.92%. Nearest example per class reached 40.84%, 56.38%, 61.98% top 1. Adding only the first novel class to all 101 D100 training centroids without retraining gave 24.80% top 1 and 41.20% top 3 on its query at ten shots. Episodes reuse specimens, so SD describes episode variation. Small candidate lists overstate practical retrieval performance. No final reserve or test scoring. Keep review mandatory. Next resume P3-06 per RESUME.md, then P4-01.

#### P4-01 probe readiness / P6-A-k5-s42
probe.py now logs head parameters, steps, peak CUDA allocation and accelerator. verify_probe.py provides fresh-process CPU replay after export per RESUME.md. Synthetic checks for both heads passed including rejection of modified logits. No trained head yet.
Run OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python nested_retrieval.py data/features/* for reports/P4-01/<cache>/nested-k5.csv and nested.png. Same grouped validation and subset IDs as centroid. Frozen CLS five-neighbor voting macro F1 rose from 23.45% at 4,137 labels to 32.46% at 41,352. Top 3 rose from 73.74% to 79.65%. Full-gallery scores agree with comparison.csv. Rare recall was lower than centroid at full size (19.98% vs 32.79%). One subset seed, no optimizer steps or additional local unlabeled examples. GPU learning curves await training.

## 6h handoff · 2026-12-16 14:51 UTC

**Resume P3-06-d100v1-s42 at epoch 2.** No assigned runtime or active training. Free standard T4 allocation failed precondition again at 14:50 UTC. Check STOP, workers, artifacts, subscription, runtimes and sessions before retrying. Follow RESUME.md steps 2–7. After restoring and verifying epoch 1 use `python3 grouped.py train --recipe P3-06 --through 2`, export and verify each epoch through 12, validate, run the paired parent comparison and then train P4-01 CLS linear and MLP sequentially.

Phase 2 including P2-00 remains verified. New development results include 64.08% ten-way ten-shot centroid accuracy, dropping to 24.80% on novel queries added to 101 D100 classes. See reports/P6-C-dev-s42/summary.csv. Matched occlusion, nested retrieval, release overlap and exploratory rejection reports saved above. All 19 tests passed in reports/tests-6h.log. Feature and episode checksums passed. No new test scoring.

Keep the assistant in review mode. Model selection, final calibration, risk agreement, external examples, guide verification and device/user evaluation remain open. Additional training depends on free compute. Keep D25 reserves sealed against training. No full-field trigger. Plan incomplete.

#### P4-01-CLS vs P3-00-d100v1-s42 · 8h slot
No active workers or assigned Colab runtime. Free standard T4 allocation unsuccessful. P3-06-d100v1-s42 inventory, epoch 1 reload and feature checksums passed. Next GPU action remains RESUME.md step 3 after inventory.
Run OPENBLAS_NUM_THREADS=1 python paired.py reports/P4-01/*/ for paired.csv. Among 10,755 validation crops, CLS k5 recovered 879 reference top-three misses and lost 1,165 hits. Relative macro F1 +3.51 pp (95% paired parent bootstrap +1.09 to +5.13), top three −2.66 pp (−5.11 to +0.59). Resampled 48 parents 5,000 times, seed 42, present labels per draw. Exploratory intervals across multiple comparisons. Repeat after grouped winner and completed CLS heads. Next save representative exploratory rejection errors.

#### P7-review-P3-00-d100v1-s42 · exploratory
Run OMP_NUM_THREADS=2 python rejection_review.py P3-00-d100v1-s42. reports/P3-00-d100v1-s42/confidence/review.png and review.csv show quartiles of entropy among each error type. Replayed 12 crops from the archive within 0.0001 entropy. At calibration median, 224 accepted known shortlists missed, 3,724 rejected known cases had correct shortlists, 56 familiar-genus and 16 novel-genus unknowns passed. coverage_by_frequency.csv shows 99/624 rare cases passed and just 47/99 included the right species vs 98.51% for accepted common cases. No deployment threshold. Repeat with selected grouped model. Free T4 still failed precondition at 16:47 UTC. Next prepare nested training comparisons.

#### P6A-00-10 and P6A-06-10 · prepared only
python learning_curve.py prepare reproduced the full training statistics, saved manifests/curve-* and reports/P6-A-design.csv. All 22 tests passed including all five reduced subsets, held-out IDs and 10% pixel statistics. 4,137 labels (minimum 4 per species), no extra unlabeled crops, 204 planned batches over 12 epochs vs 1,944 at full size. Use full training frequency bins for metrics. Scratch vs ImageNet plus rotations is a recipe comparison. After P3 and P4-01 transfer learning_curve.py and both curve-10 files with RESUME.md step 3 inputs. Run python3 learning_curve.py train --recipe P6A-00-10 --through 1 then export and verify per epoch through 12, validate and repeat for P6A-06-10. Reuse P3 controls for 100%. No GPU results yet.

#### P4-02 / P4-04 / P4-05 · matched input readiness
OMP_NUM_THREADS=2 python architectures.py check verified random CPU forward and state replay on two training crops for ConvNeXt-Tiny, EfficientNet-B0 and ResNet-50. See reports/P4-readiness.json. No pretrained weight loading, T4 memory check or accuracy results. Use only after grouped comparison and P4-01 justify further candidates. Copy architectures.py with RESUME.md step 3 inputs. Start python3 architectures.py train --recipe P4-02 --through 1 then use architectures.py for verify, train through 12 with per-epoch export and validate. Same grouped 96 px input, ImageNet V1 initialization, quarter turns and optimization as P3-06. Native resolution would require a separate study.

#### P8-review-v1-P3-00-d100v1-s42 · local CPU only
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python benchmark_preview.py data/review-v1-P3-00-d100v1-s42 verified 13 files and exact shortlist outputs for 31 grouped validation crops (seed 42) from a fresh process. See reports/P3-00-d100v1-s42/preview_cpu.{csv,json}. Launch to first result 2.71 s including imports and reload. Next 30 warmed reads and predictions median 23.01 ms, p95 31.32 ms. Peak worker RSS 744.30 MiB. Filesystem cache not cleared. Excludes reference search and HTML. Repeat on actual device with selected model and measure the complete workflow separately. No independent device or user data. T4 request failed precondition at 16:49 UTC.

#### P5-D-P3-00-d100v1-s42 · development mapping audit
python hierarchy.py P3-00-d100v1-s42 saved reports/P3-00-d100v1-s42/hierarchy.{csv,json}. Training labels map consistently to 37 supplied genera and seven types across validation. Pantocksekiella ocellata vs supplied genus Pantocsekiella affects 78 training and three validation records. Prefix and metadata grouping give identical aggregate accuracy. No synonym edits. Of 4,111 CPU species errors, 1,576 were within genus. Summing temperature-scaled probabilities by genus changed 625 predictions, fixing 207 and losing 205 (76.43% to 76.45%). Type accuracy 83.56% to 83.49%. No basis for automatic genus fallback. Obtain expert taxonomy review before multitask supervision. Resume P3-06 epoch 2 per RESUME.md.

## 8h final handoff · 2026-12-16 16:51 UTC

**Next run is P3-06-d100v1-s42 epoch 2.** Phase 2 including P2-00 is complete. No training worker or assigned Colab runtime at handoff. Free standard T4 requests failed precondition. Check STOP, workers, artifacts, free subscription and sessions, then follow RESUME.md steps 2–7. Restore verified epoch 1 and run `python3 grouped.py train --recipe P3-06 --through 2`. Verify and export each epoch through 12, validate, run shift.py and then P4-01 linear and MLP sequentially.

Frozen CLS k5 gained 3.51 pp macro F1 over P3-00 but lost 286 net top-three hits. The exploratory entropy rule retained 99 rare cases, only 47 with a correct shortlist. Keep mandatory review. Local export matched 31/31 original predictions. Matched CNN and reduced-label runners prepared only. All 23 tests, 17 run inventories including the partial run, feature checksums and reports/8h.sha256 passed. No new test scoring.

Plan incomplete. Grouped selection and final calibration await training. Expert taxonomy and mask review, risk agreement, representative microscope data, permissions, verified guide links and target-device/user evaluation remain open. No Phase 9 trigger. No completion marker.

## Continuation update · 2026-12-17

ConvNeXt + three-seed DINOv2 CLS-MLP equal-weight temperature-scaled blend evaluated on grouped validation: 79.18% top-1, 94.42% top-3, 54.60% macro F1, 67.95% rare top-3. Paired parent-bootstrap 95% intervals over ConvNeXt alone: macro F1 +0.41 to +3.39 pp, top-3 +0.38 to +1.22 pp. Reports: `reports/convnext-blend.csv` and `reports/convnext-blend/`. Validation model selection only; final test remains sealed.

Exported private local bundle `data/review-convnext-v1` (~1.23 GB). SHA256 manifest regenerated after updating `MODEL_CARD.md`. Fresh CPU process loaded the bundle and ranked a known grouped-validation crop (correct species at rank 2). Local HTTP preview returned five choices to a valid local POST and rejected an untrusted Origin with 403. Server remains loopback-only and all results require expert review. No independent microscope evaluation or redistribution permission.

P4-03 DeiT-Small readiness: pinned 88 MB weights and CPU forward check passed for scratch and pretrained variants, but neither was trained. Colab spec listed standard T4 as eligible; `list_runtimes` was empty, and both attempts to create a runtime failed at connector transport. Runpod had no active Pod. Paid compute cap remains $5 and further Pod creation must follow a live price read and explicit go. Resume at the provider-aware P4-03 runner; see the newest section of `PLAN.md` and top of `RESUME.md`.

### P4-03 · DeiT-Small · 2026-12-17

Corrected matched runs completed on Runpod A40 in CA-MTL-1 at batch 128, 96 px, 12 epochs. Scratch: best epoch 11, 2.96% macro F1, 27.17% top-1, 44.70% top-3. ImageNet-initialized: best epoch 11, 46.10% macro F1, 73.36% top-1, 90.80% top-3, 94.78% top-5, 37.40% rare recall. Both peaked below 1.69 GB GPU memory. Local CPU fixed-batch reload checks passed; see `reports/grouped-models.csv` and `data/runpod-p306/runs/P4-03{a,b}-d100v1-s42`.

The first wrapper revision incorrectly initialized both variants with pretrained weights. Its outputs were quarantined; the corrected loader gates checkpoint loading on `init == imagenet` and the CPU check asserts distinct outputs. The paired runs above are the only valid comparison. DeiT-Small ImageNet did not significantly differ from grouped ResNet-18 and remained below ConvNeXt-Tiny.

Temporary A40 Pod and 10 GB network volume were deleted after export; `list_pods` and `list_network_volumes` returned empty. Runpod balance decreased from $19.5594 to $19.2530, about $0.3064 used. User's total paid-work cap was $5. Final test and D25 reserve remained sealed.

### Selected ConvNeXt attribution · 2026-12-17

Completed exploratory attribution on eight validation-selected ConvNeXt errors with the fixed grouped split. See `reports/P4-02-d100v1-s42/attribution.{png,npz,csv,json}`. Mean target-logit drop from replacing the six highest-scoring regions: ConvNeXt Grad-CAM 0.541, DINOv2 attention 0.371; all 36 tiles 0.145; maximum individual tile 1.859. 53.8% of tile replacements lowered the wrong-class logit. This covers the ConvNeXt branch only, not fused predictions. Selection on validation and perturbation artifacts limit interpretation; no causal or general morphology claim. Next: blinded expert review of representative correct/confused/low-confidence crops and remaining risk/device gates. Test and D25 reserve remain sealed.

### 2026-12-17 · Local shortlist study

See [results](../reports/convnext-blend/shortlists/README.md). Adaptive entropy display reached 97.02% known shortlist coverage with 3.71 visible choices. Keep review mandatory. Offline blind panel prepared in data/blind-review-v1. Expert results pending. Local CPU median 119 ms including reference lookup. No GPU or paid resources used in this step. Follow the top of RESUME.md for the next independent P5-C experiment. Keep grouped test and final unknown reserve sealed.

### 2026-12-17 · P5-C checkpoint after both exports

The 160 and 224 px ConvNeXt runs completed all 12 epochs. See [results](../reports/P5-C/README.md) and the top of [RESUME.md](../RESUME.md). The leading 224 px checkpoint achieved 58.02% macro F1 and 95.08% top-three. Both archives and fixed-batch replays verified. The temporary A40 and volume were deleted. Estimated GPU cost $0.24. Next run resolution_cpu.py 224 then resolution_blend.py 224 locally. The 160 px blend is already scored. Keep the existing 96 px preview and blinded panel separate. Grouped test and D25 final reserve remain sealed.

### 2026-12-18 07:01 UTC · Active interactive baseline batch

User authorized paid RunPod experiments in this session. Pod lgust5rmmew1yk with network volume 1uvmtl4n9f in CA-MTL-1, A40 $0.59/hour, automatic stop 10:35 UTC. Local CPU B1 running. B2/B3 and reference seeds in the GPU queue. See [protocol](../reports/baselines/protocol.md). Watch for exported runs under data/baselines/runs and verified logs in reports/baselines. Check active processes, lock and provider state before resuming. Do not duplicate runs. Preserve grouped test and D25 final reserve.

### 2026-12-18 07:34 UTC · B1 and B2 complete

[CPU and transformer results](../reports/baselines/README.md). Four transformer archives verified locally, fixed-batch CPU reloads passed. B3 focal loss is running, followed by balanced sampling, contrast, and the ConvNeXt reference seeds 43 and 44. The 96 px review package is unchanged.

### 2026-12-18 08:40 UTC · Reference instability

All nine initial exports verified. B3 focal reached 57.75% macro F1, balanced sampling 56.87% and contrast failed at 0.34%. Plain cross-entropy seeds 43 and 44 also failed at 0.34%. Preserve these results in all comparisons. Same Pod now replicating focal and DINOv2 full and testing 0.0003 cross-entropy on three seeds. Stage 2 inputs isolated locally, no SSL training yet.

### 2026-12-18 11:02 UTC · start

No STOP, current launcher owns overnight lock, no Colab runtime, prior baseline Pod EXITED with existing 10 GB volume. No new charges initiated. Original Colab P3-06 at epoch 1 preserved, Runpod 12/12 verified. Eleven baseline inventories verified. Recomputed [grouped scores](../reports/baselines/scores.csv) including B3-Focal 43/44, both collapsed. Recover prior B2-Full and B3-Stable work before any repeats. Keep test and D25 reserve sealed.

### 11:07 UTC · recovery

A40 recovery worker, $0.59/h, 11:03:59–11:05:57 UTC including setup and transfer, provider stop set 11:33:53. About 25 s start/connect and 85 s for ~2.06 GB of exports and checks. Training 0 s, estimated $0.020 including disk. One earlier refused placement, no duplicate Pod. Termination confirmed. Existing stopped interactive Pod and 10 GB volume preserved, storage $1.40/month. No other workers. 26 tests passed and feature, 224 px and transfer inputs match hashes. B2-Full 43/44 and B3-Stable 42/43 CPU replay passed. B3-Stable 44 needs original CUDA replay after 1 of 1,616 CPU discrepancies. Use the staged verify parts, run stable_trial.py verify --recipe B3-Stable --seed 44, then baseline_report.py. No training to repeat.

### 11:09 UTC · B4 decision and transfer staging

[Results](../reports/baselines/README.md). All 16 inventories pass. 15 verified replays, CE 0.0003 s44 also failed strict replay on the free T4 by one logit. Keep isolated until A40 verification, preserve tolerances. Provisional primary B3-Stable seed 42, low-cost P4-02. Free T4 assigned ~11:07:47. Pilot runner staged via transfer_stage.py, view and export handshake tested. B at 10% reuses P6A-06-10. Next B probe, D SSL with epochs 6 and 12 saved, probes then fine-tuning.

### 11:11 UTC · SSL-D underway

[Protocol](../reports/transfer/protocol.md), [exports](../reports/transfer/exports.jsonl). B probe metrics and neighbor IDs verified. First D epoch verified, 22.51 s training and 6.70 s export. Automatic train/export acknowledgement active. Wait for D 6/12 probes and 12/6 fine-tunes. Use the latest verified export before restarting any stage.

### 11:16 UTC · halfway and source audit

SSL-D halfway exported and verified, including encoder-6.pt. See [microscopy decision](../reports/transfer/microscopy.md). Keep the original D runner pinned. Next stage C/E with a shared halfway checkpoint, A and F controls. No aggregate CytoImageNet training. Check exports.jsonl and current T4 before launching.

### 11:19 UTC · D probes verified

SSL-D 12/12, 297.11 s, both encoders and optimizer/RNG checkpoint verified locally. The frozen probe lost 1.68 macro F1 points vs B. T-D-12 then T-D-6 fine-tuning with the same 4,137 labels. Continue from the latest SHA256 entry in reports/transfer/exports.jsonl, skip any completed stages. Stage microscopy with microscopy_runner.py and brightfield_stage.py, use only the audited 1,393 inputs.

### 11:22 UTC · D vs B

T-D-12 completed and verified, 24.51% macro F1 vs B 27.22%. No repeats. T-D-6 is the next export. Same T4 has sequential C/E and A/F jobs queued, one process at a time. CPU calibration of B3-Stable seed 42 started at 11:20 with two low-priority threads. No changes to preview.

### 11:25 UTC · D-half verified

T-D-6-d100v1-s42 completed 12/12, 31.38 s, no skipped steps. CPU replay passed. One chunk failed SHA256 at epoch 3 and passed on re-export before advancement. Both D schedules below B on macro F1. Next C pretraining, shared halfway probe, E from C half.pt, probes then E/C tuning. Continue checking local STOP and acknowledgements.

### 11:28 UTC · P4-07 pending

See [checkpoint screen](../reports/transfer/mae.md) for the six-head ViT-S/16 matching requirement. No new transformer run. Continue the current C/E pilot.

### 11:30 UTC · shared state verified

SSL-C epoch 6 complete. First six epochs took 154.43 s on T4, one skipped update. E must start from data/transfer/runs/SSL-C/half.pt. The queue is continuing C, then the shared probe and E. No new allocation.

### 11:33 UTC · SSL-C verified

SSL-C 12/12, 307.42 s including shared state. C-half probe down 5.07 pp macro F1 vs B. E must reuse C's first six epochs. Queue next E-12 probe, C-12 probe, E and C fine-tunes.

### 11:37 UTC · E pretraining verified

SSL-E 12/12 complete, one AMP skip inherited from C. Frozen scores C 9.74%, E 10.70% macro F1. Both probe exports and metadata verified. E fine-tuning then C. A and F continue on the same T4.

### 11:40 UTC · free T4 recovery

First Colab runtime disappeared after T-E-12 epoch 7. Confirmed empty provider inventory. Second free T4 provisioned at ~11:40:14 UTC after local replay and state checks. Transfer only pilot inputs, C and E final encoders and T-E-12 epoch 7. Resume with tune-E-12 tune-C-12 then probe-A-0 tune-A-0 pretrain-F-12 probe-F-12 tune-F-12. No need for more C/D/E pretraining.

### 11:45 UTC · E complete

T-E-12 exports 8–12 and final validation passed after transfer to matching free T4, staged upload ~134 s. E vs D macro F1 interval crosses zero. C tuning next, followed by A and F. B3-Stable CPU FP32 inference and [calibration curves](../reports/B3-Stable-d100v1-s42/confidence/curves.png) finished, 15-bin ECE 7.93% to 1.50%. No acceptance decision.

### 11:45 UTC · CPU deployment check

[New model-specific results and review cases](../reports/baselines/README.md#p7--calibration-of-the-provisional-primary). FP32 checks passed, 93/396 unsupported short lists. Keep private preview unchanged and thresholds exploratory. T-C-12 exports continuing.

### 11:48 UTC · C complete

Verified T-C-12 incl. validation and best CPU replay. Retried incomplete chunk during epoch 5 before advancing. Next A scratch control and F without ImageNet. Use existing runtime and verified code.

### 11:51 UTC · matched A complete

T-A-0 passed CPU replay and metric checks. B−A +17.43 pp. SSL-F from random initialization next. Preserve the 12-epoch history and both staged encoders, export the F probe before T-F-12.

### 11:57 UTC · F checkpoint recovery

Second Colab runtime disappeared (~16 min total). SSL-F through epoch 7 verified incl. optimizer/RNG, half encoder and code hashes. Matching T4 provisioned at ~11:56:55. Resume pretrain-F-12 probe-F-12 tune-F-12 from latest verified state. All other paths complete.

### 2026-12-18 16:33 UTC · Post-run check

The 03:00 Pacific job stopped at 04:06 Pacific due to the Codex usage limit. SSL-F epoch 12 and probe-F-12 exported before interruption. No usable T-F-12 export. See [handoff](../RESUME.md). No Colab runtime listed. Verified 112 local checkpoint file hashes across 16 baseline runs. B3-Stable seed 44 remains excluded pending numerical replay. Removed the original stopped Pod lgust5rmmew1yk and volume 1uvmtl4n9f after verifying the local copies. Both RunPod inventories empty. Balance $16.7883 vs $18.9976 before interactive training, a decrease of $2.21 including overnight recovery and storage. The one-shot cron entry removed itself.

### 2026-12-18 16:47 UTC · All pending exports and replays verified

Completed tune-F-12 on a free T4 using the verified SSL-F encoder and matching PyTorch 2.14.1 environment. Final export inventory 4115b0f9ff48… verified with transfer_check.py via transfer_summary.py, CPU replay and grouped validation. [Six-path report](../reports/transfer/README.md). A40 Pod ze2tf2xtkvgkco at $0.59/hour reproduced all seed 44 logits exactly with unchanged tolerance. No persistent volume used. [Updated baseline report](../reports/baselines/README.md). Pod terminated and free T4 released. Provider inventories empty. RunPod balance $16.7883 to $16.7707, about $0.02 for this follow-up. No further jobs scheduled. See [handoff](../RESUME.md).

### 2026-12-18 17:09 UTC · Larger plankton experiment in progress

Interactive training on RunPod qf59qc4nta24k4, one RTX 6000 Ada at $1.09/hour, US-WA-1. Standard network volume 0gk11mw8on mounted at /workspace, 10 GB at $0.09/GB-month. Automatic stop 21:00:48 UTC. Earlier unplaced A40 left no volume. See plankton_queue.py for the job list, /workspace/training.log and /workspace/local.log for progress, and reports/plankton/*.receipt for verified local exports in data/plankton/stage/runs. A local monitor holds overnight/lock. Never duplicate this worker. If interrupted recover /workspace/runs from this volume before removal. Verify all exports and terminate both resources. Early launch error in staged phase2.py fixed before training. The first ResNet control has verified output. Keep final sets sealed.

17:19 UTC · User requested stop. All work saved locally. Pod qf59qc4nta24k4 and volume 0gk11mw8on deleted, inventories empty. See [handoff](../reports/plankton/RESUME.md).
