**Paused 2026-12-18 · [Plankton experiment handoff](reports/plankton/RESUME.md)** — ConvNeXt epoch 8/12 saved. Resume this before scaling.

# Diatom identification · Implementation and experiment plan

Updated 2026-12-18 · [Baseline results](reports/baselines/README.md) · [10% transfer pilot](reports/transfer/README.md) · [Handoff](RESUME.md)

**Stages 1 and 2 complete for the planned small-model screen.** All 16 B2–B4 runs and all six pretraining paths have verified results. The next research step is the [scaling shortlist](#3-select-directions-and-study-scaling). No scaling runs have started. Keep grouped test and final D25 reserve sealed.

Build an identification assistant for a single cropped microscope image. Return a ranked shortlist of species, similar labeled specimens, and a warning when the evidence is weak. The first practical test is whether the correct species appears in the top three for an independently collected specimen.

Use this file as the project log. Check off work when the evidence is saved, record failed experiments too, and leave a specific next run at the top. All unchecked tasks are proposals. Follow the [research sequence](#research-sequence) below when choosing work. The numbered phases organize topics, and dated handoffs record earlier states.

[Resume steps](RESUME.md) · [Phase 2 comparison](reports/comparison.md) · [Grouped errors](reports/convnext-blend/shortlists/miss_pairs.csv) · [Calibration curves](reports/convnext-blend/confidence/curves.png) · [Model card](MODEL_CARD.md)

## Roadmap

| Phase | Work | State | Decision |
|---|---|---|---|
| 1 | Audit D100 and train three baselines | Complete | Use ResNet-18 as the reference |
| 2 | Make runs reproducible and test three interventions | Complete | Which changes improve validation macro F1? |
| 3 | Evaluate source shift and inspect errors | Grouped comparison complete | Expert review and new microscope data pending |
| 4 | Compare pretrained architectures and frozen features | P4-01 through P4-06 complete | ConvNeXt-Tiny at 224 px leads. The existing preview uses the 96 px blend |
| 5 | Study morphology, invariance and fine detail | Rotation, taxonomy and resolution studies complete | Masks, scale and multitask learning remain open |
| 6 | Study label efficiency and rare species | Partial | Six-path 10% pretraining pilot, nested retrieval and few-shot episodes complete |
| 7 | Calibrate confidence and detect unfamiliar inputs | Development analysis complete for the blend and B3-Stable seed 42 | All predictions require review. Acceptance criteria pending |
| 8 | Package and evaluate a working assistant | Private preview and blinded panel ready | Independent human and device results pending |
| 9 | Locate specimens in full microscope fields | Optional | Is automatic cropping worth labeling masks? |

## Research sequence

| Order | Status | Decision before moving on |
|---|---|---|
| 1. [Finish small-model baselines](#1-finish-small-model-baselines) | Complete | Use the lower-rate ConvNeXt-Tiny at 224 px and keep P4-02 at 96 px as the inexpensive fallback. |
| 2. [Compare pretraining paths](#2-compare-pretraining-paths) | Six-path pilot complete | Direct ImageNet transfer leads at 10% labels. Defer full-label SimCLR expansion under this recipe. |
| 3. [Select directions and study scaling](#3-select-directions-and-study-scaling) | Shortlist ready, no training started | Test ConvNeXt depth first. Study μP separately across fixed-depth CNN widths. |

### 1. Finish small-model baselines

The [resolution study](reports/P5-C/README.md) is complete. ConvNeXt-Tiny at 224 px achieved 58.02% macro F1, 95.08% top-three accuracy and 75.48% rare top-three accuracy on grouped validation. The 224 px blend gained three top-three hits overall but lost 26 on rare species. [B1–B4 results](reports/baselines/README.md) favor standalone ConvNeXt with initial learning rate 0.0003 over the original 0.001 recipe, which failed on two seeds. The lower rate averaged 58.19% macro F1 and 95.46% top-three across seeds 42–44. Full DINOv2 averaged 57.53% and 94.64%.

- [x] **B1 · Finish the current comparison.** Score the 224 px checkpoint on local CPU, fit temperatures on calibration data, and compare it alone and with the existing three frozen DINOv2 heads. Use the 96 and 160 px results as references. Include unfamiliar-species errors, shortlist length, latency and memory.
- [x] **B2 · Give small transformers a matched comparison.** Repeat the supervised ImageNet DeiT-Small run at 224 px. Compare against its 96 px run and 224 px ConvNeXt-Tiny. For P4-06, start from the same downloaded DINOv2-S checkpoint and compare frozen, partial and full supervised fine-tuning. Consider LoRA if memory or cost limits full tuning. These baselines reuse existing weights without an additional pretraining stage.
- [x] **B3 · Address observed errors.** Compare plain cross-entropy, focal loss and balanced sampling separately on the same small backbone. Choose one additional augmentation from P5-A based on the error review. Evaluate genus supervision from P5-D if the mapping is reviewed. Track rare Sellaphora misses and common-species regressions. Record any label-dependent work that must wait.
- [x] **B4 · Close the baseline study.** Consolidate the grouped results, including failed runs. Repeat the reference and promising finalists with seeds 42, 43 and 44 where feasible. Select a primary and lower-cost recipe, document the tradeoffs and freeze the comparison protocol. Keep the older official-split scores separate.

**Decision record.** See the [baseline report](reports/baselines/README.md) and [protocol](reports/baselines/protocol.md) for the selected checkpoints, data and transform fingerprints, tuning budget and tradeoffs. Keep independent microscope evaluation and the optional segmentation project separate from this decision.

### 2. Compare pretraining paths

**Hypothesis.** Starting from general visual features, then learning from microscopy, then from diatoms could improve recognition of subtle outlines and textures. The intermediate stage could also teach irrelevant staining or imaging cues, or erase useful features. The decisive comparison is whether microscopy adds value over spending the same compute directly on diatoms.

For the proposed full path, initialize from ImageNet, continue self-supervised learning on general microscopy, continue on unlabeled diatom crops, then fine-tune on labeled diatom species. Carry the encoder weights forward at each transition. Replace task-specific heads as needed. Save the encoder, optimizer policy, input normalization and data provenance at every boundary.

#### Data and leakage controls

- [x] Start with the 41,352 grouped training crops and hide species labels during self-supervised learning (SSL). In the 10% label experiment only 4,137 of those crops supply supervised labels. Report the number of distinct images separately from the number of labels.
- [x] Evaluate [CytoImageNet](https://github.com/stan-hua/CytoImageNet) as a candidate microscopy source. Audit modality, magnification, contrast, licensing and overlap. Prefer microscopy resembling the intended brightfield images. Compare supervised cell classification with microscopy SSL separately if useful labels exist.
- [ ] Treat additional unlabeled diatoms as a separate data expansion experiment. Audit genus-only records, new collections and possible full-field crops by parent, specimen and duplicate image. D50 and D25 overlap D100. Count only eligible new images. Exclude calibration, validation, test and reserved unknowns from all feature learning. Document external checkpoint training data and any uncertain overlap.

#### Controlled comparison

Use one compatible small encoder, one SSL objective and identical downstream training settings within each comparison. All rows end in the same supervised diatom task. A and F start from random weights. B through E start from the same ImageNet checkpoint.

| ID | ImageNet initialization | Microscopy SSL | Diatom SSL | Question |
|---|---|---|---|---|
| A | No | No | No | How well do labels alone work? |
| B | Yes | No | No | What does ordinary supervised transfer buy us? |
| C | Yes | Yes | No | Does general microscopy help beyond B? |
| D | Yes | No | Yes | Does direct diatom adaptation help beyond B? |
| E | Yes | Yes | Yes | Does the intermediate microscopy stage help beyond D? |
| F | No | No | Yes | Does starting from ImageNet help relative to diatom SSL alone? Compare D with F. |

- [x] **Pilot.** Reuse A and B only if the architecture, training recipe and split match. Start with B versus D on the nested 10% labels. Complete the six comparisons at small scale before choosing which paths deserve full-label confirmation. Prioritize D versus E for the staged-pretraining hypothesis.
- [x] **Control training cost.** Give C, D, E and F a common budget of additional SSL updates at fixed batch size, input resolution and objective. Initially divide E equally between microscopy and diatoms. Compare E with D using the full budget on diatoms. Save D at the halfway point to distinguish stage length from data choice. Report measured GPU time, examples seen and cost. If E wins, consider reversing the stage order under the same budget.
- [ ] **Separate objective from data.** Use P6-B for the objectives. Start with a small contrastive or teacher–student pilot. For P4-07 compare ImageNet MAE and supervised ImageNet weights on a matched ViT, then assess continued masked reconstruction on diatoms. If a compatible small checkpoint is unavailable, defer the larger variant to stage 3. Do not attribute changes across different backbones solely to pretraining.
- [x] **Measure transfer after each stage.** Fit a frozen linear probe using the same labeled subset, inspect retrieval and embedding collapse, then fine-tune with the same label IDs and schedule. Compare 10% and 100% labels for promising paths and their controls. Check whether any advantage survives full supervision and whether an extra stage causes negative transfer.
- [x] **Close the pretraining study.** Save paired changes for B−A, C−B, D−B, E−D and D−F. Record which stages earned their extra compute. A simpler path can advance if the more complex path fails to improve the target metrics.

**Decision after the [six-path screen](reports/transfer/README.md).** On the same 4,137 labels, direct ImageNet transfer led at 27.22% macro F1. The full microscopy → diatom sequence scored 23.77%, and diatom SSL from random initialization scored 8.82%. No additional stage improved both primary and shortlist metrics. Do not spend a full-label run on the current SSL variants. The archived P3-06 control reached 45.55% with all labels. This comparison changes the number of labeled examples and supervised updates. The single microscopy source and seed limit generalization. A [matched MAE comparison](reports/transfer/mae.md) remains deferred.

Background reading includes [hierarchical pretraining](https://arxiv.org/abs/2103.12718) and [MAE pretraining on diatom images](https://pmc.ncbi.nlm.nih.gov/articles/PMC12002600/). The latter used a different 37-class task. Its results motivate the experiment and do not establish expected D100 performance.

### 3. Select directions and study scaling

**Proposed next experiments after reviewing both result tables.** These are future study designs. No jobs are queued.

1. **ConvNeXt-Tiny → Small at 224 px.** Test extra depth using matched ImageNet weights, batch size, schedule and input resolution. Compare against B3-Stable with the lower learning rate. Start with one 12-epoch seed 42 screen. If macro F1 improves without a drop in rare top-three, repeat seeds 43 and 44 and compare at matched compute. Stop on collapse or a failed screen.
2. **DINOv2-S/14 → B/14.** Full tuning was the strongest replicated transformer. Test whether a larger capacity closes the rare-species gap. Keep the checkpoint family, patch size, input resolution, head and tuning schedule fixed. Use the same one-seed screen and two conditional repeats as for ConvNeXt. Compare against B2-Full, including compute and memory.
3. **Independent μP study.** Keep the width study separate from pretrained model comparisons. Start with three learning rates per arm at width 32, deciding the transfer rates before wider results. Test the same grid at 64 and 128. Proceed to 256 only if activation and update checks pass and the smaller widths support transfer. See the controls below.

#### Model size and performance

- [ ] **Convolutional models.** If ConvNeXt remains competitive, compare Tiny with Small to study extra depth, then Small with Base to study extra width. The [ConvNeXt architecture table](https://arxiv.org/abs/2201.03545) shows why Tiny to Small cannot isolate width.
- [ ] **Transformers.** If a transformer path earns a place, compare compatible Small and Base variants with the same patch size and pretraining objective. Consider ViT-Large or MAE ViT-Large only if the smaller comparison justifies its cost. Record differences in upstream training data or recipes when matching is impossible.
- [ ] **Separate scaling variables.** Change model capacity while holding input resolution, labels, augmentation and effective batch fixed. Report equal-update and equal-compute comparisons separately. Use the existing resolution and label curves to investigate interactions later. Save parameter counts, train–validation gaps, peak memory, throughput, latency and cost per point gained.

#### μP and hyperparameter transfer

[Maximal update parameterization (μP)](https://arxiv.org/abs/2203.03466) aims to stabilize useful hyperparameters across widths. The transfer target here is the learning rate and related tuning choices. Encoder weights are carried between pretraining stages in stage 2. For the width study, initialize each model independently under its assigned parameterization.

- [ ] **Choose a controlled family.** Use a small CNN with fixed depth, kernels, downsampling and channel ratios. Vary the base width over 32, 64, 128 and 256. Keep the input channels and 101 output classes fixed. Use conventional fine-tuning for downloaded models unless their parameterization and scaling rules are known to be compatible.
- [ ] **Implement two arms.** Compare standard parameterization with μP. Record the base and delta shapes, initialization, readout scaling and optimizer-specific learning-rate rules using the [μP reference implementation](https://github.com/microsoft/mup). Check per-layer activation and update magnitudes across widths before interpreting the sweeps.
- [ ] **Tune small, predict large.** Give both arms the same search budget. Sweep a common log-spaced learning-rate grid at widths 32, 64 and 128, expanding it symmetrically if an optimum lies at an edge. Choose each arm's transfer rate from width 32 before inspecting wider results. Use 64 and 128 to assess stability. Run width 256 at the transferred rate first, then run a separate target-width sweep to measure the gap to its best observed rate.
- [ ] **Evaluate transfer and scaling separately.** Plot validation loss and macro F1 against learning rate for each width, and plot performance against parameter count and GPU time. Report the transferred-rate performance gap, tuning runs saved, divergence and seed variation. A stable learning rate can reduce tuning cost even when extra capacity produces little gain.
- [ ] **Decide what carries forward.** Apply μP to a shortlisted family only if the width study supports transfer and the model can use the same parameterization. Document any depth or architecture changes separately. Select the final candidate with its calibration and review policy before opening the final evaluation sets.

### Shared evidence for all three stages

Keep the grouped D100 split and identical specimen IDs for paired comparisons. Rank by validation macro F1, then inspect top-three accuracy, rare top-three accuracy, per-class recall, confidence calibration, unfamiliar-species errors and compute. Report differences in percentage points with paired parent-bootstrap intervals and show seed variation separately. Fit temperatures on the calibration partition. Keep newly collected external evaluation data independent of tuning. Log failed trials, costs and checkpoint locations in the experiment log.

## Scientific questions

1. **Architecture and optimization.** How much do locality, weight sharing, residual connections, attention and pretrained features contribute under matched conditions?
2. **Morphology.** Can we improve recognition by preserving physical size, encoding rotation symmetry or supervising genus alongside species?
3. **Generalization.** How well does performance transfer to different source slides, microscopes and species absent from training?

## Phase 1 · Completed baseline

- [x] Download the [Kaggle archive](https://www.kaggle.com/datasets/michaelkloster/ude-diatoms-in-the-wild-2024) and select D100.
- [x] Decode all D100 PNGs, check filenames against split metadata and check for identical decoded images. No exact duplicates found.
- [x] Count species, inspect source overlap and save [counts.csv](counts.csv).
- [x] Train the MLP, small CNN and ResNet-18 from scratch on a Tesla T4.
- [x] Select by validation macro F1, evaluate on the official test set and verify that each checkpoint reloads in Colab.
- [x] Save [results.json](results.json), [training script](phase1.py), [Colab notebook](phase1.ipynb) and [summary](README.md).

**Artifact gap** — The archive and weights were temporary Colab files. Their availability is unconfirmed. Local files contain metrics and code. Recover any surviving weights if available, otherwise regenerate only the runs needed. The script downloads the archive and evaluates the test set on every run. Preserve it as the historical record and separate those steps for future experiments.

### Data and scope

| Collection | Images | Species | Intended use |
|---|---:|---:|---|
| Full UDE collection | 83,570 | 542 identified to species | Includes 9,160 genus-only examples |
| D25 | 72,405 | 196 | Later rare-species evaluation |
| D50 | 70,567 | 144 | Later paper comparison |
| D100 | 67,594 | 101 | Current closed-set task |

D100 counts are verified locally. Other collection sizes come from the [dataset paper](https://academic.oup.com/gigascience/article/doi/10.1093/gigascience/giae087/7912108). These subsets overlap. Never concatenate them as independent examples. The downloaded Kaggle archive was 4,968,458,460 bytes. D100 entries totaled 1,522,402,325 bytes.

| D100 split | Crops | Source image IDs | IDs also present in training |
|---|---:|---:|---:|
| Train | 40,526 | 308 | 308 |
| Validation | 13,531 | 303 | 303 |
| Test | 13,537 | 300 | 300 |

The median species has 234 images across splits. Counts range from 102 to 15,573. *Achnanthidium minutissimum* alone accounts for 3,115 of 13,537 test crops. Always guessing it yields 23.01% accuracy. Source overlap means different crops can share preparation or imaging conditions. An image ID can represent only a section of a slide.

### Reference recipe and results

- Convert to grayscale, fit within 96 × 96 without changing aspect ratio and pad with that crop's mean intensity. Normalize using the training set. No augmentation.
- Seed 42, batch 256, mixed precision, AdamW, initial learning rate 0.001, weight decay 0.0001, cosine decay over 12 epochs, unweighted cross-entropy.
- MLP uses 512 and 256 hidden units, ReLU and 0.3 dropout. CNN uses four convolution, BatchNorm, ReLU and max-pooling blocks with 32–256 channels and global average pooling. ResNet-18 uses a single-channel 3 × 3 stride-2 stem without initial max pooling.

| Model | Selected epoch | Validation macro F1 | Test macro F1 | Test top 1 | Test top 3 | Recorded seconds |
|---|---:|---:|---:|---:|---:|---:|
| MLP | 11 | 7.08% | 6.71% | 31.14% | 50.32% | 7.36 |
| Small CNN | 12 | 32.61% | 32.66% | 60.32% | 81.66% | 111.78 |
| ResNet-18 | 12 | 47.13% | 47.33% | 67.85% | 87.84% | 424.13 |

Recorded seconds cover training, validation and saving weights, excluding data preparation and final test inference. These are single-seed observations. Both convolutional models peaked in the final epoch, which motivates a longer schedule. Their architectures differ in several ways, so this comparison cannot isolate the effect of skip connections.

## Phase 2 · Reproducible training and first ablations

### P2-00 · Implement the runner and reproduce ResNet-18

- [x] Separate archive acquisition, manifest construction, training, validation, final evaluation and inference. Reuse a verified archive and record its SHA-256.
- [x] Join annotations and paths one-to-one. Save specimen ID, filename, image ID, available slide or sample key, genus, species, morphology, native dimensions, annotation geometry, split and pixel hash. Audit missing and inconsistent labels.
- [x] Save the ordered label map, split checksum and normalization statistics. Cache resized images by preprocessing version. Stream minibatches for larger resolutions if GPU memory is tight.
- [x] Implement a config-driven model factory with separate options for architecture, initialization, stem, normalization, optimizer, augmentation and loss. Keep the Phase 1 recipe as the default control.
- [x] Seed Python, NumPy, PyTorch and workers. Record package versions, hardware, precision and batch size. Give the sampler its own generator so different model initializations can share batch order.
- [x] Verify a tiny batch can be overfit with regularization disabled. Inspect a labeled image grid before and after transforms, including long narrow specimens and rare classes.
- [x] Save the last resumable state and the best validation checkpoint. Include optimizer, scheduler, scaler, RNG states and epoch in the resumable state. Verify reload by comparing predictions on a fixed evaluation batch.
- [x] Export results off the temporary runtime. Verify checksums and reload the exported best model in a fresh process. Keep large datasets and checkpoints out of source control.
- [x] Rerun the control. Investigate a discrepancy over one percentage point from 47.13% validation macro F1 before crediting changes to a new method. This is a debugging threshold, not a significance test.

Proposed layout for new work, leaving Phase 1 intact:

```text
configs/                     one resolved configuration per recipe
src/diatoms/                 data, transforms, models, training, metrics, inference
tests/                       split integrity, transforms, metrics, checkpoint reload
manifests/                   versioned split and label maps
runs/<run-id>/               config, environment, curves, predictions, weights
reports/                     comparisons, error galleries, calibration plots
```

### P2-01 through P2-06 · Run in order

Use the same D100 validation set throughout this phase. Start with seed 42. Compare each intervention to the specified control, keeping other settings fixed. A proposed run ID identifies the recipe. Append split version and seed to identify individual runs.

| ID | Control | Change | Primary check |
|---|---|---|---|
| P2-01 | P2-00 | Extend cosine schedule to 30 epochs | Does validation F1 keep improving? |
| P2-02 | P2-00 | Uniform random quarter-turns during training | Does orientation robustness improve? |
| P2-03 | P2-00 | Cross-entropy weights proportional to inverse square root of training count | Does rare-class recall improve? |
| P2-04 | P2-00 | Use standard RGB ResNet-18 stem, replicated grayscale and ImageNet normalization, random weights | Measure the change in input pipeline and stem together |
| P2-05a | P2-04 | ImageNet initialization, frozen backbone in eval mode, new trainable head | Measure linear separability |
| P2-05b | P2-04 | ImageNet initialization, fine-tune all layers with matched settings | Isolate initialization |
| P2-06 | Best single intervention | Add one other promising change at a time | Check whether gains combine |

If fine-tuning is unstable, compare backbone learning rates of 0.00001 and 0.0001 with a 0.001 head rate in separate runs. Record tuning cost. For P2-01, changing the cosine horizon changes the early learning rates too. Record this as a schedule comparison.

**Selection rule** — Rank by validation macro F1, inspect top-3 accuracy and rare-class recall, then repeat the reference and finalists with seeds 42, 43 and 44. Report paired differences and mean ± standard deviation. If gains are small relative to variation, prefer the cheaper model. Preserve tradeoffs in the log.

### Metrics for every candidate

- [x] Save per-specimen validation logits, true class and source IDs. Compute top-1, top-3, top-5, macro F1, balanced accuracy and per-class precision, recall, F1 and support. Test metric code on a hand-computed example with a never-predicted class.
- [x] For official D100, report groups based on training counts alone. Under 100 examples covers 33 species, 100–299 covers 42, and 300 or more covers 26. Recompute membership for new splits.
- [x] Record training loss, validation loss, learning rate, gradient norms, parameter counts, peak GPU memory and elapsed training time. Measure warmed-up batch-one inference latency separately with GPU synchronization.
- [x] Keep test evaluation opt-in. Phase 1 test results are already known. Select future models and thresholds on development data and evaluate locked finalists once per protocol.

**Exit** — A resumable reference run, verified exported weights, per-class metrics and a table of single-change effects. Carry the best candidate and its control into Phase 3.

## Phase 3 · Source shift and error analysis

**Question** — Can the model identify a specimen from a new slide, or is it using source-specific cues?

- [x] Preserve the official split for comparison. Build a second manifest from the full crop metadata. Identify groups by collection sample or physical slide when reliable. Merge image chunks from the same parent. Fall back to source image ID if necessary and describe the remaining uncertainty.
- [x] Inspect species-by-group counts before splitting. Create disjoint train, validation and test groups with approximate class balance where possible. Save group assignments before training and assert zero group intersections.
- [x] List species confined to a single group. Report covered species and specimen counts. Separate evaluation of unseen classes from closed-set metrics. Never move individual crops between groups just to fill coverage gaps.
- [x] Audit near duplicates and overlapping annotations using coordinates, hashes and visual inspection. Group repeated views of the same specimen. Rebuild any affected splits.
- [x] Retrain the reference and Phase 2 winner on the grouped training set. See [grouped models](reports/grouped-models.csv) for P3-00 and P3-06.
- [x] Compare both models on the same supported species and resample parent groups together. See [paired estimates](reports/shift.json). Protocols differ in class mix and training size.
- [ ] Reserve a separate, expert-labeled set from the intended microscope if available. Record calibration, preparation, magnification, focus and cropping method. Keep a final external set untouched by tuning.

### Error review

1. Produce raw and row-normalized confusion matrices. Rank confusions by count and by conditional error rate, alongside class support.
2. Review the most frequent within-genus and cross-genus errors. Show each query with its nearest training examples from the correct and predicted species.
3. Tag failures involving blur, debris, overlap, truncated valves, unusual views, severe downsampling, uncertain annotation or genuinely similar morphology. Preserve original labels and log proposed corrections separately.
4. Compare performance by source, class frequency, aspect ratio and native pixel size. Check whether padding alone predicts species.
5. Inspect feature maps, Grad-CAM, transformer attention and patch occlusion on matched examples. Confirm hypotheses through input perturbations. A heatmap alone cannot establish which feature caused a prediction.

**Exit** — A frozen grouped manifest, a coverage report and a ranked list of failure modes. If the apparent gain disappears across sources, prioritize source robustness before adding model capacity.

## Phase 4 · Architecture and representation comparison

Start with the cheapest informative experiment. Use identical splits and the same tuning budget per family. Keep a matched-input comparison separate from a comparison using each pretrained model's preferred transforms. Report any changes in input resolution, normalization, training data or effective batch size.

| ID | Candidate | Implementation and question |
|---|---|---|
| P4-01 | Frozen DINOv2 ViT-S/14 | Cache 384-dimensional CLS features. Does a linear head beat fine-tuned ResNet-18? |
| P4-02 | ConvNeXt-Tiny | Compare modern convolutional blocks and LayerNorm with ResNet at matched input resolution |
| P4-03 | ViT-S/16 or DeiT-Small | Compare random and supervised pretrained initialization with the same architecture |
| P4-04 | EfficientNet-B0 | Measure accuracy per unit of inference time. Try B2 only if scaling looks useful |
| P4-05 | ResNet-50 | Test additional depth against a standard-stem ResNet-18 under comparable settings |
| P4-06 | DINOv2 adaptation | Compare frozen head, last blocks unfrozen, LoRA and full fine-tuning |
| P4-07 | MAE-pretrained ViT | Compare masked reconstruction pretraining with supervised weights on the same ViT variant |

### P4-01 · Frozen feature workflow

- [x] Load a pinned [DINOv2](https://arxiv.org/abs/2304.07193) checkpoint in evaluation mode. Replicate grayscale into RGB and pad to a patch-compatible input such as 224 × 224. Avoid center crops that cut off long valves.
- [x] Cache features with specimen ID, split, model revision and transform fingerprint. Keep separate caches for changed transforms. Use only training vectors to build the retrieval index.
- [x] Compare cosine nearest centroid, k-nearest neighbors with k in {1, 5, 15}, a linear softmax head and a shallow MLP. See reports/P4-01 and [grouped models](reports/grouped-models.csv).
- [x] Compare CLS with pooled patch embeddings. Exclude padding patches in a separate pooling experiment. Inspect nearest neighbors for background and source matches.
- [x] Repeat retrieval excluding neighbors from the query's source when possible. Use the same restrictions when comparing representations.

### Attention and fine-tuning extensions

- [ ] Compare patch sizes 8, 16 and 32 using compatible checkpoints or controlled scratch models. At 224 pixels these yield 784, 196 and 49 image tokens respectively. Record memory use and throughput.
- [ ] Test CLS versus mean pooling, learned versus sinusoidal position encodings, then attention head count at fixed embedding width. Change one factor per comparison.
- [ ] For LoRA, start on query and value projections. Record rank, scale, target layers and trainable parameter fraction. Measure optimizer memory and compare with training just the head.
- [ ] If a model exceeds T4 memory, use mixed precision, smaller microbatches and accumulation. Record BatchNorm behavior since accumulation does not reproduce large-batch statistics.

**Exit** — Select a strong model and a low-cost alternative using grouped validation macro F1, top-3, latency and memory. Document how much pretraining and resolution contributed to each comparison.

## Phase 5 · Diatom morphology and inductive biases

Choose one study based on Phase 3 errors. Each study starts from the same reference checkpoint or recipe and names the property it aims to isolate.

### P5-A · Augmentation and rotation symmetry

| Transform | First trial | What to check |
|---|---|---|
| Quarter-turns | Uniform 0°, 90°, 180°, 270° | Exact rotations without interpolation |
| Continuous rotation | Uniform angle with padding to preserve tips | Interpolation artifacts, scale and clipped ends |
| Horizontal or vertical flip | Test separately after reviewing label preservation | Asymmetric structures and diagnostic orientation |
| Translation | Small shifts within safe margins | Sensitivity to centering |
| Brightness and contrast | Mild changes matched to training images | Saturation and lost fine detail |
| Gaussian noise and blur | Low levels based on representative microscope images | Robustness to focus and sensor variation |
| Random crop | Require verified specimen coverage | Missing ends or diagnostic structures |
| MixUp and CutMix | Separate optional trials with soft targets | Plausibility of composite specimens and calibration |
| Elastic deformation | Defer unless a specific distortion is documented | Changes to true morphology |

- [ ] Compare a plain CNN, the same CNN with rotations, and a [group-equivariant CNN](https://arxiv.org/abs/1602.07576) with invariant pooling over the rotation group. Match parameter counts approximately.
- [x] Evaluate a fixed angle sweep on validation images. Report worst-angle accuracy, fraction of predictions that change and mean confidence shift. Test angles outside the modeled rotation group separately.
- [x] Compare four-view test-time averaging with single-view inference, including the added latency. Keep augmented copies within their original split.
- [ ] Repeat at 10% and 100% of the training labels. Does built-in symmetry help most when labels are scarce?

### P5-B · Shape, texture and background

- [ ] Assemble a small reviewed mask set spanning shapes and sources. Check annotation quality before treating a polygon or rectangle as a specimen boundary.
- [ ] Prepare original, foreground-only, silhouette, background-only, edge, blurred and high-frequency versions. Fix crop geometry. Fill removed regions consistently and check that a cutout hole does not reveal the silhouette in background controls.
- [ ] Evaluate a frozen model on perturbed inputs to measure sensitivity. Separately retrain on each representation to measure how much predictive information it contains.
- [ ] Compare CNN and ViT errors on species pairs where [Diatoms of North America](https://diatoms.org/morphology) describes differences in outline versus fine structure. Review results with a knowledgeable identifier when possible.

### P5-C · Resolution and physical dimensions

The original UDE images use 0.09 µm per pixel. The standardized 96-pixel crop loses absolute scale. A bounding box may include background, and apparent size can depend on viewing angle.

- [x] Compare aspect-preserving 96, 160 and 224 pixel inputs from original PNGs. [P5-C](reports/P5-C/README.md) selected 224 px for further evaluation with 58.02% macro F1, 95.08% top-three and 75.48% rare top-three.
- [ ] Optional extensions include 384 px and a distorted square diagnostic control.
- [ ] Estimate major axis, minor axis, area and aspect ratio from reviewed masks. Validate a subset against manual measurements. Keep crop dimensions as a distinct baseline for detecting annotation shortcuts.
- [ ] Compare measurement-only logistic regression, image-only classification and late fusion. Standardize measurements on training data, project through a small MLP and concatenate with image features before classification.
- [ ] Test an image-only fallback for unknown calibration. Never apply UDE's scale to a new microscope without verification.
- [ ] If small textures dominate errors, compare one global view with a second branch processing native-resolution patches. Track the extra inference cost.

### P5-D · Hierarchical and multitask learning

- [ ] Verify the species-to-genus mapping and morphology annotations. Review synonyms, ambiguous labels and missing entries. Morphology is an auxiliary attribute and may cross taxonomic boundaries.
- [ ] Train a shared encoder with species, genus and morphology heads. Begin with species loss alone, add genus, then morphology. Use separate loss masks and normalize each head by its labeled count.
- [ ] Start with L = L_species + 0.3 L_genus + 0.1 L_morphology. Tune weights on validation only. Skip a head with no labeled examples in a batch.
- [ ] Introduce genus-only specimens from the full collection after excluding held-out groups. Compare with multitask training on the original species-labeled images alone.
- [ ] Measure genus accuracy, within-genus errors, disagreement between heads and rare-species F1. Compare the genus head with summed species probabilities. Evaluate genus fallback separately.

## Phase 6 · Label efficiency, self-supervision and retrieval

### P6-A · Learning curves

- [x] Create reproducible, nested stratified training subsets at 1%, 5%, 10%, 25%, 50% and 100%. Use at least one example per represented species and report the actual fraction. Start with 10% and 100%.
- [ ] Keep validation and test fixed. Use the same specimen IDs across models. Compare a scratch CNN, pretrained ResNet, ViT and frozen DINOv2.
- [ ] Plot macro F1 and top-3 against labeled examples and GPU time. Report optimizer steps. A fixed number of epochs gives smaller subsets fewer updates, so add a matched-step comparison if needed.
- [ ] For each experiment distinguish labeled images, additional unlabeled training images and external pretraining. Never expose held-out images through self-supervision.

### P6-B · Pretext tasks

Run these studies in [stage 2](#2-compare-pretraining-paths) after closing the baseline comparison. Use a small backbone and a 10% label probe first. Reuse the same unlabeled training pool, compute budget and downstream protocol wherever practical.

| Method | Self-supervised target | Diagnostic |
|---|---|---|
| Autoencoder | Reconstruct input pixels through a bottleneck | Does low reconstruction loss predict useful embeddings? |
| [MAE](https://arxiv.org/abs/2111.06377) | Predict missing image patches in pixel space | Compare mask fractions and fine detail |
| [SimCLR](https://arxiv.org/abs/2002.05709) | Match two views of the same specimen against other images | Inspect false negatives from the same species |
| [BYOL](https://arxiv.org/abs/2006.07733) | Predict a moving target encoder's view without explicit negatives | Monitor feature variance |
| [DINO](https://arxiv.org/abs/2104.14294) | Match teacher prototype distributions across crops | Monitor entropy, teacher momentum and collapse |
| [iBOT](https://arxiv.org/abs/2111.07832) | Predict teacher features for hidden patches | Compare with pixel reconstruction |

- [x] Start with SimCLR or a small DINO run. For DINO, stop gradients through the teacher, update it by exponential moving average and log centering and temperature settings. Verify that paired crops contain the specimen.
- [x] Track embedding variance, effective rank and nearest neighbors. Evaluate a frozen linear probe before full fine-tuning. A falling pretext loss alone is insufficient.
- [x] Use pretrained DINOv2 as an external benchmark. Its combination of global self-distillation, masked patch prediction and feature dispersion is an optional study if smaller experiments justify the compute.
- [x] Fit PCA or UMAP to training embeddings. Color by species, genus and source in separate views. Quantify clustering with held-out retrieval accuracy.

### P6-C · Rare taxa and few-shot identification

- [ ] Expand from D100 to D50, then D25. Rebuild manifests and audit specimen overlap across versions. Reserve unknown-species partitions before adding classes.
- [ ] Compare cross-entropy embeddings, supervised contrastive learning and a Siamese encoder with triplet loss. Use species-balanced batches containing multiple specimens per species. Monitor active triplet fraction.
- [x] Evaluate 1-, 5- and 10-shot nearest-centroid and nearest-neighbor classification on held-out species. Define the number of candidate species per episode, separate support and query specimens, and use disjoint sources where feasible.
- [x] Report mean episodic accuracy, variation across episodes and top-k retrieval. Test adding a new species to the reference gallery without retraining.

**Published context** — [Table 4 of the paper](https://academic.oup.com/gigascience/article/doi/10.1093/gigascience/giae087/7912108) reports 65.07%, 62.83% and 68.24% macro F1 for ResNet-50, ViT-L/16 and MAE-pretrained ViT respectively on D50 with an 80/20 protocol. D100 uses different classes and training proportions. Label any attempted replication with the precise split, checkpoint and model size.

## Phase 7 · Calibration, unknown species and abstention

A closed-set softmax model must distribute probability across known classes even for a species it has never seen. The assistant needs an explicit review policy.

- [x] Reserve disjoint sets of unknown species for development and final evaluation. Start with species outside D100, deduplicate by specimen and check source overlap. Revisit these partitions before changing the training vocabulary.
- [ ] Distinguish unfamiliar species in known genera, unfamiliar genera, familiar species from new microscopes and unusable images. Report each separately. Genus-only labels do not prove a species is unknown.
- [x] Set aside calibration data separate from model selection and final testing. Fit a scalar temperature to known-class logits by minimizing negative log-likelihood. Compare reliability diagrams, expected calibration error with specified bins, NLL and Brier score.
- [x] Compare maximum probability, entropy, energy score and distance to training embeddings. Try Monte Carlo dropout only for models trained with dropout. Try a seed ensemble if latency permits.
- [x] Plot unknown-detection ROC and precision-recall curves with unknown as positive. See [curves](reports/convnext-blend/confidence/curves.png), [prevalence](reports/convnext-blend/confidence/results.json) and [exploratory thresholds](reports/convnext-blend/confidence/exploratory.csv). No deployment threshold selected.
- [ ] Plot selective error versus coverage. Agree on acceptable error among accepted predictions with the intended user. Until then, show the curve and mark thresholds exploratory.
- [ ] Freeze the model, calibration and rejection rule before final testing. Return a shortlist for uncertain known cases and a review warning for unfamiliar or poor-quality images. Offer genus fallback only if separately validated.

**Exit** — Save calibration parameters, threshold, expected coverage, error rates and representative false accepts and rejects. Avoid presenting a raw softmax value as a validated probability of correct identification.

## Phase 8 · Practical identification assistant

- [ ] Confirm whether the intended input is a single isolated valve, a manually cropped region or a full field. Collect representative examples with permission and record the target device and available calibration.
- [ ] Export a versioned bundle with checkpoint, preprocessing, label order, taxonomy mapping, calibration, threshold and optional training-only retrieval index.
- [x] Implement one prediction function shared by the evaluation script and interface. Test grayscale and RGB input, unsupported formats, corrupt files, tiny crops and missing scale metadata.
- [ ] Build a local demo showing the query, top three candidates with an expandable top five, similar labeled references, genus, review status and verified species guide links. Include a clear indication of the supported species list.
- [ ] Check reference-image reuse terms before redistributing examples. Keep user uploads local by default. Record expert corrections only with consent and keep final evaluation data separate.
- [ ] Compare exported predictions with the original PyTorch model on fixed examples. Measure time to first prediction, steady-state latency and memory on the actual device.
- [ ] Run a small independent user evaluation. Record whether the correct species appears in the shortlist, time to identification, frequency of expert overrides and failure modes. Report sample size and uncertainty.
- [x] Write a model card covering intended use, supported taxa, imaging assumptions, source overlap, external performance, class imbalance, uncertainty and known failures.

**Exit** — A reproducible local demonstration with independent results or an explicit statement that external validation is pending.

## Phase 9 · Optional full-field segmentation

Start only if the intended workflow needs automatic extraction or Phase 5 shows a strong benefit from background removal.

1. Obtain representative full fields and review annotation permissions. Split by slide before generating tiles. Keep neighboring and overlapping tiles together.
2. Annotate a pilot set of masks. Separate true contours from weak boxes and coarse polygons. Compare thresholding and connected components with a U-Net trained using Dice plus binary cross-entropy.
3. Evaluate Dice, IoU and instance precision and recall. Inspect touching objects, debris and border truncation. Try watershed or an instance segmentation model if merged specimens dominate.
4. Generate padded crops and retain specimen coordinates and scale. Measure classification on manual versus automatic crops.
5. Report end-to-end species identification per annotated specimen, counting missed detections and duplicate predictions. Include false positives per field and processing time.

## CS 182 experiment backlog

These short controlled studies can use the small CNN or MLP. Run one row at a time. The [Berkeley course schedule](https://berkeley-cs182.github.io/fa25/) provides the topic reference.

| Concept | Controlled experiment | Evidence to save |
|---|---|---|
| Linear separability | Logistic regression on raw pixels versus frozen embeddings | Accuracy and macro F1 versus labeled examples |
| Capacity | MLP depth versus width at similar parameter budgets | Training and validation gaps |
| Initialization and activations | Xavier, He and fixed normal initialization, then ReLU versus GELU | Layerwise activation variance and inactive units |
| Backpropagation | Match residual and plain networks in depth, widths and downsampling, removing only residual additions | Early and late gradient norms by layer |
| Locality and weight sharing | Compare consistent fixed pixel permutations on MLP and CNN | Performance loss when locality is destroyed |
| Pooling and aliasing | Max pooling, strided convolutions, average pooling and anti-aliased downsampling | Translation consistency and small-detail errors |
| Optimization | SGD, momentum SGD, Adam and AdamW with equal learning-rate search budgets | Validation score versus steps and time |
| Schedules | Constant, cosine and warmup plus cosine | Early instability and convergence |
| Normalization | BatchNorm, GroupNorm and LayerNorm under different microbatch sizes | Stability and train/eval differences |
| Regularization | Dropout, weight decay and early stopping in isolation | Generalization gap and selected epoch |
| Imbalance | Plain loss, weighted loss, weighted sampling and focal loss separately | Frequency-group recall and calibration |
| Soft targets | Label smoothing, MixUp and CutMix | NLL, confidence and rare-class F1 |
| Symmetry | Rotation augmentation versus group convolutions | Worst-angle error and sample efficiency |
| Attention | Patch sizes, position encoding and pooling | Memory, error by native size and occlusion sensitivity |
| Transfer and PEFT | Frozen probe, partial tuning, LoRA and full tuning | Trainable parameters and performance per GPU minute |
| Representation learning | Contrastive, reconstruction and teacher-student objectives | Linear probes and nearest-neighbor quality |
| Multitask supervision | Species alone versus extra genus and morphology heads | Within-genus confusion and consistency |
| Scaling | Vary training count, input resolution and model size independently | Learning curves and accuracy versus latency |
| μP and μTransfer | Tune a narrow CNN and transfer the learning rate to wider models under both parameterizations | Learning-rate stability, target-width performance gap and tuning cost |
| Distribution shift | Official, source-disjoint and external evaluation | Coverage, top-3 and macro F1 by source |
| Uncertainty | Temperature scaling, ensembles and distance thresholds | Reliability and risk-coverage curves |

## Ongoing experiment log

Use percentages in tables and fractions in machine-readable metrics. Record absolute score differences in percentage points. Keep validation and test columns separate. Append a row when a run completes or fails, and link the underlying config and metrics.

| Run | Status | Validation macro F1 | Evidence or next action |
|---|---|---:|---|
| P1-MLP | Complete | 7.08% | [Metrics](results.json) |
| P1-CNN | Complete | 32.61% | [Metrics](results.json) |
| P1-ResNet18 | Complete | 47.13% | [Metrics](results.json) |
| P2-00-d100v1-s42 | Verified CPU order | 44.67% | See [record](overnight/STATUS.md) |
| P2-00cuda-d100v1-s42 | Historical order reproduced | 47.14% | [Validation](runs/P2-00cuda-d100v1-s42/validation.json) |
| P2-01 through P2-06 | Complete | 62.67% best recipe mean | [All effects and repeats](reports/comparison.md) |
| P3-00-d100v1-s42 | Grouped reference complete | 28.95% | [Validation](runs/P3-00-d100v1-s42/validation.json) |
| P3-06-d100v1-s42 | Grouped comparison complete | 45.55% | [Grouped models](reports/grouped-models.csv) |
| P5-C-224-d100v1-s42 | Resolution study complete | 58.02% | [Next planned baseline comparison](RESUME.md) |

### Run record template

```markdown
#### Run ID · date · status
- Hypothesis and control
- Split version, species coverage, label fraction and seeds
- Code version, config path, weights source and preprocessing
- Single change and any unavoidable confounders
- GPU, peak memory, elapsed time and optimizer steps
- Best epoch, validation macro F1, top-1, top-3 and rare-class recall
- Paired difference, uncertainty and failure examples
- Final test metrics only if this is a locked evaluation
- Artifact locations and reload verification
- Decision, reason and next experiment
```

### Resume checklist

- [ ] Read the latest log entry and check which files actually persist.
- [ ] Verify the split and control before launching a run. Reuse completed results if the recipe matches.
- [ ] Start with a small smoke test before committing T4 time.
- [ ] Save and verify outputs, update the log, and identify the next unresolved question.

### P2-00-d100v1-s42 · 2026-12-16 · start
No previous run found. Colab execution blocked by workspace approval policy after free T4 allocation. No epochs. Resume by checking STOP, workers, artifacts and Colab sessions before retrying on the free T4. See [status](overnight/STATUS.md).

Archive saved as data/ude.zip (4,968,458,460 bytes), SHA-256 in manifests/ude.sha256. One-to-one join, unique IDs, species paths and counts.csv checks passed. If interrupted before cache completion, run python3 prepare.py build with numpy, pandas and opencv-python-headless. Use python3 prepare.py fetch only if the archive is missing.

P2-00-d100v1-s42 data milestone. prepare.py and inspect_data.py verified 67,594 unique decoded images, 101 species and official counts. manifests/d100-v1.json pins hashes and train mean/std 0.86740702/0.06814616. manifests/d100-v1.csv.gz retains geometry, annotation_id, type and image_filename including sample information. No separate slide field. 123 genus discrepancies in reports/genus.csv retained as supplied. Species agree with paths. Reviewed reports/grid.png, narrow specimens look faint at 96 pixels and quarter turns preserve framing. Recheck with python3 inspect_data.py before smoke training. GPU execution still blocked.

#### P2-00-d100v1-s42 · runner ready for GPU checks · 0/12
[Recipes](configs/recipes.json), [runner](phase2.py), [tests](tests/test_phase2.py), [handoff](PHASE2.md). Seven CPU tests passed, including untrained checkpoint reload and export corruption detection. Colab execute_code denied again despite separate successful GPU probe. No model trained or scored. Check STOP, workers, artifacts and sessions, then follow PHASE2.md on the idle free T4. Run python3 phase2.py smoke, export, then python3 phase2.py train --through 1 and export again. Verify each epoch before continuing. GPU checks and real checkpoint validation outstanding.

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

## Continuation · 2026-12-17 · grouped blend and local review bundle

### P4-03 · DeiT-Small · completed

Trained matched 12-epoch trials at 96 px on the fixed parent-disjoint training/validation protocol. The pinned checkpoint is `data/deit-small.safetensors`, SHA-256 `1e747b4a8d0df2cfbd3c450e8c97685d867448ab0c2ddbfb34b6885f5cb23e5b` from Hugging Face revision `91327a9c99f98fe6b524cd4d397b7226b80e1365`; positional embeddings were interpolated from 14×14 to 6×6. Each model has 21,643,109 parameters. Results and CPU-replayable exports are under `data/runpod-p306/runs/P4-03a-d100v1-s42` and `P4-03b-d100v1-s42`.

Scratch initialization reached 2.96% macro F1, 27.17% top-1 and 44.70% top-3; best epoch 11. ImageNet initialization reached 46.10% macro F1, 73.36% top-1, 90.80% top-3, 94.78% top-5 and 37.40% rare recall; best epoch 11. Pretrained training took 210 seconds and peaked at 1.69 GB GPU memory. The pretrained model's paired change over P3-06 ResNet-18 was +0.56 pp macro F1 (95% parent-bootstrap −2.01 to +2.49) and +0.48 pp top-3 (−1.03 to +2.74), so this study does not distinguish it from that ResNet. It remains below ConvNeXt-Tiny on the selected grouped protocol; no reason to add it to the deployed blend yet. See `reports/grouped-models.csv`.

The first wrapper revision accidentally loaded ImageNet weights for both recipes because it ignored `c['init']`. Those provisional artifacts are quarantined as `data/runpod-p306/runs/P4-03a-invalid-pretrained-init`; they are not results. The corrected `build` gates loading on both the pretrained request and recipe, and `transformer_trial.py check` now asserts the scratch and pretrained outputs differ. The corrected paired runs were reloaded and verified on CPU against their exported validation logits.

Colab listed a standard T4 as eligible on 2026-12-17, but runtime creation failed at connector transport and no runtime appeared. Runpod A40 was used with user approval and a two-hour stop deadline. The Pod ran 32 minutes at $0.59/hour; Runpod balance fell by $0.3064. The 10 GB high-performance volume cost $0.14/GB-month while present. Both Pod and volume were terminated after local checkpoint/validation export; fresh account reads showed no remaining Pod or network volume. Total paid usage stayed under the $5 cap. Final test and D25 reserve stayed sealed.

### P4/P7 · ConvNeXt and DINOv2 blend

Scored saved ConvNeXt CPU logits against the three-seed DINOv2 CLS-MLP ensemble on the fixed 2,751-crop calibration, 10,755-crop grouped validation and development unknown partitions. `reports/convnext-blend.csv` records the grouped validation comparison: ConvNeXt alone 77.28% top-1, 93.64% top-3, 52.25% macro F1, 71.31% rare top-3; equal-weight temperature-scaled blend 79.18%, 94.42%, 54.60%, and 67.95%, respectively. Paired parent-bootstrap 95% intervals for the change were +0.41 to +3.39 points macro F1 and +0.38 to +1.22 points top-3. This is model selection on validation, not final test performance. Unknown results remain exploratory and do not justify an automatic rejection threshold.

Exported `data/review-convnext-v1` (about 1.23 GB), containing ConvNeXt + frozen DINOv2 weights, three probe heads, grouped-training retrieval features and 41,352 reference crops. 51 guide links are exact-title matches. A fresh CPU process verified bundle hashes, loaded the model, and ranked a validation crop; the true species appeared second. The HTTP preview returned five labels for a valid local request and rejected an untrusted Origin (403). These are smoke checks, not accuracy estimates. The bundle binds only to 127.0.0.1, does not persist query images and always requires expert review. Keep it private; image redistribution permission is not established.

### Selected ConvNeXt attribution · completed

Ran the existing exploratory attribution workflow against eight validation-selected ConvNeXt errors, using parent-disjoint examples and the fixed grouped split. Artifacts are `reports/P4-02-d100v1-s42/attribution.{png,npz,csv,json}`. Mean target-logit drop after replacing the six highest-scoring regions was 0.541 for ConvNeXt Grad-CAM and 0.371 for DINOv2 attention; replacing all 36 tiles averaged 0.145, while the largest individual tile averaged 1.859. About 53.8% of tile replacements lowered the wrong-class logit. This analysis covers the ConvNeXt branch only, not the fused preview. The eight errors were selected using validation outcomes, and occlusion can introduce artifacts; these figures are descriptive and do not establish causal feature reliance or a general morphology finding.

Next: select a small, blinded expert review of representative correct, confused, and low-confidence crops; document taxonomy and morphology disagreements; then finish risk and target-device evaluation. Any ViT blend check requires a predeclared calibration-set criterion. Keep final test sealed. PLAN remains in progress.

### P3-06 · 2026-12-16 Runpod pilot · 2/12

Resumed a copy of the verified Colab epoch 1 checkpoint for one epoch on an RTX 2000 Ada. Only the provider check, module documentation and corresponding config hashes changed. The original T4 run is untouched. See [history](reports/P3-06-runpod-e2/history.json) and [environment](reports/P3-06-runpod-e2/environment.json). Grouped validation macro F1 22.15%, top-3 79.00%, rare recall 9.71%, loss 1.53484, 162 batches, 0 skipped, 9.85 s. No test evaluation. Two temporary Pods terminated, including a 4090 with slow upload. Balance after teardown $19.9752172704.

The GPU fixed batch check passed. The local CPU versus GPU check failed its original tolerance for 8/1616 logits (max difference 0.00232). Comparing local CPU to a separate Pod CPU replay passed with max difference 4.77e-6. All 16 ordered top-three lists matched GPU. Retain this as a cross-hardware continuation, not an identical T4 replicate.

### P5-C, P7 and P8 · 2026-12-17 · Adaptive shortlists and independent review

[Analysis and reproduction steps](reports/convnext-blend/shortlists/README.md). Expanding ranks four and five above the calibration entropy median recovered 280 hits in grouped validation, including 87 rare hits. The lower entropy group still included 91 of 396 unfamiliar specimens. Use the optional display only with expert review. The private panel is ready for 24 independent judgments. CPU processing including the five references took 119 ms at the median with the cached archive index. No paid compute used. The native geometry screen found 72 of 200 rare top-three misses in three Sellaphora species. Next, prepare the matched resolution comparison from original crops while awaiting expert ratings.

### 2026-12-18 11:02 UTC · B4 recovery audit

Rechecked original Colab P3-06 (1 epoch) and separate Runpod export (12 epochs with validation), the two P6A controls, both P5-C runs and 11 local B2/B3 SHA256 inventories. Use the completed Runpod branch. Updated [scores](reports/baselines/scores.csv) from saved logits, including B3-Focal seeds 43/44. Both failed at 0.34% macro F1, as did CE. Keep these failures. Next inspect the stopped earlier batch's volume for B2-Full 43/44 and B3-Stable 42–44 before training. B1–3 and 224 px CPU analysis already complete.

#### B4 export · 11:07 UTC

Recovered all five complete 12-epoch runs without retraining. Four passed fixed-batch CPU replay. B3-Stable seed 44 passed inventory but one of 1,616 logits missed CPU tolerance (absolute difference 0.00149745, also seen in FP64). Keep in data/recovered-1218 until the original strict CUDA replay passes. Next verify on GPU with stable_trial.py, then refresh baseline_report.py. B control at 10% verified by transfer_report.py (27.22% macro F1). No claim for D yet.

#### B4 decision · 11:09 UTC

[Decision and exclusions](reports/baselines/README.md#b4--decision-before-transfer-18-december). Freeze B3-Stable s42 and inexpensive P4-02 s42 as provisional supervised comparisons. DINO full completed three seeds. CE 0.0003 s44 still fails original tolerance on CPU and T4. Leave B4 unchecked until matched A40 replay. Start independent A–F pilot using the unchanged ResNet control. No preview change.

#### P6-B · 11:11 UTC · first verified SSL export

[Protocol](reports/transfer/protocol.md). B probe verified (15.04% macro F1, 67.04% top-three, 35.37% nearest neighbor). T4 SSL-D first epoch 162 steps, no skips, 22.51 s, 1.68 GiB peak, 6.70 s export. Wait for each verified export and check STOP. Resume from data/transfer/runs/SSL-D/last.pt if interrupted. Keep D-half and D-full separate.

#### Transfer source audit · 11:16 UTC

[Catalog counts, provenance and selection](reports/transfer/microscopy.md). Broad CytoImageNet use deferred. C/E limited to 1,393 BBBC010 brightfield crops across 99 fields. D encoder-6 exported with optimizer state at halfway, continuing on T4. Compare E to D at equal budget and report reuse of the small source. No general microscopy claims.

#### P6-B · D pretraining and probes verified · 11:19 UTC

[Scores](reports/transfer/scores.csv) and [paired effects](reports/transfer/paired.csv). On the free T4, SSL-D took 297.11 s for 1,944 steps with zero skips. Replayed final encoder against the resumable state, verified halfway encoder and all 12 exports. Effective rank 57.5 → 51.1, nearest neighbor 35.37% → 31.89%, frozen macro F1 15.04% → 13.36% (−1.68 pp, parent 95% interval −3.09 to −0.35). Rare top-three rose 8.81% → 13.14%. Complete supervised comparisons before drawing conclusions.

#### P6-B · D vs B at 10% verified · 11:22 UTC

T-D-12-d100v1-s42 CPU fixed replay, 12 exported states, IDs and metrics passed. [Paired table](reports/transfer/paired.csv) shows −2.72 pp macro F1 (95% −4.22 to −1.31) and −1.80 pp top-three vs B, with rare top-three 28.69% vs 34.46%. Fine-tuning 31.75 s active T4. No full-label promotion. Next compare D-half, E, C, A and F.

#### D-half · 11:25 UTC

CPU replay passed. T-D-6 reached 25.64% macro F1, −1.59 pp vs B (−2.95 to −0.20). D-full lost 1.13 pp vs D-half (−2.02 to −0.42). A failed chunk digest on T-D-6 epoch 3 paused advancement until the same checkpoint transferred successfully. No retraining. [Evidence](reports/transfer/paired.csv). Continue C and E with shared state.

#### P4-07 readiness · 11:28 UTC

[Checkpoint screen](reports/transfer/mae.md). Six-head ImageNet MAE provenance remains unresolved. Defer larger MAE to the model-size review. Keep P4-07 unchecked. SSL-C is active on the existing T4.

#### SSL-C shared stage · 11:30 UTC

Verified half.pt, encoder-6.pt, optimizer, scheduler and CUDA RNG. First six epochs 154.43 s, one skipped update of 972 attempts. Preserve this exact state for E and count it once in actual cost.

#### SSL-C · 11:33 UTC verified

T4 307.42 s for 1,944 attempted batches (one skip), including shared first half. C-half frozen probe macro F1 9.97%, effective rank 20.94 and nearest-neighbor accuracy 24.52%. Retain the narrow-source limitation. E continues from this point on training-only diatom pixels.

#### SSL-E · 11:37 UTC verified

Verified the shared first six epochs and the subsequent six diatom epochs. E cost 307.60 s inclusive, 153.17 s incremental. [Frozen comparison](reports/transfer/paired.csv) E−D −2.66 macro F1 points (−3.51 to −1.71). C−B −5.30 points (−6.66 to −3.88). Evaluate E and C after supervised tuning.

#### T4 interruption · 11:40 UTC

First free T4 became unavailable after T-E-12 epoch 7 (~32 min total allocation, exact disconnection unknown). Last inventory 604b47453ef39559ee0be42c70c60f4a1b7cac00d1cdf5d82f460576e2ba55bf. Best batch, RNG and optimizer verified. Next continue epoch 8 from the unchanged local export. Second T4 has matching torch and torchvision.

#### E vs D · 11:45 UTC verified

T-E-12 resumed from 7, exported through 12 and passed local replay, 31.90 s active. Macro F1 23.77%, −0.74 pp vs D (−2.33 to +0.67), top-three +0.38 pp (−1.32 to +3.17). Neither shows clear benefit from this intermediate stage. E−B −3.46 macro F1 points (−5.24 to −1.92). No reverse-order trigger.

#### P7 · 11:45 UTC local verification

[B3-Stable calibration](reports/baselines/README.md#p7--calibration-of-the-provisional-primary), stable_cpu.py then stable_review.py. CPU 11:20–11:41 UTC, two low-priority threads. Validation ECE 1.50%, known shortlist coverage 97.32%, 93/396 unsupported crops receive short lists. Review mandatory. Independent evaluation, risk agreement and device gates remain blocked.

#### C vs B · 11:48 UTC

T-C-12 verified, 27.43 s, macro F1 26.69% (−0.53 pp vs B, 95% −1.93 to +0.52). Top-three −1.45 pp (−2.50 to −0.54). No evidence of a gain under this small-source protocol. Complete A/F before selection.

#### A vs B · 11:51 UTC

T-A-0 verified. Random-init RGB control with the same quarter turns reached 9.79% macro F1. B−A +17.43 pp (95% +15.68 to +19.97). Training 28.21 s, two skipped AMP steps. Keep the earlier gray-stem P6A-00 separate. Next F.

#### SSL-F · 11:57 UTC recovery

Second free T4 released by provider after SSL-F 7/12. Local inventory 7f560dd9bead7eaf49bc54e004986b66b7ead052e66e95c296fb544bb82dd618 matched the export ledger, including half encoder and last optimizer/scheduler state. A matching third T4 is available. Resume at epoch 8 only.
