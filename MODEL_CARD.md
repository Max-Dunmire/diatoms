# Diatom shortlist · research preview

## Current local blend · ConvNeXt + DINOv2

The current bundle is `data/review-convnext-v1`. Run `python local_review.py` from that folder and open the printed loopback URL. The server binds to localhost and handles individual JPEG and PNG crops in memory. It does not save user queries or offer a public endpoint. Keep the training references local. Verify redistribution rights before sharing any bundle. Run with the package versions in `requirements.txt`.

One ImageNet-initialized ConvNeXt-Tiny receives a mean-padded 96 px grayscale crop in three channels. Three independently seeded MLP heads share one frozen DINOv2-small CLS vector computed from the corresponding 224 px view. Both branches receive equal weight after temperature scaling on the 2,751-crop calibration partition. A final temperature is recorded for analysis; the interface displays ranks, not calibrated probabilities. All predictions require expert review, including unfamiliar objects.

On 10,755 grouped validation crops from 48 parent names, this exploratory blend reached 79.18% top-one, 94.42% top-three and 54.60% macro F1. Top-three hit rate on 624 rare-species crops was 67.95%. Relative to ConvNeXt alone, paired parent-bootstrap 95% intervals were +0.41 to +3.39 points for macro F1 and +0.38 to +1.22 points for top-three accuracy. The final test set is sealed. New microscopes, uncalibrated scale, blur, tilted views and multiple specimens may substantially reduce accuracy. Temperature scaling does not make the system an unknown-species detector. Reference images are selected by cosine similarity to a training specimen of the predicted species. Genus and morphological type come from training annotations. Guide links are optional exact-title matches on Diatoms of North America. Missing links and taxonomy discrepancies need expert review.

### Optional display for the current blend

From the project root, run `python local_review.py --bundle data/review-convnext-v1 --adaptive`. The display opens ranks four and five when the model's entropy reaches the calibration median. The correct label appeared in the visible list on 97.02% of grouped validation crops and 81.89% of rare crops, with 3.71 choices on average. This changes the number of visible choices. Top-three accuracy stays at 94.42%. Of 396 development crops from unsupported species, 91 would still receive the shorter list. Always review every case. See the [shortlist study](reports/convnext-blend/shortlists/README.md).

## Historical preview


This local tool ranks D100 labels for an isolated microscope crop. It can support expert review. It cannot confirm an identification, locate valves in a field, measure physical dimensions or reliably recognize an unsupported taxon. Independent evaluation on the intended microscope is pending.

## Earlier reference model and evaluation

The preview defaults in the instructions below to the grouped reference P3-00-d100v1-s42, a grayscale ResNet-18 trained from scratch for 12 epochs. The official-split winner used ImageNet initialization and quarter turns. Its grouped validation reached 45.55% macro F1 and 90.32% top-three accuracy. Keep weights from the two protocols separate.

The UDE D100 grouped training set contains 41,352 specimens. Native grayscale crops are fitted into 96 × 96 with mean padding. The metadata contains 101 ordered species names. Genus display uses the first word of each species label. The supplied genus field disagrees with this convention for 123 D100 records. Expert taxonomy reconciliation is pending.

Grouped reference validation covered 10,755 crops from 48 separate parent image names. Top 1 was 61.79%, top 3 was 82.31% and macro F1 was 28.95%. Top 3 for species with fewer than 100 training examples was 40.87%. The classifier often confused Achnanthidium jackii with A. minutissimum. See [the detailed screen](reports/P3-00-d100v1-s42/by_count.csv).

Parent names merge numbered image chunks. Slide identities are uncertain. The official splits share source images, and repeated annotations may inflate official scores. Neither protocol estimates performance on an independent microscope. The grouped protocol reassigns official specimens. Use only grouped training weights and training references in the grouped demo. No new final test results are reported.

## Local use

Use the environment in PHASE2.md with transformers 4.57.3. The example expects the archived UDE data, exported checkpoints, locally cached pinned DINOv2 weights and complete grouped training feature shards. From the project root run

```bash
export HF_HOME="$PWD/data/huggingface"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2
python3 preview.py runs/P3-00-d100v1-s42 data/features/31d3777a3ee46da05fbf5eea2de0e1a705a76d7dcaff490a7469308b519e7eb0 crop.png data/preview.html
```

Open the new HTML file locally. It includes the query and five labeled training images. Choose a fresh output filename for each invocation. Keep these files private. No permission to redistribute reference images is assumed. Nothing is uploaded. The earlier preview omits external guide links. The demo does not record corrections.

The interface accepts grayscale and RGB PNG or JPEG crops. Images smaller than eight pixels along either axis are rejected. The tool treats all results as requiring review. It has no validated confidence threshold, physical scale, image quality gate or genus fallback. Each reference is the closest training CLS vector by cosine similarity within the predicted species, using frozen DINOv2 ViT-S/14. References illustrate appearance and do not provide independent confirmation.

Before deployment, confirm imaging and cropping conditions, obtain permission for representative labels, agree on a tolerable error rate, lock a review rule, and measure shortlist recall, time to identification and overrides on a separate device-specific cohort.
