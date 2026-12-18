# Plankton transfer and invariance study

## Question

Does a larger, more diverse pool of unlabeled plankton images improve diatom identification? How sensitive are the models to plausible changes in orientation and imaging conditions? All experiments are development comparisons on the frozen parent split. They use seed 42. Repeated model selection on validation and a single training seed limit the conclusions.

## Source audit and attribution

| Source | Incoming | Used | Change |
|---|---:|---:|---|
| [WHOI-Plankton](https://github.com/hsosik/WHOI-Plankton) | 257,618 | 257,617 | One unreadable image |
| [LifeWatch](https://doi.org/10.5281/zenodo.16679297) | 302,972 | 302,968 | Four repeated pixel arrays |
| D100 train | 41,352 | 41,352 | Labels hidden during representation learning |

WHOI-Plankton comes from the [Woods Hole Oceanographic Institution collection](https://hdl.handle.net/10.1575/1912/7341) via the public [nf-whoi mirror](https://huggingface.co/datasets/nf-whoi/whoi-plankton). We used five evenly spaced shards (0, 3, 6, 9, 12) of its 13 training shards, with metadata and SHA256 values pinned to revision ba1e637e4cb88323ff5a3adb1db24190c2fb8323. That choice puts its contribution on a similar scale to LifeWatch and limits disk use. This is a subset of the original collection. No source validation or test shards were downloaded. [Audit](whoi-audit.json) · [Source IDs and crop hashes](whoi.tsv.gz) · [Sample](whoi-sample.png)

LifeWatch observatory data, phytoplankton annotated trainingset by FlowCam imaging in the Belgian Part of the North Sea, by Wout Decrop, Rune Lagaisse, Jonas Mortelmans, Julie Muyle, Luz Amadei Martínez and Klaas Deneudt, 5 August 2025, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We verified the published ZIP checksum and used every file matched to train.txt after excluding names present in the source validation and test lists. We followed these actual lists regardless of the approximate proportions in the catalog. [Split](life_split.json) · [Audit](life-audit.json) · [Source IDs and crop hashes](life.tsv.gz) · [Sample](life-sample.png)

We decoded grayscale, resized the long side to 96 px using area interpolation, centered the result in mean padding, and compared SHA256 hashes against D100 training and earlier accepted images. We did not screen held-out D100 pixels or rule out near-duplicates. Marine field imagery differs from prepared freshwater slides in scale, contrast and biological content. Both sources contain mixed categories, including debris. No source category or species labels were used. This pool has 560,585 external images, about 402 times the size of the 1,393-crop BBBC010 sample in the earlier pilot.

## Learning tasks

- **ResNet-18 and ConvNeXt-Tiny.** Begin with the same supervised ImageNet checkpoints as in the baseline study. For SimCLR, make two independent views of each crop. Project the representations to 128 dimensions and normalize. Given one view, the target is the position of its partner among the other views in the batch. Cross-entropy uses cosine similarities divided by 0.2. Other examples of the same species can be false negatives.
- **DINOv2-Small/14.** Start with the archived pretrained backbone. Continue training with a compact version of DINO self-distillation and masked patch prediction. An exponential moving average teacher sees both unmasked views. The student sees 25% of the patches hidden in each view. It predicts the teacher's centered distribution over 1,024 image prototypes on the other view and over 256 patch prototypes at the hidden positions of the same view. Temperatures are 0.07 for teacher and 0.1 for student. A small nearest-neighbor dispersion penalty discourages collapse. Transfer the teacher encoder. This is a two-view adaptation using a smaller projection head and a shorter schedule than original DINOv2 pretraining.
- **Downstream supervision.** Drop projection heads and fine-tune the whole encoder with a fresh 101-way classifier using cross-entropy on the known diatom species. No species target is used to build the SSL losses. Architecture and SSL objective vary together between DINOv2 and the CNNs, so cross-architecture differences cannot isolate the objective.

## Comparison design

1. **Old** uses the archived quarter-turn baseline. Compare with caution across hardware. The older 10% reference used an RTX A5000 and the full-label controls used the original training hosts. For stress comparisons we replay their weights on the same new device.
2. **Direct** applies the new augmentations during supervised fine-tuning without additional SSL.
3. **External** starts supervised fine-tuning from the saved intermediate encoder after one shuffled pass over 560,585 external crops. The schedule continues through the next stage in the both arm.
4. **Both** continues from that same state through four passes over 41,352 unlabeled diatom crops. This gives 725,993 draws, 1,451,986 views and 2,838 optimizer steps in total.
5. **Local** is a ResNet-18 control with the same draw counts, step sizes, objective and schedule as both. Repeated permutations of only the training diatoms replace the initial external stage. This is the main comparison isolating source choice at fixed compute.

All backbones use the 41,352-label downstream comparison. ResNet-18 additionally uses the original nested 4,137 labels. Both stages of SSL use 112 px views from the 96 px caches to support 14 px patches. The optimizer is AdamW with 100 warmup steps followed by cosine decay to a tenth of the peak rate. Peak rates are 0.0001 for ResNet, 0.00005 for ConvNeXt and 0.00001 for DINOv2, with 0.0005 for the SSL heads. Each full batch contains 256 crops. The final batch in each pass is smaller. Training records include mixed precision, loss diagnostics, timing and peak allocation.

Fine-tuning uses 12 epochs, cosine decay and the reference hyperparameters. ResNet uses 96 px and 0.001. ConvNeXt uses 224 px and 0.0003. DINOv2 uses 224 px and 0.00001 for the encoder, 0.001 for the classifier. Batch sizes are 256, 256 and 128 respectively. The supervised 224 px runs use native-image resize caches, avoiding enlargement of the 96 px inputs.

## Augmentations and evaluation

For each training view, choose an exact quarter turn or a uniform continuous rotation with equal probability. Independently reflect horizontally and vertically with probability 0.5 each. An inverse affine map fits all corners in frame. With probability 0.6, leave up to 12% extra space and translate within it. Fill with mean intensity. Apply mild blur with probability 0.25 using a 5×5 binomial Gaussian approximation, contrast from 0.9 to 1.1, brightness offsets within ±0.04 and Gaussian noise with probability 0.5 and standard deviation up to 0.012 on a unit scale. The same family generates both SSL views and the supervised training images. No specimen cropping or elastic warping. Reflection and fine-detail loss can still affect diagnosis.

Select the best untransformed validation macro F1 over 12 epochs. Match predictions on 10,755 crops from 48 parents and compute paired changes over 5,000 bootstrap samples of the parents. Rare top-three uses the same 624 crops from classes with fewer than 100 full-training examples. No calibration, grouped test or final D25 examples are used for fitting or selection.

Measure top-one changes and accuracy on a fixed 3,072-crop subset under a 90° turn, a 37° turn, shrinkage alone at the same fit scale, each mirror, translation plus 10% shrinkage and a combined optics change (blur, dimming, lower contrast and noise). Compare the 37° condition with shrinkage alone because long thin cells otherwise clip. A model can be consistently wrong, so interpret agreement alongside transformed and clean accuracy. This controlled stress study does not establish performance on another microscope.
