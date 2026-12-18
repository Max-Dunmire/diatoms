# D100 baselines

Run phase1.ipynb on a fresh Colab T4 or use %run phase1.py. The notebook includes an export cell. The original archive and weights are temporary Colab files in /content/diatoms_phase1. Local results.json includes validation curves and test scores as fractions.

[Kaggle UDE Diatoms in the Wild 2024](https://www.kaggle.com/datasets/michaelkloster/ude-diatoms-in-the-wild-2024) downloaded as 4,968,458,460 bytes. D100 entries total 1,522,402,325 bytes. All 67,594 grayscale images decoded. No repeated filenames or identical decoded images. See counts.csv for the 101 species. All 300 test source image IDs also occur in training. Evaluate separately on new slides before deployment.

Official split with 40,526 train, 13,531 validation and 13,537 test images. Aspect-preserving 96×96 resize with mean padding and training-set normalization. Random initialization, seed 42, no augmentation, unweighted cross-entropy, AdamW at 0.001 with cosine decay, batch 256, mixed precision, 12 epochs. ResNet-18 uses a grayscale 3×3 stem without initial max pooling. Selected by validation macro F1.

| Model | Epoch | Test accuracy | Top 3 | Macro F1 |
|---|---:|---:|---:|---:|
| MLP | 11 | 31.14% | 50.32% | 6.71% |
| CNN | 12 | 60.32% | 81.66% | 32.66% |
| ResNet-18 | 12 | 67.85% | 87.84% | 47.33% |
