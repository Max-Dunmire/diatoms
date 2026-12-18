# P4-07 · checkpoint screen

The verified B2-DeiT-d100v1-s42 control uses 224 px inputs, 16 px patches, 384 features, 12 blocks, six heads and CLS pooling. The 96 px DeiT comparison interpolates positions. Avoid confounding objective, attention structure and image size.

* The [Facebook MAE family](https://huggingface.co/facebook/vit-mae-base) and [timm ViT-B MAE](https://huggingface.co/timm/vit_base_patch16_224.mae) provide larger encoders. Defer Base until the scaling decision.
* The [ImageNet reference from FunAILab](https://huggingface.co/FunAILab/vit_small_patch16_224.mae_iid_in1k/tree/b5fa2c0fc7486430b9b2aa8fd71eb4e3e5d51902) specifies 12 heads. Changing the head count would change attention even when tensor shapes load. The streaming baseline uses video.
* The [MedMAE conversion](https://huggingface.co/1aurent/vit_small_patch16_224.medmae_in1k_mae/tree/551e05ea19b398dcda7939401146226255a51672) lists a plausible small architecture, but the config has an augreg tag and the short model card supplies no original checkpoint digest, ImageNet stage history or attention details. The repository name alone is insufficient evidence of the initialization.

No weight download or training. Next verify the original pretraining record and conversion, including attention count, or compare a documented matched pair at the later size gate. Do not claim an objective effect from this screen.
