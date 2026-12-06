# ResNet-18 partial fine-tuning — development pilot 01

Extract at gameplay_pipeline_v2 root, alongside the previously installed resnet18_snapshot01 experiment. Requires its completed local run, original source/reference files, preserved snapshot, images, and CLIP caches. No package installation, shared source modification, or new game discovery. Use the existing Python environment. The adapter validates the full historical snapshot but only the six development games enter feature extraction, training or scoring. No reserved games accessed.

Run from CMD:

    batch_scripts\run_resnet_finetune01.bat preflight
    batch_scripts\run_resnet_finetune01.bat

Optional: `self-test` (random weights/synthetic data), `package` (completed run only). The default command runs and packages. Results: `artifacts\experiments\visual\resnet18_finetune01_results.zip`. Weights, optimizer states and cache remain local under `artifacts/experiments/visual/resnet18_finetune01/`. Repeat the default command after interruption; completed epochs are resumed and an intact prefix cache is reused. Interrupted prefix extraction restarts; interrupted epochs restart. Do not change source or configuration mid-run. Do not launch concurrently with other expensive jobs.

## Protocol

Fixed pilot, seed 42, three epochs, batch size 16, two CPU threads, two held-out development folds (Minecraft and DOOM, legacy id doom_eternal). Chosen to contrast a middle-sized and dominant game. For each fold train on the other five games. Identical head initialization, sample order, full eligible training membership and 23-output linear head for both conditions. Frozen ResNet versus trainable final residual group (layer4). The preceding layers are frozen with fixed BN running statistics; layer4 BN running statistics also remain fixed, but affine parameters can train in partial mode. Global average pooling and L2 normalization match the preceding frozen benchmark. Use masked BCE with equal total mass per eligible label, balanced class/game weights within each label; minimum five examples and two games per training class. No augmentations. AdamW learning rates 0.001 head, 0.00001 layer4; weight decay 0.0001. No tuning or early stopping on held-out folds, only final-epoch scoring. The full pilot uses all eligible screenshots in each training fold, not randomly split frames.

Cache 3,579 float32 layer3 tensors of shape 256x14x14 (approximately 719 MB / 685 MiB) using memory-mapped disk storage. Cache includes no historical evaluation games. Exact image hashes, prefix state, source and cache hashes verified. Checkpoints require additional disk space; allow at least 2 GB free. No cold-cache runtime estimate. Training weights are not in the small reporting ZIP. Pretrained encoder state verified against the actual previous benchmark. Metrics include AUC, AP, balanced accuracy, sensitivity, specificity, precision, counts, classifier eligibility and prediction times. Summary uses matched eligible game-label pairs with at least five positive and five negative evaluation examples. No calibration; default 0.5 threshold.

## Limitations

A two-fold, one-seed, fixed-three-epoch pilot is a feasibility and initial signal test, not full architecture selection. Neither the historical comparison games nor untouched holdouts are scored. If promising, run all six development folds, multiple seeds, and inner game-level validation for early stopping and any tuning; freeze selection criteria before untouched evaluation. Frozen shared linear head differs from prior independently fitted logistic/MLP probes, so the primary comparison is within this pilot. The entire real local dataset and pretrained Windows execution have not been tested here. Synthetic CPU tests exercise prefix cache reuse, paired initialization, frozen and trainable weights, masked gradient and checkpoint reload. No dependency changes needed if the previous runner worked.
