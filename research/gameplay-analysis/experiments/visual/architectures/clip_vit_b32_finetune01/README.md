# CLIP ViT-B/32 partial fine-tuning pilot 01

Extract into the existing gameplay_pipeline_v2 root. Requires the already installed
resnet18_snapshot01 experiment, its completed results and immutable snapshot,
and the existing Python environment with torch, transformers, Pillow, pandas,
numpy, scikit-learn, joblib and threadpoolctl. Uses locally cached
openai/clip-vit-base-patch32 and CLIPProcessor only; does not install or download.

Run from the project root in Windows CMD:

```
batch_scripts\run_clip_finetune01.bat preflight
batch_scripts\run_clip_finetune01.bat
```

The preflight checks the prior snapshot fingerprint and source/reference hashes,
validates image and existing CLIP cache identities, loads the local model and
checks the split encoder's output against the original encoder and historical
embeddings for two development images. No training in preflight.
If this fails, send the console error; do not change the old snapshot, original
feature caches, processor or model to get around a mismatch.

The default stage runs the same validation, builds a resumable prefix cache,
trains and scores four models, and packages the results. Rerun the same command
after an interruption; prefix chunks and completed epochs are reused. A damaged
cache or incompatible provenance stops rather than silently rebuilding. On
completion, upload only:

`artifacts\experiments\visual\clip_vit_b32_finetune01_results.zip`

Local weights and feature caches remain in `artifacts/experiments/visual/clip_vit_b32_finetune01/`.
No existing pipeline, master annotations or model weights are modified. The base
loader verifies nine original games but only the original six development games
enter the CLIP prefix cache/training/predictions. No newly acquired games or
reserved holdouts enter the experiment. The earlier three historical evaluation
games are not scored in this pilot.

## Paired design

Same fixed training membership as ResNet pilot 01: 3,579 development frames,
Minecraft and DOOM held out in separate folds. Seed 42, three epochs, batch 16,
2 CPU threads, AdamW (head LR .001, block LR .00001, weight decay .0001), no
augmentation and no threshold or epoch selection on evaluation folds. The head
is a 512-to-23 linear layer. Masked weighted BCE with the same class/game weights
and label eligibility as the ResNet pilot. Unknown labels and unsupported labels
have zero loss contribution; scores for unsupported labels are missing. Both
arms share identical initialized heads and identical batch order. Frozen arm:
only head updates. Partial arm: head and last vision transformer layer update;
post-layernorm, projection and all earlier parameters stay frozen. Text encoder
is not used or trained. Both arms normalize projected CLS embeddings before the
head, use deterministic eval mode for the encoder, and score at threshold .5.
Weights are fold-specific and are NOT deployment models.

Use the original CLIP image processor (including its existing crop behavior),
not the ResNet letterbox transform, to preserve comparability to prior frozen
CLIP results. This is an intentional distinction between encoders. Every prefix
chunk is compared to the original saved normalized embeddings; minimum cosine
must be >= .995 and mean >= .999. Full vision forward and split forward are
also checked with torch.testing.assert_close before training. A failure is a
compatibility blocker, not evidence about accuracy.

Cache 50 x 768 float32 tokens entering block 12 (549,734,400 bytes plus header).
The compressed chunk files are retained separately for restart and audit. Allow
at least 2 GiB disk space for cache and checkpoints (more if available). No
per-epoch image encoder recomputation before block 12. Cache generation may be
slower than ResNet. Results ZIP contains metrics, predictions, support,
provenance, timings and training history, not large weights/cache.

## Tests and limitations

`batch_scripts\run_clip_finetune01.bat self-test` tests synthetic weights and
both tuple/tensor transformer layer output conventions. The included
`smoke_cache.py` tests cache reuse, chunk reconstruction and provenance checks
with synthetic tensors. Both passed in authoring environment. Actual Hugging
Face model/library compatibility, original embedding parity and actual training
require local preflight and execution. No performance claims have been made.
The pilot tests only 16 matched tasks and two folds, one seed, three epochs.
Annotation quality is provisional. Do not tune on the reserved untouched games.
