# Validation record — private v03

Date: December 5, 2026 (Windows reports), followed by independent archive comparison in the assistant environment.

| Check | Result |
|---|---|
| Cached Windows environment, 103 transferred hashes and snapshots | Pass |
| Restored locked environment, 8 recovered hashes | Pass |
| Synthetic logistic/MLP training, held-out evaluation and saved-model inference | Pass |
| Synthetic annotation batching and safe merge | Pass |
| Frozen historical classifier and reference fingerprints | Pass |
| Historical logistic and MLP inference on cached and fresh features | Pass |
| Eight real SuperTux frames extracted, annotation template and batch created | Pass |
| CLIP cache (8 x 512 embeddings; 8 x 23 margins) | Pass |
| Metadata baseline summary, multi-interest summary, feedback summary | Exact bytes |
| Two historical configs and regenerated 180-profile CSV | Exact bytes |
| Historical image-dependent visual benchmark reproduction | Not verified |
| Real annotation review, expanded training membership and new representative export | Not verified |
| Distribution permission and final GitHub integration | Not approved |

The metadata report initially flagged two assertion failures. The later uploaded evidence contains all six comparison files. Each is byte-for-byte identical to its historical counterpart. All 366 numeric summary fields match, with zero maximum difference. The likely cause of the false alarms is unquoted comma-separated keys passed to a CMD batch subroutine; this diagnosis was not independently tested under CMD. The new checker compares exact bytes and avoids that argument-passing issue.

The raw Windows reports remain in the private v03 archive; they are intentionally not included in the media-free distribution. The metadata comparison JSON records hashes and the scope of validation. No new scientific experiments were performed in the v03 assembly. Neither the old raw report nor the frozen original outputs were altered.
