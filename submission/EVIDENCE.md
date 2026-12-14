# VoiceKrishi evaluation evidence

## Paired command-model benchmark

Three speaker-group folds, nine groups, 88 original volunteer clips, and 32 epochs per fold. Fold-specific training examples alone determined normalization and the representative calibration samples. Public negatives were available for training. Each pair of TFLite exports came from the same fold weights. The comparison uses argmax before any firmware confidence/margin gates. Timings are warmed, single-threaded Mac TFLite `invoke()` only.

| Metric | Float32 | Full int8 |
|---|---:|---:|
| Export size | 15,428 B | 12,272 B |
| Correct out of 88 across held-out groups | 62 (70.5%) | 61 (69.3%) |
| Mac median inference | 0.0375 ms | 0.0261 ms |
| Mac p95 inference | 0.0405 ms | 0.0263 ms |
| ESP32 median inference | Unmeasured | 76 ms, deployed export |

The saved final exports agreed at 82/88 on the original volunteer clips used in development. Use the fold results to discuss speaker generalization and the ESP32 replay to discuss runtime behavior. The full machine-readable results are in [benchmark.json](benchmark.json).

## Held-out int8 confusion matrix

Rows are actual labels. Columns are predictions.

| Actual | START | STOP | Other | Recall |
|---|---:|---:|---:|---:|
| START | 17 | 0 | 5 | 17/22 (77.3%) |
| STOP | 3 | 13 | 6 | 13/22 (59.1%) |
| Other | 12 | 1 | 31 | 31/44 (70.5%) |

The most consequential error is an unintended START. The matrix is a clip-level measurement and does not include the phone wake gate. Firmware uses a confidence and runner-up margin gate. On the earlier physical board replay, two of 44 other volunteer clips passed as START. Keep false starts and missed stops visible in the presentation.

## Physical deployment

The ESP32 runs the 12,272-byte int8 model, uses a 42,172-byte tensor arena, and measured 45 ms median feature extraction plus 76 ms median inference in USB replay. The board and host made the same thresholded decisions on 118 fixtures. Those fixtures include training examples. The iPhone owner verified the voice flow and manual LED control. End-to-end field reliability and locked-screen duration were not measured under a controlled protocol.
