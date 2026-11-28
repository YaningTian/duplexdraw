# DuplexDraw optimization and release tracker

This is the execution checklist for the no-training latency, accuracy and
generality work. A stage is complete only after tests pass and its private
GitHub tag and release exist.

## Release baseline

- Status: completed
- Version/tag: `2.4.0` / `v2.4.0`
- Release: <https://github.com/YaningTian/duplexdraw/releases/tag/v2.4.0>
- Evidence: 46 tests passed; the unlicensed Voice-Light snapshot is ignored.

## Stage 1 — scheduling and semantic correctness

- Status: completed
- Target: `2.5.0` / `v2.5.0`
- [x] Isolate streaming ASR, offline ASR and image work in bounded executors.
- [x] Dispatch ASR only for a complete model chunk or final drain.
- [x] Record queue and inference dispatch metrics.
- [x] Never commit an incomplete clause merely because audio became silent.
- [x] Remove hesitation phrases conservatively without altering embedded text.
- [x] Pass the full regression and static validation suite (47 tests).
- [x] Push `main`, tag and create the private GitHub release.

Evidence: the local 5.546s Paraformer sample produced its first CPU result in
977ms and completed streaming inference in 1.59s after model load.

## Stage 2 — semantic stabilization and two-pass promotion

- Status: completed
- Target: `2.6.0` / `v2.6.0`
- [x] Add normalized operation signatures and unresolved-slot state.
- [x] Bind private candidates to ASR, scene and connection revisions.
- [x] Run final ASR and private planning concurrently.
- [x] Promote matching candidates; invalidate divergent or stale candidates.
- [x] Guarantee zero stale image publication in integration tests.
- [x] Push `main`, tag and create the private GitHub release.

## Stage 3 — pluggable and multilingual recognition

- Status: completed
- Target: `2.7.0` / `v2.7.0`
- [x] Add explicit ASR backend capabilities and compatibility mapping.
- [x] Integrate local SenseVoiceSmall final recognition for zh/en/ja/ko/yue.
- [x] Add optional language and actual capture settings to protocol v2.
- [x] Add audio-quality telemetry and conservative context handling.
- [x] Add a timeout-bounded optional turn-state provider with rule fallback.
- [x] Push `main`, tag and create the private GitHub release.

## Invariants

- Raw transcript and semantic normalization remain separate.
- Speculative work cannot mutate the durable scene before promotion.
- Stale connection, stream, ASR, scene or render revisions cannot publish.
- Final work has priority over speculative work.
- Optional models and services fail back to Paraformer and deterministic rules.
- Existing protocol-v2 clients and environment files remain compatible.

## 2.7.1 reliability follow-up

- [x] Timed-out native ASR jobs are admitted singly; later turns deterministically
  fall back rather than queue behind a non-cancellable thread.
- [x] Capture diagnostics remain finite, JSON-compatible browser values.
- [x] Browser microphone setup failures release acquired devices and contexts.
- [x] SenseVoice-only configuration validates explicitly and bypasses unavailable
  Paraformer final-pass assets.
