# Provenance of the OpenPhenom predictions

- `predictions_openphenom_before_run.md` is the prediction text exactly as first written, recovered from the
  Claude Code session log. The log records the file write at 2026-11-19 11:23:38 UTC.
- The OpenPhenom run (Kaggle kernel `cpvfm-step1e-openphenom`, version 1) was pushed at 2026-11-19 11:26:08 UTC
  according to the same log. Kaggle shows the kernel version and its run time on its own server.
- `predictions_openphenom.md` is the same text with an "Outcome" section appended after the run.
  On 2026-11-20 the p value in outcome 3 was corrected from 0.023 to 0.022 (exact McNemar p = 0.02246).
- These files were committed to git on 2026-11-20. A local commit date is set by this computer, so it is
  not independent proof. Independent timestamps require pushing the commit to an outside service
  (for example GitHub) or an OpenTimestamps proof.
