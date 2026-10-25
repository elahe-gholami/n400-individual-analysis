# Release scope

This prepared release supports feature-level permutation reproduction and summary reproduction. It supersedes the earlier summary-only package.

The full entry point reruns all 168 original tests with 4,999 permutations, the four-method complete-pair sensitivity, exact paired method comparisons, manuscript summary tables, participant-bootstrap simulation intervals and four figures. A successful local execution is recorded in `results/run_status.json`; the GitHub Actions workflow has not yet run on the destination repository.

Continuous EEG preprocessing, feature extraction, the original 94,080 simulation evaluations and original measurement-precision bootstrap are not rerun. The included simulation and precision derivatives retain their archived status. No new external sample or corrected exploratory mixed model is supplied.

The owner will upload the package. No branch, commit or pull request has been written remotely by its preparation. The destination repository could not be inspected through the current GitHub connection, which returned 404. Existing remote content, including any license, therefore requires comparison before merging. Follow `docs/upload_guide.md`.

The original numerical core and its specification are retained unchanged for source verification. The extensions configuration is reduced to the two settings actually used here: global seed and paired-eligibility column. Unused machine-specific paths have been removed. The new manifest describes these packaged bytes. Historical source identifiers remain isolated as provenance and compatibility information.
