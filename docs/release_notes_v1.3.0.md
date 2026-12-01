# Release notes — v1.3.0

- Updated author order, spelling, affiliation, and corresponding-author email to the details confirmed for this release.
- Added Stage 4A/4B, Stage 4C, and Stage 5A source modules supplied in the review bundle.
- Added the Stage 4C aggregate power summary and machine-readable main/Supplementary manuscript tables.
- Recomputed Supplementary Tables S12, S13, S15, and S17 from the supplied Stage 5A archive.
- Added static Supplementary Figure S5 assets.
- Fixed external-input scripts so participant-level outputs require explicit private output directories.
- Fixed public figure rebuilding so generated PDFs/PNGs are written under ignored `build/` and cannot invalidate the release manifest.
- Removed generated build products and compiled Python artifacts from the release package.
- Added a table-level reproducibility matrix distinguishing independently checked outputs from manuscript-reported values.
