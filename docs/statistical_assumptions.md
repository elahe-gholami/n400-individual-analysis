# Statistical assumptions and inferential scope

## Stimulus pairing and presentation

The ds004940 materials are derived from a sentence set in which congruent and incongruent exemplars share a sentence context and differ in the final word. Both members of a pair are presented. Source documentation describes a prespecified, pseudorandomized presentation sequence and provides order-group coding according to which member appeared first. It does not document independent random assignment of congruency labels within each item pair.

## Archived label-shuffle analysis

The locked historical analysis performs 4,999 label permutations within participant, task, and item fold. Item-grouped folds prevent leakage between training and held-out items, but grouping does not itself establish label exchangeability. The archived p-values are therefore reproduced exactly as historical inferential outputs but are not described as exact design-based randomization p-values.

## Complete-item-pair sensitivity analysis

The retrospective pair-preserving analysis retains complete congruent-incongruent item pairs and applies one random sign to each pair difference. All supervised window/template selection is repeated inside every sign-flip sample. This procedure preserves known pairing, but its exactness requires joint sign symmetry of the pair-difference vector about zero (or a stronger within-pair exchangeability condition). The source presentation scheme does not guarantee that assumption, and serial/block dependencies may remain. The analysis is therefore interpreted as a robustness/sensitivity analysis. Agreement with the archived label shuffle does not validate either null model.

## Multiplicity and individual decisions

Benjamini-Hochberg adjustment is applied separately within each method-by-task family of 21 recording-level p-values. This controls false discovery rate within the stated family. A recording-level rejection remains a statistical decision under the specified model and is not a validated diagnostic classification of the participant.

## Simulation calibration

Zero-amplitude injection summaries provide empirical rejection estimates under the archived shuffled-background simulation. They are finite-simulation calibration diagnostics, not exact Type I error guarantees and not post hoc thresholds for the empirical permutation tests.

## Reproducibility boundary

The public release supports aggregate-output verification and figure rebuilding. Exact participant-level recomputation requires the external derived-feature bundle described in `external_input_contract.md`. Continuous-EEG preprocessing, feature extraction, the original signal-injection engine, and the original measurement-precision bootstrap are outside the end-to-end scope of the public release.
