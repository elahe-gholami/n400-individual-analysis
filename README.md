# Individual-level detection of semantic incongruency in the N400 time window

**Public research-software release v1.3.0** for a retrospective within-dataset methodological comparison using OpenNeuro **ds004940, version 1.0.1**. The project compares fixed-window and latency-adaptive amplitude tests, their combined permutation test, and a spatiotemporal matched filter in active semantic judgment and ignored-speech recordings.

## Authors and affiliation

**Authors (in the order supplied for this release):** Elahe Gholami; Meysam Kharghani; Soomaayeh Heysieattalab; Farhad Farkhondeh Tale Navi.

**Affiliation:** Department of Cognitive Neuroscience, Faculty of Education Science and Psychology, University of Tabriz, Tabriz, Iran.

**Corresponding author:** Soomaayeh Heysieattalab — [heysieattalab@gmail.com](mailto:heysieattalab@gmail.com).

**Institutional ethics approval for the present secondary-analysis project:** `IR.TABRIZU.REC.1405.110`. The source experiment had separate ethics approval and consent procedures as reported by Toffolo et al. (2024).

## What is included

- Public analysis and inference code for the four empirical procedures.
- Stage 4A/4B cache-construction and null-calibration source code.
- Stage 4C signal-injection, benchmark-cache, and synthetic-smoke-test source code.
- Stage 5A unified analysis, validation, and synthetic-smoke-test source code.
- Aggregate, de-identified result tables and machine-readable manuscript/Supplementary tables.
- Five main-figure assets and five Supplementary-figure assets.
- A public-only figure rebuild command for the figures supported by public aggregate tables.
- External-input contracts, statistical assumptions, figure captions, and a reproducibility matrix.
- Automated privacy, integrity, aggregate-consistency, and synthetic-smoke tests.

The public release does **not** contain raw EEG, participant-level feature caches, participant identifiers, per-recording inference outputs, private validation inputs, or the full upstream continuous-EEG preprocessing pipeline. No participant-level CSV/NPZ caches or internal review bundles should be uploaded with this release.

## Research question and interpretation

The study asks whether a method ranking obtained under synthetic signal injection transfers to individual statistical decisions for the empirical semantic contrast. Empirical rejections are statistical outcomes under the stated inferential assumptions; they are not validated diagnostic classifications of participants. The analysis is retrospective and within-dataset. The dataset also contributed to method development, so the results are not an independent validation.

The source study described the paradigms as active and passive. This repository uses **active semantic judgment** for the source active condition and **ignored speech** for the source passive condition, in which participants watched a silent video and were instructed to ignore spoken sentences. These labels describe task instructions and do not establish absence of attention or semantic processing.

## Quick start

Python 3.12 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify_public_release.py
python rebuild_public_outputs.py
```

`verify_public_release.py` verifies the release manifest, privacy boundary, public aggregate checks, and synthetic smoke tests. `rebuild_public_outputs.py` rebuilds the five figures that can be regenerated from public aggregate inputs: Figures 2, 3, and 5, and Supplementary Figures S1 and S3. Other supplied figure assets are retained as publication assets because their participant-level source inputs are not part of this public package.

## Reproducibility scope

This is a **code-and-aggregate-output release**, not a raw-EEG-to-results turnkey pipeline. The public files support verification of aggregate results, inspection of the Stage 4A/4B/4C/5A analytical source, execution of synthetic smoke tests, and rebuilding the five aggregate-supported figures.

Full feature-level recomputation of the 168 archived individual permutation tests and the 42 complete-item-pair sensitivity units requires the separate derived-feature validation bundle described in [`docs/external_input_contract.md`](docs/external_input_contract.md). The original 94,080-repetition simulation archive is represented publicly by aggregate summaries; the repetition-level records are not included. The full upstream continuous-EEG preprocessing pipeline is outside this release.

Some REV4 table values are available only as manuscript-reported aggregate summaries because the corresponding participant-level SME, waveform, paired-filter, or cache inputs were not included in the supplied review bundle. Their status is explicitly identified in [`docs/reproducibility_matrix.md`](docs/reproducibility_matrix.md) and `manuscript_tables/table_status.csv`. Transcribed manuscript tables are not presented as independent recomputations.

## Repository organization

| Location | Purpose |
| --- | --- |
| `analysis/inference/` | Empirical permutation and complete-pair inference scripts |
| `analysis/stage4ab/` | Stage 4A/4B model, cache, and null-calibration source |
| `analysis/stage4c/` | Stage 4C injection and benchmark-cache source |
| `analysis/stage5a/` | Unified Stage 5A driver, input validator, and synthetic smoke test |
| `analysis/` | Summary, robustness, and figure-rendering scripts |
| `results/` | Public aggregate, de-identified outputs |
| `manuscript_tables/` | Machine-readable transcriptions and reconciled tables from the REV4 manuscript package |
| `figures/` | Publication figure assets, including static Supplementary Figure S5 |
| `docs/` | Methods, assumptions, external-input contract, captions, and reproducibility matrix |
| `provenance/` | Model lock and public-release SHA-256 manifest |
| `tests/` | Public integrity, privacy, consistency, and synthetic-smoke tests |

## Source dataset and article

Toffolo, K. K., Freedman, E. G., & Foxe, J. J. (2024). Neurophysiological measures of covert semantic processing in neurotypical adolescents actively ignoring spoken sentence inputs: A high-density event-related potential (ERP) study. *Neuroscience, 560*, 238–253. https://doi.org/10.1016/j.neuroscience.2024.10.008

Dataset: OpenNeuro ds004940, version 1.0.1. https://doi.org/10.18112/openneuro.ds004940.v1.0.1

If you use or adapt this software, cite this repository using `CITATION.cff` and retain the notice required by the MIT License. When relevant, also cite the source article and dataset above.

## License

The analysis software is released under the [MIT License](LICENSE).
