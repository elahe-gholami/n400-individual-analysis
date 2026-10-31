# Individual semantic incongruency detection in the N400 window

Public analysis-code and aggregate-output release for a retrospective methodological study using OpenNeuro **ds004940, version 1.0.1**. The project compares amplitude-based individual N400-window tests with a spatiotemporal matched filter in active semantic judgment and ignored-speech recordings.

## What is included

This repository contains:

- analysis and inference code used for the methodological comparison;
- aggregate, de-identified result tables needed to verify the reported summaries;
- publication figure assets directly related to the study;
- a public-only figure rebuild script for outputs supported by the included aggregate tables;
- concise methodological and input-contract documentation;
- automated integrity/privacy tests;
- citation metadata and the MIT License.

Participant-level derived feature caches, participant identifiers, raw EEG, private validation inputs, Supplementary Information documents, and internal review materials are **not** included.

## Project authors and ethics

**Authors:** Elahe Gholami; Meysam Kharghani; Farhad Farkhondeh Tale Navi; Soomaayeh Heysieattalab.

**Affiliation:** Department of Cognitive Neuroscience, Faculty of Education and Psychology, University of Tabriz, Tabriz, Iran.

**Corresponding author:** Soomaayeh Heysieattalab — heysieattalab@tabrizu.ac.ir; ORCID: https://orcid.org/0000-0001-8325-4476.

**Institutional ethics approval for the present secondary-analysis project:** `IR.TABRIZU.REC.1405.110`. The source experiment had separate ethics approval and consent procedures as reported by Toffolo et al. (2024).

## Research question

The study asks whether a method ranking obtained under synthetic signal injection transfers to individual decisions for the empirical semantic contrast. The public repository supports inspection of the analysis logic, aggregate outputs, and the subset of figures that can be regenerated without participant-level derived inputs.

## Quick start

Python 3.12 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify_public_release.py
python rebuild_public_outputs.py
```

`verify_public_release.py` checks the public file manifest and privacy/integrity tests. `rebuild_public_outputs.py` regenerates the figures supported by the aggregate tables included here.

## Reproducibility scope

This is a **code-and-aggregate-output release**, not an end-to-end raw-EEG reconstruction. Participant-level permutation inference and complete-item-pair recomputation require derived inputs that are intentionally excluded from the public repository. The expected external input structure is documented in `docs/external_input_contract.md`.

The source EEG remains publicly available from OpenNeuro ds004940 v1.0.1.

## Repository organization

| Location | Purpose |
| --- | --- |
| `analysis/` | Analysis, inference, and robustness code |
| `results/` | Aggregate, de-identified result tables |
| `figures/` | Study figure assets |
| `docs/methods.md` | Methodological and reproduction-scope notes |
| `docs/figure_captions.md` | Figure descriptions |
| `docs/external_input_contract.md` | Boundary for non-public participant-level derived inputs |
| `provenance/public_release_sha256.json` | SHA-256 manifest for the public bundle |
| `tests/` | Public privacy and integrity tests |
| `verify_public_release.py` | Public release verification |
| `rebuild_public_outputs.py` | Public-only figure rebuild |
| `.github/workflows/` | Automated verification workflow |

## Task labels

The source study described the two paradigms as active and passive. This repository uses **active semantic judgment** for the source active condition and **ignored speech** for the source passive condition (silent-video viewing while spoken sentences were to be ignored). Legacy computational identifiers are retained only where required for compatibility with archived analysis inputs.

## Selected figure

![Simulation-to-empirical transfer gap](figures/simulation_empirical_transfer.png)

## Privacy boundary

The repository contains no raw EEG, participant-level feature caches, participant-level result tables, or source participant identifiers. Aggregate outputs are retained only where they support the reported analyses and public figure verification.

## Source and citation

Toffolo, K. K., Freedman, E. G., & Foxe, J. J. (2024). Neurophysiological measures of covert semantic processing in neurotypical adolescents actively ignoring spoken sentence inputs: A high-density event-related potential (ERP) study. *Neuroscience, 560*, 238–253. https://doi.org/10.1016/j.neuroscience.2024.10.008

Dataset: https://doi.org/10.18112/openneuro.ds004940.v1.0.1

If you use or adapt the analysis code, please cite this repository using `CITATION.cff` and retain the copyright and license notice required by the MIT License. When relevant, also cite the source article and OpenNeuro dataset above.

## License

The analysis software is released under the [MIT License](LICENSE).
