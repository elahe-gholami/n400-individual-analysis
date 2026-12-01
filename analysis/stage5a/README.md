# Stage 5A source

This directory contains the unified Stage 5A real-label driver, input validator, and synthetic smoke test. The locked core, I/O helpers, and model lock are retained under `provenance/reference/n400_stage5a/n400_unified_stage5a/`. The real-label driver requires external M2/benchmark caches, the crosswalk, and fold assignment. It writes participant-level outputs; always direct those outputs to a private directory and never commit them. See [`../../docs/external_input_contract.md`](../../docs/external_input_contract.md).
