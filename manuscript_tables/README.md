# Machine-readable manuscript tables

These CSVs provide machine-readable copies of the tables in the REV4 main manuscript and Supplementary Information. They are intended for cross-checking the manuscript against the public aggregate outputs.

- Main Tables 1–3 are transcribed from the final manuscript DOCX.
- Supplementary Tables S1–S17 are transcribed from the final Supplementary Information DOCX, except S12, S13, S15, and S17, which were independently recomputed from the supplied 168-row Stage 5A unit-model archive and checked against the displayed manuscript values.
- Supplementary Table S2 combines the Active semantic judgment and Ignored speech subtables into one CSV with a `Task` column.
- `table_status.csv` states which tables reconcile to public aggregates, were recomputed from supplied aggregate archives, or remain manuscript-reported because the required private source inputs were not supplied.

**Important:** A transcription of a manuscript-reported table is not an independent recomputation. In particular, Main Table 3 and Supplementary Tables S4, S7, S8, S11, S14, and S16 contain values that cannot all be regenerated from the supplied public review bundle. See [`../docs/reproducibility_matrix.md`](../docs/reproducibility_matrix.md). No participant identifiers or per-recording rows are included in these CSVs.
