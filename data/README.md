# data/ (local only)

Everything in this folder except this README and `.gitkeep` is git-ignored. It holds private channel analytics and
annotation files.

| Path | Created by | Contents |
|---|---|---|
| `raw/Book1_filled.xlsx` | `scripts.import_research_data` | English channel export with reviewed Hook Text (authoritative) |
| `raw/Turkish-dataset_filled.xlsx` | 〃 | Turkish channel export with reviewed Hook Text (authoritative) |
| `raw/Hook_AI_Annotations.xlsx` | 〃 | Claude's preliminary codebook-v1.0a annotations of all 788 hooks |
| `raw/Hook_Human_Validation_A_corrected.xlsx` | 〃 | Annotator A (Hüseyin Furkan Yavuz), 20 hooks; corrected sheet saved 29 Dec 2026 (authoritative) |
| `raw/Hook_Human_Validation_B_corrected.xlsx` | 〃 | Annotator B (Yağız Ömür Arık), 20 hooks; corrected sheet saved 29 Dec 2026 (authoritative) |
| `raw/Hook_Human_Validation_A.xlsx`, `raw/Hook_Human_Validation_B.xlsx` | first import, 10 Dec 2026 | First submissions. Sheet B had inherited fields from sheet A. Superseded, kept as evidence, never overwritten and not used by the pipeline (`config.SUPERSEDED_FILES`) |
| `raw/MANIFEST.json` | 〃 | source path, size and SHA-256 of each copied file |
| `reference/supplementary_clip_groups.csv` | manual data review | 7 probable re-upload groups (S01–S07) that are not in codebook §9.5; used only to keep related videos on one side of every split |
| `processed/hooks_model_table.csv` | `scripts.prepare_data` | one row per video: hook text, duration, market, APV, label and label source, split group, use flags |
| `processed/dataset_inventory.json` | 〃 | counts and exclusions |

The original research folders are never modified. `import_research_data` only reads them.

`reference/supplementary_clip_groups.csv` has the columns `group_id, dataset, video_id, source_row, evidence`.
If the file is missing, the build warns, and evaluation becomes slightly optimistic because these probable
re-uploads can then fall on both sides of a split.

To keep the data somewhere else, set `RETENTIONLAB_DATA_DIR`. To keep the artifacts somewhere else, set
`RETENTIONLAB_ARTIFACTS_DIR`.
