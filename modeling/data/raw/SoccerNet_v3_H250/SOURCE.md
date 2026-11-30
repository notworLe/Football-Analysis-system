# Dataset Provenance — `SoccerNet_v3_H250`

- **Dataset name:** `SoccerNet_v3_H250` (YOLO normalized annotation format)
- **Version:** `1.0` (published 2023-04-07)
- **Official source (Zenodo):** https://zenodo.org/records/7808511 (DOI: `10.5281/zenodo.7808511`)
- **Official repository & paper:**
  - Dataset repo: https://github.com/kmouts/SoccerNet_v3_H250
  - Paper: Moutselos, K., & Maglogiannis, I. (2023). *Setting a Baseline for long-shot real-time Player and Ball detection in Soccer Videos*. (`modeling/docs/2311.06892v1.pdf`)
- **License:** CC BY 4.0 (mandatory attribution: *Moutselos, K., & Maglogiannis, I. (2023). SoccerNet_v3_H250 (Version 1.0) [Dataset]. Zenodo.*)
- **Archive & integrity:** `YOLO.zip` (~2.5 GB), Zenodo MD5 `cdc2401a3275615da894a1b8edfec119`
- **Local extraction date (recorded):** `2026-11-30`
- **Local directory layout (immutable raw data):**
  - `train/images`: `14,368` files · `train/labels`: `14,368` files (+ `train/labels.cache`)
  - `valid/images`: `2,726` files · `valid/labels`: `2,726` files (+ `valid/labels.cache`)
  - `test/images`: `2,692` files · `test/labels`: `2,692` files
  - **Total:** `19,786` images / `19,786` label files (matches Table/Section II-A.4 of paper `2311.06892v1.pdf`).
- **Classes:** `0: ball`, `1: person` (merges all 7 human classes from SoccerNet-v3: left/right player, left/right goalkeeper, main/side referee, staff).
- **Immutability notes:**
  - Do **not** modify or delete any file under `train/`, `valid/`, or `test/`.
  - Pre-existing `train/labels.cache` and `valid/labels.cache` files come from the extracted archive and are left untouched; all local audit/EDA scripts read directly from `.jpg` and `.txt` files.
