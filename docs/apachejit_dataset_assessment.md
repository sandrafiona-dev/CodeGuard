# ApacheJIT dataset acquisition and schema validation

**Phase 2, Step 8.** The files below were acquired from the official Zenodo ApacheJIT record and inspected locally. The CSV contents were preserved without value edits. No Git repositories were cloned and no Java files or model artifacts were generated.

## Source and licensing

- Official dataset: [Zenodo record 5907002](https://zenodo.org/records/5907002), DOI [10.5281/zenodo.5907002](https://doi.org/10.5281/zenodo.5907002).
- Official project and dataset description: [hosseinkshvrz/apachejit](https://github.com/hosseinkshvrz/apachejit).
- The official record’s linked update (record 5907847) provides the replication ZIP used to obtain all four published CSVs. Only the four CSVs were retained in this project; the temporary downloaded ZIP was removed after extraction.
- Zenodo’s Rights/License field is blank on the inspected record. The repository page does not identify a dataset license. No license is inferred; check with the dataset authors before redistributing or relying on reuse rights.

## Files acquired

All files are under `datasets/raw/apachejit/` and are unmodified CSVs.

| File | Bytes | Rows (excluding header) | MD5 verification |
| --- | ---: | ---: | --- |
| `apachejit_total.csv` | 16,467,692 | 106,674 | Matches Zenodo record checksum `98e102741020b3b13798d1e10a350689` |
| `apachejit_train.csv` | 7,038,900 | 44,834 | Matches Zenodo record checksum `b744138eadb6efa8822ff2e2038702ad` |
| `apachejit_test_large.csv` | 4,689,193 | 30,111 | No checksum published in the inspected Zenodo file listing |
| `apachejit_test_small.csv` | 1,167,149 | 7,526 | No checksum published in the inspected Zenodo file listing |

## Actual schema

All four files have the same 18 headers and the same inferred types. Types below were inferred by parsing every nonempty value (CSV has no embedded type metadata).

| Column | Inferred type | Meaning/group |
| --- | --- | --- |
| `commit_id` | string | Commit identifier (40-character hexadecimal SHA) |
| `project` | string | Apache project identifier |
| `buggy` | boolean | Defect label: `True` means bug-inducing; `False` means clean |
| `fix` | boolean | Whether the commit is a bug-fixing commit |
| `year` | integer | Year field |
| `author_date` | integer | Commit date/time value |
| `la` | integer | Lines added |
| `ld` | integer | Lines deleted |
| `nf` | integer | Files changed |
| `nd` | integer | Directories changed |
| `ns` | integer | Subsystems/modules changed |
| `ent` | float | Change entropy |
| `ndev` | float | Developers who touched changed files |
| `age` | float | Average time since prior change to affected files |
| `nuc` | float | Unique prior changes to affected files |
| `aexp` | integer | Author experience |
| `arexp` | float | Author recent experience |
| `asexp` | float | Author subsystem experience |

`commit_id`, `project`, and `buggy` are the key identity/label fields. Historical/change metrics are `fix`, `year`, `author_date`, `la`, `ld`, `nf`, `nd`, `ns`, `ent`, `ndev`, `age`, `nuc`, `aexp`, `arexp`, and `asexp`.

## Validation results

| File | Missing cells | Duplicate full rows | Duplicate `(project, commit_id)` pairs | Malformed hashes | `buggy=True` | `buggy=False` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `apachejit_total.csv` | 0 | 0 | 0 | 0 | 28,239 | 78,435 |
| `apachejit_train.csv` | 0 | 0 | 0 | 0 | 22,421 | 22,413 |
| `apachejit_test_large.csv` | 0 | 0 | 0 | 0 | 5,818 | 24,293 |
| `apachejit_test_small.csv` | 0 | 0 | 0 | 0 | 1,448 | 6,078 |

Every commit identifier matched `^[0-9a-fA-F]{40}$`. Label values were exactly `True` and `False`; no missing or other label values were found. No full-row duplicates were found.

All rows in each published train/test CSV match a `(project, commit_id)` pair in `apachejit_total.csv`: train 44,834/44,834; large test 30,111/30,111; small test 7,526/7,526. The train set shares 0 pairs with either test file. The small test shares 7,526 pairs with the large test, so it is fully contained in the large test as described by the publisher.

## Validation method and limits

Run the read-only inspector from the project root:

```powershell
rtk proxy python backend/scripts/inspect_apachejit.py
```

The inspector uses Python’s CSV reader, treats blank and common null tokens as missing, infers primitive types from nonempty values, checks full-row and project/hash duplicates, validates 40-character hexadecimal hashes, reports label counts, and checks subset overlaps. It does not modify the CSVs or resolve commits against Git repositories. Dataset statistics therefore establish CSV integrity and set membership only; they do not establish that repositories or commits remain available.

## Acquisition notes

The official Zenodo listing identified the full and train CSV sizes/checksums. The updated replication archive contained the four named CSVs; these were extracted byte-for-byte by ZIP member into this directory. The total and train CSV MD5 values match the checksums listed by Zenodo. The large and small test CSVs were checked for readability and schema/integrity but had no listed record checksum to compare against.
