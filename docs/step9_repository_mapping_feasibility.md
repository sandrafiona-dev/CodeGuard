# Step 9: ApacheJIT repository mapping and Java diff feasibility

## Scope and result

This was a read-only feasibility experiment on a deterministic 150-row sample of `datasets/raw/apachejit/apachejit_total.csv`. No model was trained, no embeddings were generated, no source files or dataset values were edited, and no backend application or test code was changed. Temporary bare, blob-filtered repository clones were used for lookup and diff inspection; no working trees were checked out.

**Result:** 150/150 sampled dataset rows (100%) mapped to an Apache repository and resolved to the exact full commit SHA. Every matched commit had an available first parent and yielded a nonempty textual Java diff. This supports proceeding to a larger extraction experiment, with the Hadoop repository mapping and dataset-label limitations described below.

## Dataset inspection

The source was the unmodified `datasets/raw/apachejit/apachejit_total.csv` (106,674 rows). It contains 15 distinct project identifiers and 106,674 distinct commit IDs. No commit ID occurs under more than one project.

| Dataset project | Rows | Buggy | Clean |
| --- | ---: | ---: | ---: |
| `apache/activemq` | 6,126 | 1,404 | 4,722 |
| `apache/camel` | 22,700 | 3,078 | 19,622 |
| `apache/cassandra` | 8,159 | 3,117 | 5,042 |
| `apache/flink` | 11,691 | 2,811 | 8,880 |
| `apache/groovy` | 8,059 | 1,614 | 6,445 |
| `apache/hadoop` | 11,964 | 0 | 11,964 |
| `apache/hadoop-hdfs` | 2,907 | 2,222 | 685 |
| `apache/hadoop-mapreduce` | 1,321 | 838 | 483 |
| `apache/hbase` | 8,730 | 3,782 | 4,948 |
| `apache/hive` | 6,842 | 4,223 | 2,619 |
| `apache/ignite` | 12,036 | 2,439 | 9,597 |
| `apache/kafka` | 2,384 | 1,115 | 1,269 |
| `apache/spark` | 1,465 | 632 | 833 |
| `apache/zeppelin` | 1,451 | 622 | 829 |
| `apache/zookeeper` | 839 | 342 | 497 |
| **Total** | **106,674** | **28,239** | **78,435** |

## Sampling method

- Seed: `20261221`.
- PRNG: Python standard-library `random.Random(20261221)` and `sample`.
- Project iteration: sorted project identifiers.
- Per stratum: five `buggy=True` and five `buggy=False` rows for each project with both labels. Apache Hadoop (`apache/hadoop`) has no `buggy=True` rows, so its ten rows are sampled from `buggy=False`.
- The output is restored to source CSV row order and retains every original field/value.

This yields 10 rows per project, 70 buggy and 80 clean rows, 150 total. The reproducible source sample is [step9_sample_commits.csv](../datasets/processed/step9_sample_commits.csv). The per-row lookup and diff results are [step9_commit_results.csv](../datasets/processed/step9_commit_results.csv).

## Repository mapping and evidence

For the ordinary project identifiers, the dataset slug matches an Apache-owned GitHub repository with the same slug. Each URL below is the ASF project repository/mirror used for exact SHA checks:

| Dataset project | Repository used |
| --- | --- |
| `apache/activemq` | [apache/activemq](https://github.com/apache/activemq) |
| `apache/camel` | [apache/camel](https://github.com/apache/camel) |
| `apache/cassandra` | [apache/cassandra](https://github.com/apache/cassandra) |
| `apache/flink` | [apache/flink](https://github.com/apache/flink) |
| `apache/groovy` | [apache/groovy](https://github.com/apache/groovy) |
| `apache/hadoop` | [apache/hadoop](https://github.com/apache/hadoop) |
| `apache/hadoop-hdfs` | [apache/hadoop](https://github.com/apache/hadoop) |
| `apache/hadoop-mapreduce` | [apache/hadoop](https://github.com/apache/hadoop) |
| `apache/hbase` | [apache/hbase](https://github.com/apache/hbase) |
| `apache/hive` | [apache/hive](https://github.com/apache/hive) |
| `apache/ignite` | [apache/ignite](https://github.com/apache/ignite) |
| `apache/kafka` | [apache/kafka](https://github.com/apache/kafka) |
| `apache/spark` | [apache/spark](https://github.com/apache/spark) |
| `apache/zeppelin` | [apache/zeppelin](https://github.com/apache/zeppelin) |
| `apache/zookeeper` | [apache/zookeeper](https://github.com/apache/zookeeper) |

The Hadoop, HDFS, and MapReduce project names are all mapped to Apache’s Hadoop monorepo for this experiment. The official repository exposes `hadoop-hdfs-project` and `hadoop-mapreduce-project` modules in its tree ([repository listing](https://github.com/apache/hadoop)). All 30 sampled commit IDs for those three dataset identifiers were present as exact commit objects in the monorepo. The resulting sampled diff paths included the corresponding Hadoop, HDFS, or MapReduce source areas. This is direct commit/path evidence for the mapping, not a substitution of a nearby or similarly named commit.

Initial checks against the archived component mirrors `apache/hadoop-hdfs` and `apache/hadoop-mapreduce` found 14 sampled SHA misses (7 in each). Each of those exact, unchanged full SHA values was then verified in `apache/hadoop`; they resolved there and produced diffs in the relevant module paths. The final per-row results record the monorepo URL and evidence. Those initial misses are not counted as missing commits in the final status.

The other 12 distinct repository URLs plus the Hadoop monorepo account for 13 repository URLs for 15 dataset project identifiers. In every case, the owner is the Apache GitHub organization and the project/repository identity was checked against the official repository page. This maps project identity; it does not claim GitHub is the canonical write remote for ASF development.

## Commit and Java diff method

For each sampled row:

1. Open the mapped repository’s bare clone and require the dataset `commit_id` to resolve as a Git commit object.
2. Resolve the full SHA and classify it as exact only when it equals the 40-character dataset value. No abbreviated matches were found.
3. Read the first parent SHA and verify it is present as a commit object. Root commits would use Git’s empty tree as the diff base; no sampled root commit occurred.
4. Use the commit’s first-parent diff for all normal and merge commits.
5. List changed paths, count `.java` paths, read `--numstat`, and retrieve a unified textual Java diff. A usable Java diff means the command succeeded and returned a nonempty, non-binary text patch for at least one changed Java path.

No extracted diff was written into the repositories or project workspace. Only its metrics and status are recorded in the results CSV.

## Feasibility results

| Measure | Result | Denominator/definition |
| --- | ---: | --- |
| Sampled commits | 150 | All rows in sample CSV |
| Verified repository mappings and exact full commit matches | 150 (100%) | 150 sampled rows |
| Exact full commit matches | 150 | Full resolved SHA equals dataset SHA |
| Abbreviated matches | 0 | Not applicable; all dataset values are full 40-character SHAs |
| Missing commits | 0 | After checking verified Hadoop monorepo mapping |
| Ambiguous or uncertain mappings | 0 | Sample mappings have a repository and commit/path evidence |
| Available first parents | 150 | All 150 exact commit matches; no roots |
| Usable Java diffs retrieved | 150 (100%) | 150 exact matches with verified parent |
| Commits with no Java changes | 0 | 150 exact matches |
| Failed Java diff retrievals | 0 | 150 exact matches |
| Changed Java files across sample | 839 | Sum of per-commit changed Java file counts |
| Java line additions / deletions | 26,282 / 12,772 | Sum of Git numstat over sampled Java diffs |

**Mapping success rate:** 150 exact matches / 150 sampled rows = **100%**.

**Java diff retrieval success rate:** 150 usable diffs / 150 exact matches with available parent = **100%**. It is also 150/150 (100%) using all sampled rows as the denominator. No failed diff command or no-Java-change case occurred.

Exact per-row full SHAs, parent SHAs, URL, changed-file and Java-file counts, Java additions/deletions, success flags, and failure reasons are in `datasets/processed/step9_commit_results.csv`.

## Limitations and recommendation

- This 150-row trial is stratified by project and label for feasibility coverage. It is not an evaluation split and is not representative of ApacheJIT’s overall class balance.
- Apache Hadoop’s total-dataset rows are all clean-labelled. This sampling design keeps that project represented, but the experiment does not evaluate defect-class behavior for Hadoop.
- ApacheJIT `buggy` is the publisher’s commit-level defect label. The experiment verifies source availability, not label correctness or SZZ ground truth.
- Commit availability can change across repository mirrors or history migrations. Hadoop component SHAs demonstrate why verification must use the exact full hash and inspect module paths; project-name-to-repository matching alone is insufficient.
- A successful diff retrieval does not guarantee that the later CodeBERT input policy will accept the patch (for example, very large diffs, generated files, or deleted files may need explicit handling).
- This sample establishes that a larger extraction experiment is technically practical. Before scaling, retain the explicit Hadoop monorepo mapping, log commit and diff failures per row, and specify file filtering and size limits. Do not interpret these feasibility counts as model performance.
