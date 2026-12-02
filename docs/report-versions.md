# Report editions and original-study retention

The **original study, v1** is retained separately from the **extended final
report, v2**. Later findings do not replace the original scores or rewrite
completed experiment snapshots. The original version has no corpus-transfer
results; the extended report contains both stages and identifies the follow-up.
On December 2, the instructor's eight-page limit produced a separate,
self-contained course edition covering both stages. It does not refer its
reader to the extended paper or external results. Academic references count
toward the eight-page total.

| Edition | Public PDF | Scope |
| --- | --- | --- |
| Original study v1 | [Preserved original paper](../output/pdf/original-study-v1-public.pdf) | Original matched training, validation, case-loss ablation and122-forward held-out study;10 pages |
| Extended report v2 | [Current final paper](../output/pdf/turkish-punctuation-report.pdf) | Original findings plus train-only corpus evidence and52-forward supplemental controlled transfer |
| Course edition | [Editable article](../report/course-paper.tex) | Eight pages including references; student PDF stays local |

The current final-report PDFs received an editorial revision on December 2:
impersonal academic language and one sentence disclosing Codex assistance
throughout the project. Experimental content, metrics and page counts are
unchanged. The unrevised PDFs and sources are preserved under
`artifacts/publication/report-language-2026-12-02/before/`; immutable historical
archives are not rewritten. The original public PDF's historical SHA-256 is:
`0ee8a5a5c917702166ef9f663fcfd649410d7b053659d153badc976baa200139`.
That exact original public/private pair also remains in the original-study
snapshot ZIP below. Student
metadata and private wrappers remain excluded from Git.

## Local copies

Paths below are relative to the primary project checkout; these private files
are intentionally absent from public Git.

- `output/pdf/original-study-v1-public.pdf`: original study, language-revised public edition.
- `output/pdf/original-study-v1-course-submission.pdf`: original study, language-revised student edition.
- `output/pdf/course-submission-report.pdf`: current eight-page student edition,
  including references, complete without the extended report.
- `output/pdf/extended-study-v2-course-submission-15p.pdf`: full 15-page
  student edition, also language-revised; its unrevised copy is preserved above.
- `artifacts/publication/original-study-v1/original-study-v1-report-and-public-evidence.zip`:
  independently read-back,216-file pre-edit snapshot plus edition manifest.
  It preserves the original report sources/tables/figures, both original PDFs,
  original aggregate metrics/protocols/code and private course metadata. It is a
  full checkout snapshot from commit`105226c93c3e15a4e5a402391703c85ac90cbc92`,
  so already-completed corpus/preparation documents are also present; the report
  itself contains only the original study. **Keep this ZIP local.**
- `artifacts/publication/original-study-v1/preservation.json`: exact snapshot
  inventory, bytes, SHA-256 values, baseline commit and original run/analysis IDs.

Snapshot ZIP:3,019,922 bytes, SHA-256
`6caa26fd646589d41610fd07202434c1d1e4970e7c70fb825b97ccf666f7b0ec`.

## Original experimental evidence stays separate

- [Original held-out results](held-out-test-results.md), all aggregate CSV/JSON,
  original report table bindings and original figures remain unchanged.
- Raw122-condition results and the completed analysis remain at
  `artifacts/evaluations/held-out-test-v1/`.
- The verified original results ZIP remains at
  `artifacts/evaluation-preparation/held-out-test-v1/completion-2026-10-23/held-out-test-v1-results.zip`:
  16,011,054 bytes, SHA-256
  `2463a23ed22dc9543341393bedfb902f693448330da860374c708748d4830925`.
- Full epoch models, shared initialization and training/validation archives
  remain in their existing ignored locations; see the [backup map](../artifacts/README.md).
  They are not duplicated into the new reporting archive.
- [Supplemental results](transfer-evaluation-results.md) have their own namespace,
  source snapshots, identities, analysis and [completion record](transfer-evaluation-completion.md).

The new local results archive may include old evidence for convenience; these
separate original copies remain available. No completed experiment is rerun
to create a report edition, and no Drive deletion is part of this update.
The November 4 results archive is a historical snapshot containing the then-current
15-page reports; it is not rewritten to replace its student PDF with the
December 2 short course edition. Short-edition evidence is separately retained
under `artifacts/publication/course-report-8p-2026-12-02/`.
