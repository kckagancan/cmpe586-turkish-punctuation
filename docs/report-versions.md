# Report editions and course documents

Two final-report editions are maintained, plus a separate short course progress
update. All use single-author, impersonal wording and the same concise AI
assistance disclosure.

| Purpose | Location | Length |
| --- | --- | ---: |
| Final course submission | Local `output/pdf/course-submission-report.pdf`; [article source](../report/course-paper.tex) |8 pages including references |
| Detailed GitHub paper | [Public PDF](../output/pdf/turkish-punctuation-report.pdf); [article source](../report/main.tex) |15 pages |
| Course progress update | Local `output/pdf/progress-update.pdf`; private sources `report/progress-update.tex` and `report/progress-submission.tex` |2 pages |

The progress update answers the instructor's five questions using evidence from
an earlier, pre-corpus-extension checkpoint. It describes corpus calibration and
distinct corruption evaluation as next steps at that checkpoint. It is authored
now without a fabricated historical date, and does not replace the actual
current project state or its results. It makes no project-completion claim.
The student PDFs, progress sources and private author metadata stay outside Git.

## Scoped removal of superseded active editions

After verifying the progress PDF, the author requested removal of these active
copies:

- The10-page original-study public PDF.
- The10-page original-study student PDF.
- The15-page extended student PDF.

Their exclusive unused TeX files and redundant editorial build PDFs were also
removed. The8-page submission,15-page public paper, shared sources/tables/figures,
all model/data/result evidence, historical archives and Git history are retained.
The earlier private proposal remains outside this cleanup.

The full deletion inventory, exact former hashes and protected-file checks are
recorded in `artifacts/publication/progress-update-2026-12-02/cleanup.json`.
This is a document cleanup; no experiment or Drive cleanup is performed.

## Historical evidence retained

Completed scientific recipes and measurements are unchanged. The original
held-out run remains at `artifacts/evaluations/held-out-test-v1/`, with its
570-file results ZIP under
`artifacts/evaluation-preparation/held-out-test-v1/completion-2026-10-23/`.
Its SHA-256 remains
`2463a23ed22dc9543341393bedfb902f693448330da860374c708748d4830925`.

The historical original-study source/report snapshot remains under
`artifacts/publication/original-study-v1/`, SHA-256
`6caa26fd646589d41610fd07202434c1d1e4970e7c70fb825b97ccf666f7b0ec`.
The November4 transfer results archive is likewise retained unchanged; it
contains the report copies that existed when that archive was created.
These are historical evidence, rather than additional maintained PDF editions.
Their frozen checks must not be relaxed to accommodate later editorial cleanup.

[Result evidence](transfer-evaluation-results.md),
[completion/archive](transfer-evaluation-completion.md) and
[backup map](../artifacts/README.md) describe the separately retained runs,
models and original measurements. Existing archives are not rewritten or
purged merely to remove redundant files from the active report folder.
