# Project report

**Author:** Kagan Can · **Course:** CMPE 586.

[Read the public PDF](../output/pdf/turkish-punctuation-report.pdf).
The editable paper is [`main.tex`](main.tex). It uses the official, unchanged
NeurIPS 2026 style with the **non-anonymous `preprint` option**. This is a course
report, with no claim of conference submission, acceptance, or peer review.
The initial course idea used NeurIPS formatting. The instructor subsequently
specified a maximum of eight pages for the course report. A separate,
self-contained course edition meets that limit including references; the public
extended paper remains 15 pages. A subsequent editorial revision changes only
the final reports' narrative voice and AI disclosure, preserving all metrics.

## What is included

- Abstract, research questions and related work with primary-source references.
- Data eligibility/quarantine, exact overlap sensitivity and licensing limits.
- Noise operators/budgets, matched training, ablation and checkpoint selection.
- Complete main held-out matrix, figures, per-class and contextual diagnostics.
- Unfavorable ablation results, statistical limits and responsible-use discussion.
- Complete sensitivity matrix, realized coverage and reproducibility appendix.
- Separately identified corpus-anchored follow-up: all52 additional forwards,
  both cohorts, paired contrasts, class support/F1 and calibration limitations.
- [Original study evidence](../docs/report-versions.md) retained in historical
  source/metric archives; redundant old active PDFs are removed. Current editions
  use impersonal academic language and the same concise AI disclosure.

## Rebuild tables without data or models

From the repository root, Python 3.11+ with the standard library is sufficient:

```bash
python scripts/build_report_tables.py
python scripts/build_report_tables.py --check
```

This uses only public aggregate CSV/JSON files. It writes `tables.tex` and
`results-binding.json`, which binds the inputs to their SHA-256 values and the
completed run/analysis identities. The ablation table uses matched seed586
values; it does not subtract an ablation score from a three-seed mean.
No metric is obtained by rerunning training or inference.

The supplemental tables have separate inputs and bindings, leaving
`tables.tex` and `results-binding.json` unchanged:

```bash
python scripts/build_transfer_report.py
python scripts/build_transfer_report.py --check
python scripts/build_transfer_report.py --figures
```

This generates `transfer-tables.tex`, `transfer-results-binding.json` and,
with the optional plotting flag, `figures/transfer.pdf`/`.png`. The additional
text is in `transfer-section.tex` and `transfer-appendix.tex`. Only the plotting
option needs Matplotlib; the read-only binding check uses the standard library.
The current public PDF is the extended edition. Earlier report copies remain
only in historical archives and Git history, rather than active PDF editions.

## Compile the public PDF

Use a LaTeX installation with the packages in `main.tex`, or
[Tectonic](https://github.com/tectonic-typesetting/tectonic).
This edition was compiled using **Tectonic 0.17.0**. Its first build may download
TeX packages/fonts; later builds can reuse the cache. From the repository root:

```bash
mkdir -p output/pdf
tectonic --untrusted --outdir output/pdf report/main.tex
mv output/pdf/main.pdf output/pdf/turkish-punctuation-report.pdf
```

The dedicated `report/figures/*.pdf` files are vector figures from public
aggregate results, with labels sized for the paper. Redraw them with
`python scripts/build_report_figures.py` in the project's plotting environment.
The original full-cohort figures remain unchanged under `docs/figures/`.
`neurips_2026.sty` comes from the
[official template](https://media.neurips.cc/Conferences/NeurIPS2026/Formatting_Instructions_For_NeurIPS_2026.zip)
linked by the [NeurIPS 2026 call](https://neurips.cc/Conferences/2026/CallForPapers).
Its source/hash and attribution are in [third-party notices](../THIRD_PARTY_NOTICES.md).

## Private course copy

The current course report is **eight pages total: seven pages of paper and
one page of references**, in the same unchanged NeurIPS preprint style.
[`course-paper.tex`](course-paper.tex) is a separate, complete article using the
existing verified table macros, with literature in
[`course-references.tex`](course-references.tex). It includes original results,
ablation, corpus evidence, transfer results, per-class F1/support and limitations.
It does not direct its reader to the 15-page report, project repository or
external result appendices. Academic citations remain within its bibliography.

The December3 rubric revision makes RQ1--RQ4 and their answers explicit,
expands comparison with the closest literature, explains the model and corpus
rates, and adds a clearly marked illustrative word/target example. It improves
float placement using `placeins` while preserving the template typography,
all seven result tables, the original figure and all reported result values.
The submission remains eight pages including references. The public15-page
paper and two-page progress update are unchanged. The pre-edit course PDF,
source backup, primary-source comparison notes and verification receipts are
local under `artifacts/publication/course-rubric-improvement-2026-12-03/`;
these are editorial records, not additional maintained report editions.

The ignored `report/course-submission.tex` wrapper defines `\CourseSubmission`
and inputs `course-paper.tex`, adding `report/private-author.tex`. The current
private PDF is `output/pdf/course-submission-report.pdf`. The public extended
build still uses `main.tex` and omits the student number. Private metadata,
the wrapper and student PDFs remain Git-ignored.

```bash
mkdir -p tmp/pdfs/course
tectonic --untrusted --outdir tmp/pdfs/course report/course-submission.tex
mv tmp/pdfs/course/course-submission.pdf output/pdf/course-submission-report.pdf
```

Only the8-page student submission and15-page public final report are maintained.
The redundant15-page student and10-page original-study active PDFs and their
exclusive unused TeX copies were removed at the author's request. Shared article
sources/tables/figures and existing experimental/result archives are unchanged.
The circulating final-report PDFs use the sentence
"An AI assistant (OpenAI Codex) was used throughout the project."
Historical editorial receipts/copies remain under
`artifacts/publication/report-language-2026-12-02/`; all immutable archives
remain unchanged. The current course edition remains eight pages total.
The short-edition preservation, build, page/content/layout verification and
complete local inventory are under
`artifacts/publication/course-report-8p-2026-12-02/`.

## Private course progress update

`output/pdf/progress-update.pdf` is a separate two-page course update answering
the instructor's five questions. Its time frame is the pre-corpus-extension
checkpoint: it uses existing baseline/ablation/error evidence and describes
corpus calibration and distinct corruptions as next steps at that point.
It is not a new experimental run or the current project status. No historical
date is fabricated and no later corpus/transfer results are inserted.

The article `report/progress-update.tex` and wrapper
`report/progress-submission.tex` remain local and Git-ignored with the student
PDF. They reuse the existing style and private author file.

The progress article suppresses the style's first-page preprint notice locally
and lists only the author's name and student ID. The shared style is unchanged.
Questions1--2 occupy page1 and questions3--5 occupy page2.

Build locally with:

```bash
mkdir -p tmp/pdfs/progress
tectonic --untrusted --outdir tmp/pdfs/progress report/progress-submission.tex
mv tmp/pdfs/progress/progress-submission.pdf output/pdf/progress-update.pdf
```

Page/content/visual verification, the user-authorized deletion manifest and
complete local file inventory are under
`artifacts/publication/progress-update-2026-12-02/`.

To adapt the layout later, retain the text, tables and figures, replacing the
document class/style and author block. The original experimental configs and
source snapshots do not need to change.
