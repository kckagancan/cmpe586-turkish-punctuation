# Current project state

Updated **2026-12-03**. Scientific work is complete; this editorial task starts
no training/inference job. The maintained final reports are:

- **8-page final submission:** `output/pdf/course-submission-report.pdf`.
- **15-page detailed GitHub paper:** `output/pdf/turkish-punctuation-report.pdf`.
- **2-page course progress update:** `output/pdf/progress-update.pdf`, a separate
  private document using evidence from the pre-corpus-extension checkpoint.

The progress update answers all five instructor questions, contains actual
code/measurement/error-analysis evidence, leaves corpus calibration and distinct
transfer corruptions as next steps at that checkpoint, and makes no claim that
the project is finished. No post-checkpoint corpus/transfer findings or false
historical date are included. Actual current results remain documented below.
Its sources `report/progress-update.tex` / `report/progress-submission.tex` and
student metadata stay Git-ignored.

Progress-document formatting: the template's automatic first-page "Preprint"
notice is suppressed locally. The author block contains only the name and
student ID; the course-project affiliation line is removed. All five answers
and measurements are unchanged, and the PDF remains two pages. Evidence:
`artifacts/publication/progress-format-2026-12-02/`.

After the progress PDF passed page/content/visual checks, the three superseded
active PDF editions (original10-page public/student, extended15-page student),
their unused TeX and redundant build PDFs were removed as requested. At that
cleanup, shared sources and both final PDFs matched their pre-task hashes.
The subsequent rubric revision below changes only the course article/PDF.
Cleanup receipts, report verification and complete inventory:
`artifacts/publication/progress-update-2026-12-02/`.
Historical experiment archives/Git history are retained; no Drive deletion,
archive rewrite, experiment rerun or unit suite is part of this work.
Proposal remains local-only and outside this cleanup.

## Current outcome and next action

The 8-page submission has been improved after the instructor-rubric review
(Implementation excluded): explicit RQ1--RQ4 and answer mapping, clearer
motivation/model explanation, deeper primary-source literature comparison,
a constructed word/target example and more accessible corpus-rate terminology.
Table placement no longer interrupts continuing sentences. All seven result
tables/figure and326 distinct four-decimal PDF values are preserved; all eight
rendered pages were reviewed. Typography and the7+1-page limit are unchanged.
The15-page public paper, progress update, bibliography, shared tables/style
and experiment artifacts are unchanged; no training/inference or tests ran.
Review: `artifacts/publication/rubric-review-2026-12-03/`. Pre-edit backup,
verification, literature notes and complete local inventory:
`artifacts/publication/course-rubric-improvement-2026-12-03/`.
No numeric grade or architecture-design bonus is inferred.

[Report roles/build](report/README.md), [document map](docs/report-versions.md).
The final submission includes seven pages of article plus one of references,
with no dependency on the detailed paper. The detailed public paper retains
all original and supplemental findings. All maintained documents use impersonal
academic language and the sentence "An AI assistant (OpenAI Codex) was used
throughout the project."

**Next:** use the appropriate course document for submission. No additional
experiment or storage cleanup is requested. The progress update's historical
next steps are not instructions to repeat the already completed extension.

## Scientific evidence: reuse, do not rerun

[Supplemental results](docs/transfer-evaluation-results.md),
[completion/archive](docs/transfer-evaluation-completion.md),
[report editions](docs/report-versions.md), [report build](report/README.md).

- All **52/52 forwards /104 primary+sensitivity score sets** finished on the
  pinned T4. Four existing selected models; no new training/model selection.
  Fresh clean anchors + elongation, one internal omission, partial folding and
  word-mask-matched full folding at seeds586/587/588.
- Local independent saved-prediction/raw-target analysis matches every score,
  support/confusion, own-anchor drop and exposure record. All four fresh clean
  anchors equal the original held-out anchors in both cohorts. Frozen inputs,
  runtime/readiness/source/model bindings and shared padded batch work match.
  No training or completed inference was repeated. No unit suite was added/run.
- Primary14,600 rows /181,485 targets; sensitivity14,445 /181,116 filters the
  same predictions without resampling. Original61 quarantined rows stay outside.
- Augmented−Clean primary macro-F1 gains: elongation **0.2491±0.0843pp**,
  omission **0.2290±0.0635**, partial folding **0.1882±0.0425**. Matched full:
  **0.1279±0.0446**. Means/SD describe three corruption seeds for fixed models;
  one training seed remains. The clean-anchor advantage is already0.1387pp.
  Retaining case loss does not uniformly reduce own-anchor degradation.
  Mixed-sign partial−full contrasts cannot isolate novelty: character dose differs.
- Corpus anchors:89/4512 elongation,50/4174 omission,43/617 operational partial
  folding; original case-neutral43/621 remains intact. Exact edited words per
  seed3,355/1,826/1,803; control uses the same1,803 words. Morphology tails,
  feasibility conditioning, ambiguous omission mapping and extrapolation remain
  explicit. Maximum154 tokens; no truncation or condition-specific target drop.
- The new distortions reuse already scored project test texts: **supplemental
  controlled transfer**, not independent natural-data evaluation or blind
  preregistration. MultiLexNorm source test remains unread. No natural punctuation
  gold is created. Original2/5/10% stress doses remain unchanged.

## Result identities and locations

- Freeze `b16cd070f37073b76503267668e27761922708eaa866ac3a80aab3fb790905d1`.
- Inputs `235c0c01cf8b5a34b24e36f1bbdcfe8603c34e401171dd47ec9856c87a30b7a3`.
- Run `8cf43b9d6a166baf005fb0320a52177f859c4b6215d06baaa0f93be57156d200`.
- Analysis `7847a6b85dcf7d4f1296cff6495974bcbf4103c635b628fce2d8820a45ef06f6`.
- Saved run /immutable CPU analysis: `artifacts/evaluations/transfer-noise-v1/`.
- November4 completion/archive receipts:
  `artifacts/evaluation-preparation/transfer-noise-v1/completion-2026-11-04/`.
- Historical results/report ZIP:411 files+manifest /27,337,920bytes, SHA
  `c956e2ee2eb505982df9a0adfb9a09d0263b1f9598be7f54cba1e76798d6d6e1`.
  It contains earlier report copies and private metadata; keep local. Its report
  files are a dated snapshot, not the current course-document selection.

Original study:117 validation conditions; ablation5 new +15 reused references;
122 held-out forwards /244 cohort scores. Matched seed586, shared initialization,
three epochs /10,968updates; all selected epoch3 by clean-validation macro-F1.
[Original results](docs/held-out-test-results.md): clean84.3437% vs augmented84.4824%;
combined-heavy76.7502% vs80.5289%, paired gain3.7787±0.2191pp. Medium/seed586
case-loss retention gains0.9585pp on casing and0.8799pp on combined, with
unfavorable folding/swap contrasts retained. One training seed remains.

Original run/results, full epoch models/shared initialization, historical
report/source snapshots and selected Drive exports remain separately retained.
See [document/retention map](docs/report-versions.md) and
[backup map](artifacts/README.md). Their completed recipes/source snapshots are
not rewritten by the current document cleanup.

## Verification and limits

Progress report: two rendered pages visually reviewed; all five questions,
15 table values and the reported error/negative findings checked against
existing public aggregates. Final8/public15 were unchanged by that task.
Current course revision: original table bindings and numeric values preserved;
public15/progress2 and twelve protected file hashes unchanged. Original and
supplement table bindings, repository links/privacy/notebook checks pass;
these are publication checks, not a unit suite or fresh experiment.

Dataset licensing, exact split/document provenance and published-model exposure
remain unresolved. Corpus train-only audit/depth/calibration and supplemental
scoring are already complete. Historical next-action statements in the progress
update or older receipts do not override this current state.
