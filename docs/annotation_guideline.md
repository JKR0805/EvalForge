# Golden set annotation guideline

Applies to `data/golden/`: 120 queries over 1,005 passages cut from 15 English Wikipedia
articles at pinned revisions (`data/golden/MANIFEST.csv`). Queries are drafted by an LLM as
candidates and every kept row is verified by a human against the passage text.

## 1. Unit of judgement

The unit is a **passage** (`doc_id`, for example `transformer-s04-p02`), not an article. A
passage is judged on its own text only, as a retriever would see it; its title (article and
section) counts as part of the text.

## 2. Relevance grades

| Grade | Meaning | Test |
|---|---|---|
| 2 | The passage states the answer, or one required part of a multi-passage answer | A reader given only this passage could write that part of the answer |
| 1 | The passage is on the exact point and helps, but does not state the answer | It narrows the answer down or gives a needed definition, but the answer itself is elsewhere |
| 0 | Anything else, including same article and same topic | Recorded only when a pooled passage was looked at and rejected |

Rules:
- Every answerable query has at least one grade-2 passage.
- A passage that states the answer in a table row and again in prose: both are grade 2.
- A near-duplicate passage that repeats the answer (for example the introduction summarising
  a later section) is grade 2 too. Missing it would wrongly punish a retriever that finds it.
- Grade 1 is used sparingly. If in doubt between 1 and 0, choose 0.

## 3. Categories

| Category | Definition | Share |
|---|---|---|
| lookup | One fact, stated in one passage, asked in roughly the source's own words | 25% |
| paraphrase | One fact in one passage, asked without the passage's distinctive terms (synonyms, descriptions instead of names) | 20% |
| multi_passage | The answer needs facts from two or more passages, in the same article or across articles; each needed passage is grade 2 | 20% |
| table | The answer is in a table passage (a row or a cell, including infoboxes); prose may repeat it | 20% |
| unanswerable | On-topic for the corpus, plausible, but the answer is in no passage | 15% |

Unanswerable queries have no qrels, so the runner excludes them from retrieval metrics. They
exist for later answer-level evaluation and to keep the set honest; they are scored separately.

## 4. Difficulty

1 = the question shares its key terms with exactly one passage; 2 = the key terms occur in
several passages, or one synonym step is needed; 3 = several synonym steps, a number or name
must be inferred, or the relevant passage is a table among similar tables.

## 5. Writing queries

Each query is a question a curious engineer or student might ask. Required fields:
`query_id`, `text`, `category`, `difficulty`, `author`, `notes`. Each qrel has `query_id`,
`doc_id`, `grade` and `evidence_span`.

- **evidence_span** is copied verbatim from the passage text (checked in code) and is the
  shortest span that justifies the grade.
- One question, one answer. No yes/no questions, no "list all ..." questions.
- The question must be answerable without the article title in front of you: name the
  subject ("in a lead-acid battery ...") rather than "in this article".

### Forbidden shortcuts

1. Copying a sentence and turning it into a question. A lookup may reuse key terms, but no
   more than about half of the question's content words may come from one source sentence;
   a paraphrase reuses none of the passage's distinctive terms.
2. Questions answerable from a section title alone.
3. Questions whose answer depends on when they are read ("the current record"); the corpus is
   pinned, so phrase them with the date ("as of the article's 2014 entry ...").
4. Mentioning passage ids, section numbers or "the table".
5. Questions with more than one defensible answer in the corpus.
6. Writing a question by looking at a retriever's results first (that biases the set toward
   that retriever). Questions are drafted from passages chosen by a seeded random draw.

## 6. Unanswerable questions

- Same subject area as the corpus and plausibly answerable from it (for example a specific
  quantity, date or name that the article does not give).
- Absence is checked three ways before verification: a keyword search over all passages, the
  top 10 of each of the four retrievers, and the verifier's own reading of those passages.
- A figure-only fact is not a concern here: the corpus has no images.

## 7. Pooling (task 4.5)

After drafting, all four retrievers run on every answerable query. Each passage in any top 10
that has no judgement is judged by the same grade rules. The model proposes a grade for each
pooled passage; the human verifies every passage proposed at grade 1 or 2. Pooled passages
proposed at grade 0 are not individually verified. That is recorded as a limitation.

## 8. Verification

The verifier sees each query with its judged passages in full and decides:
- **Accept**: question clear, single answer, category and grades right, spans verbatim.
- **Fix**: edit the question, grades or category, then accept.
- **Reject**: ambiguous, wrong, or a forbidden shortcut. Rejected rows are replaced by new
  drafts until 120 are accepted.

The verifier's name goes into every accepted row's `notes` as `verified_by=<name>`.

## 9. Split and seal

120 accepted queries split 70 dev / 50 holdout, stratified by category, with a seeded
shuffle. Only the dev files and `holdout.sha256` are committed. The holdout files stay
outside the tuning path (git-ignored) and every read goes through a logged loader.

## 10. Revisions to this guideline

The guideline was applied to a first batch of drafts and to the pooling pass, and revised:

1. **Conflicting values.** One table question (the fibre C band) had two answers in the corpus:
   a table gives 1530–1565 nm and a prose passage 1525–1565 nm. Rule 5 is now checked by
   searching the corpus for the answer's quantity before a question is accepted; that question
   was moved to the U band, which appears once.
2. **Split tables.** Long tables are split into several passages and only the first keeps the
   table heading. The jet-engine fuel-consumption tables lose their "dry" or "with reheat"
   heading in continuation passages. Questions on them must name the condition and are rated
   difficulty 3; the loss of context is recorded as a limitation of the chunker.
3. **Checking absence.** Keyword checks for unanswerable questions gave false hits
   ("permeability" of concrete) and missed real answers stated in other terms: a table gives the
   permeability of EN 1.4301, which is type 304 under another name. Every passage that shares the
   question's rare terms, and the top 5 of the reranking retriever, is now read before an
   unanswerable question is kept. That question was rejected; another was written and checked
   the same way.
4. **Duplicates.** Pooling found the answer restated in a second passage for 11 questions (for
   example Grove's first fuel cells in both the introduction and the history section). This
   confirmed the rule in section 2 that such passages are grade 2, and the pooling pass adds them.
5. **Near misses kept on purpose.** "How many hydrogen stations were operating in California in
   2021?" is kept as unanswerable although the corpus gives a 2020 figure; the note says so, and
   the verifier decides.
