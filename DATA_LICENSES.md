# Data licences and provenance

No dataset files are committed except `data/fixtures/` (synthetic) and `data/golden/` (below).

## SciFact (via BEIR)
- Source: BEIR benchmark distribution of SciFact (Wadden et al., 2020).
- Licence: CC BY-NC 2.0, as stated on the dataset card of `allenai/scifact` (Hugging Face) and
  in the repository's LICENSE.md. Non-commercial use with attribution. Downloads are script-only
  (`scripts/fetch_scifact.py`) and nothing from SciFact is committed or redistributed here.
- Pin (SHA-256 of the converted dataset, recorded after the first fetch):

scifact-combined-sha256: e0bb17d26ce10c2f8d00fa0c0a570a71477540205e74946ba5598bb03fb077cb

Observed after conversion (2026-12-06): 5,183 documents; 300 judged test queries. Source zip sha256: 536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165.

## Golden set (`data/golden/`)
- Corpus: 1,005 passages cut from 15 English Wikipedia articles, each at the fixed revision listed
  in `data/golden/MANIFEST.csv` (revision id, timestamp and SHA-256 of the fetched HTML).
- Licence: the article text is © Wikipedia contributors, licensed under
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Each passage's `source_url`
  links to the exact revision, where the full list of authors is available from the page history.
- Changes made: tables, lists and prose were converted to plain text; references, figures,
  navigation boxes and back-matter sections were removed; text was split into passages
  (`scripts/build_golden_corpus.py`). The passages are therefore an adaptation and are shared
  under the same licence, CC BY-SA 4.0. This licence covers `data/golden/corpus.jsonl` only, not
  the code in this repository.
- Queries and relevance judgements: written for this project (drafted with an LLM, verified by a
  person; see `docs/annotation_guideline.md`). Released under CC BY-SA 4.0 as well, since they
  quote evidence spans from the passages.
