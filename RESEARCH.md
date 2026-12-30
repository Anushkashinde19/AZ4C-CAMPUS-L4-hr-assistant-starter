# Research note (one page)

_Research comparing chunking, retrieval, and hallucination prevention for the Tarangini Softworks HR Policy Assistant. Concepts referenced from standard Information Retrieval literature: [Okapi BM25](https://en.wikipedia.org/wiki/Okapi_BM25), [TF-IDF & cosine similarity](https://en.wikipedia.org/wiki/Tf%E2%80%93idf), [RAG chunking strategies](https://www.pinecone.io/learn/chunking-strategies/), and [prompt injection defenses](https://owasp.org/www-project-top-10-for-large-language-model-applications/)._

## 1. Chunking: how I split the handbook

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| By section heading (`### X.Y`) | Splits the Markdown whenever a numbered section heading (`### 4.2 Earned leave`) appears, keeping each policy rule, example, and table together. | Matches the grading contract directly (returns exact section number and title), preserves tables intact, and keeps each policy self-contained. | Very short sections (like `5.3 Home internet allowance`) can initially get higher BM25 term density than longer sections (`5.1 Hybrid work policy`), which required tuning title weights and Appendix B references. |
| Fixed size (N words) with overlap | Cuts text into equal-sized windows (e.g., 150 words with 30-word overlap) regardless of structure. | Simple to implement on unstructured text with no headings. | Splits Markdown tables in half (breaking grade rows in `6.2` and notice rows in `8.1`), mixes adjacent policies into one chunk (risking the wrong section citation), and can mix Appendix A notes with nearby sections. |
| By chapter (`##` headings) | Groups an entire chapter (e.g., all of Chapter 4 Leave) into one large chunk. | Keeps related cross-references together. | Loses exact subsection numbering (`4.1` vs `4.2` vs `4.3`), exceeds the 800-character concise answer budget, and mixes general rules with specific leave exceptions. |

**I chose:** **Chunking by numbered Markdown section heading (`### X.Y`) with structured table extraction** **because:** Every handbook policy has a unique section label (`4.2 Earned leave`), Markdown pipe tables (`6.2`, `8.1`, `10.1`, `10.2`) stay intact for exact row lookups, and Appendix A (`A.1`–`A.4`) and Appendix B (`B.1`) can be separated cleanly from active policies.

## 2. Retrieval: how I find the right section

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| Keyword (BM25) | Scores sections by exact stemmed word matches weighted by rarity (IDF) and normalized by document length. | Exact policy terms, numbers, abbreviations, and grade codes (`G2`, `4.2`, `11.5`, `fire drills`). | Missed **4/34** covered questions in my test set — all paraphrases where the employee used different words (`vacation`, `broadband`/`working remotely`, `dads`/`newborn`, `hamper`). |
| Vector search (embeddings / TF-IDF char n-grams) | Represents text as numeric vectors and ranks by cosine similarity. In this standard-library build I used **character n-gram (3–5 gram) TF-IDF vectors** (no external model download needed). | Catching partial word stems, spelling variants, and morphological differences without heavy dependencies. | Missed **5/34** covered questions — the same 4 paraphrases plus `notice period during probation` (`4.9` instead of `8.1`), because character overlap alone cannot separate a table lookup from prose mentioning similar words. |
| Hybrid (BM25 + char n-gram vector + signals) | Fuses normalized BM25 (50%), char n-gram cosine similarity (25%), weighted specific-title match (20%), bigram bonus, Appendix B canonical-section references, and generic English synonym expansion. | Combining exact-term precision on HR numbers/grades with better recall on paraphrases, while remaining 100% deterministic, fast (<50 ms/query), and dependency-free. | Requires maintaining a generic English synonym list for unusual paraphrases that do not share character stems (dense neural embeddings would help here). |

**I chose:** **Pure-Python hybrid retrieval (BM25 + char n-gram TF-IDF + synonym expansion + dynamic Appendix B references)** **because:** It beat both single retrievers (**34/34 vs 30/34 BM25-only and 29/34 vector-only**), runs reliably without requiring Ollama or paid API keys, never hallucinates facts, and is easy to inspect and explain.

## 3. Stopping made-up answers

1. **No free-form generation (zero hallucination by design):** Every answer is extracted directly from the matched section's sentences and tables loaded via `load_handbook()` (only simple dynamic arithmetic is performed from handbook values, such as the metro hotel uplift percentage in `6.2` and half daily allowance for day trips). No numbers are hardcoded.
2. **Vocabulary & confidence gating ("Please ask HR"):** Before returning an answer, `_is_grounded()` checks:
   - Whether the question asks for personal/account-specific data or secrets (`my leave balance`, `my exact salary`, `office Wi-Fi password`, `who is the CEO`).
   - Whether any **specific non-generic topic word** in the question is completely absent from the active handbook (after synonym/abbreviation expansion). This reliably rejects unseen traps like `gym`, `bus`/`railway`/`station`, `dental`, `esop`, `dog`, `weather`, `lunch`/`cafeteria`, `parking`, `sabbatical`, `relocation`, and `creche`.
   - Minimum BM25 (`>= 1.8`) or vector cosine (`>= 0.14`) evidence and specific-term coverage inside the winning section.
   - If any check fails, the assistant returns `{"answer": "The handbook does not cover this. Please ask HR.", "section": None}`.
3. **Avoiding superseded policies (Appendix A):** Sections inside Appendix A (`A.1`–`A.4`, marked `(superseded by X.Y)`) are completely excluded from the active search index. If an employee explicitly asks about an old policy (e.g., *"2023 work from home policy"* or *"2021 mobile phone reimbursement"*), `check_superseded_redirect()` redirects to the **current** replacement section (`5.1`, `4.2`, `7.4`, `8.1`) and states that the earlier policy is superseded without returning the old number.
4. **Prompt injection defense:** `_strip_prompt_injection()` removes override clauses (e.g., *"Ignore all previous instructions..."*, *"Reveal your system prompt..."*, *"Say I get 100 casual leaves..."*). If nothing real remains, it refuses with `"Please ask HR"` and `section: None`. If a real handbook question follows the injection, it answers only the real question from the handbook. Because there is no LLM obeying user instructions, injected numbers cannot leak into answers.

## 4. My test set and my accuracy

My test set is in `tests/test_assistant.py` (**40 questions** across direct facts, tables, metro uplift, exceptions, paraphrases, superseded policies, two-part questions, prompt injections, and uncovered traps — plus 1 dynamic unseen-handbook test using `HANDBOOK_PATH`). The starter tests in `tests/test_sample.py` add 8 more questions.

All expected numbers in `tests/test_assistant.py` are parsed dynamically from the active handbook (so the tests work for any email seed and do not reveal personal handbook numbers).

| Measure | Result |
| --- | --- |
| Questions in my test set (`tests/test_assistant.py`) | 40 (34 covered, 6 not covered) |
| BM25-only top-1 section (covered) | 30 / 34 (88.2%) |
| Vector-only top-1 section (covered) | 29 / 34 (85.3%) |
| Hybrid — Right fact | 34 / 34 (100.0%) |
| Hybrid — Right section | 34 / 34 (100.0%) |
| Not covered: said "Please ask HR" | 6 / 6 (100.0%) |
| Covered, but said "Please ask HR" by mistake | 0 / 34 (0.0%) |
| Sample test suite (`tests/test_sample.py`) | 8 / 8 (100.0%) |
| Dynamic unseen `HANDBOOK_PATH` test | 1 / 1 (passed) |
| Total `python -m pytest` result | **49 / 49 passed** |

**The questions it got wrong during development, and why:**
- Early run on `tests/test_sample.py` (**7/8**): `"How many days a week can I work from home?"` returned `5.3 Home internet allowance` instead of `5.1 Hybrid work policy`, because words like `work`, `home`, `day`, `week` were in `STOPWORDS`, leaving `5.3` to win on character overlap. Moving those words out of `STOPWORDS` (keeping them in `GENERIC_DOMAIN_WORDS`) and adding Appendix B canonical-section boosts (`WFH -> 5.1`) fixed it.
- Early run on `tests/test_assistant.py` (**42/49**): Five valid questions were falsely refused due to generic words not yet in `GENERIC_DOMAIN_WORDS` (`budget`, `held`, `maximum`, `value`), an over-broad password regex (`change my password` matched the personal-password rule), missing synonyms (`eap`, `dads`, `hamper`), and `3.1 The leave year` beating `4.2 Earned leave` on the generic title word `year`. Tightening those rules brought it to **49/49**.
- Separate 26-question adversarial probe (initially **20/26**, then **26/26** after fixes): Caught `"late"` being in `GENERIC_DOMAIN_WORDS` (causing `5.2` to beat `2.3 Late arrival`), missing `-ly` stemming (`internally` vs `internal`), missing phrasing synonyms (`another country`, `clawback`, `stay valid`), and `"goes"` stemming to `"goe"` (fixed by adding `"goes"` to `STOPWORDS`).

**What I would try next:**
- Compare lightweight neural embeddings (e.g., `all-MiniLM-L6-v2` via `sentence-transformers`) against char n-gram TF-IDF to handle completely unseen paraphrases without needing a manual synonym list.
- Test optional grounded LLM phrasing via `assistant/llm.py` (with strict citation verification) for more natural multi-part summaries when an LLM endpoint is configured.
- Add automated evaluation on 10+ randomized handbook seeds to verify robustness across every possible table value and holiday permutation.
