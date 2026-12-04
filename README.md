# Scheme Sahayak

A Hinglish-aware assistant that tells people which Indian government schemes they may qualify for.
Type a situation in English, Hindi (Roman script) or Hinglish:

> meri age 24 hai, family income 2 lakh, UP se hoon, kya scholarship milegi?

and get matching schemes with the documents needed, plus a follow-up prompt for any detail
that is still missing (instead of guessing).

## How it works

```
user text ──► query_parser ──► profile {age, income, state, gender, category, occupation}
                                   │
              schemes.json ──► eligibility (hard rules: exclude / possible / eligible)
                                   │
                         retriever (TF-IDF char n-grams) ──► rank by relevance
                                   │
                              answer built only from scheme records
```

1. **Query understanding** (`src/query_parser.py`): regex/rule-based extraction that handles
   `2 lakh`, `2,00,000`, `15000 per month`, `1 lakh 20 hazaar`, `2.5L`, `saal`/`umar`,
   Hindi verb gender (`rehti hu`), and avoids reading the English word "up" as Uttar Pradesh.
2. **Hard eligibility rules** (`src/eligibility.py`): a known value that breaks a rule excludes the
   scheme; a missing value keeps it as "possibly eligible" and names what to ask next.
3. **Retrieval** (`src/retriever.py`): TF-IDF over character n-grams, which tolerates Hinglish
   spelling variation and needs no model download.
4. **Answer** (`src/pipeline.py`): assembled strictly from retrieved records, so it cannot invent
   a scheme.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q                       # 17 tests
python scripts/generate_eval.py --n 200   # builds data/eval_questions.json
python -m src.evaluate                    # metrics below
python -m src.query_parser "I am a 45 year old farmer from Bihar, income 1.5 lakh"
streamlit run app.py                      # web demo
```

The core pipeline, tests and evaluation use only `numpy` and `scikit-learn`. The Streamlit app
(`app.py`) was compile-checked but not launched in the environment this zip was built in, so run
it once yourself and fix anything that surfaces.

## Results (200 synthetic questions, k = 3 / 5)

| System | recall@3 | precision@3 | wrong-eligibility@3 | recall@5 | precision@5 | wrong-eligibility@5 |
|---|---|---|---|---|---|---|
| A: retrieval only | 80.8% | 28.5% | 54.7% | 92.3% | 19.6% | 62.1% |
| B: parse + rules + retrieval | 94.3% | 35.3% | 0.0% | 99.0% | 29.4% | 0.0% |

Precision is capped because each topic has only 1 to 4 eligible schemes, so top-5 lists always
contain some non-matches. "Wrong-eligibility" is the share of returned schemes the user does not
qualify for; it is this project's analogue of a hallucination rate.

### Read these numbers honestly

- **The synthetic set is easy.** It is generated from templates I wrote alongside the parser, so
  100% query-understanding accuracy only shows the parser handles its own phrasing.
- **Ground truth comes from the same rule table the system uses.** The set measures parsing,
  retrieval and filtering. It cannot tell you whether the rules match real government criteria.
- **`data/eval_hard.json` (8 messy queries) was used to fix parser bugs**, so it is now a
  regression test, not an unbiased measure. Four of the first eight probe queries had errors
  before the fixes; the "papa kisan hai" case was removed from the set as ambiguous rather than fixed.
- **Known limitation:** the parser attributes facts to the speaker. "papa kisan hai" is read as
  the user being a farmer, which is sometimes right (PM-Kisan is family based) and sometimes wrong.
- **The scheme data is a 22-scheme sample.** Scheme names are real, but eligibility values are
  simplified placeholders. Verify every rule against official sources before any real use.

## What to do next (this is what makes it a final-year project)

1. **Replace the sample data.** Collect 150+ schemes from myScheme.gov.in and state portals
   (respect each site's terms and robots.txt), extract structured eligibility fields, and keep
   the source URL per scheme.
2. **Build a real test set.** Hand-label 100+ real queries with correct schemes, checked against
   the official documents. Keep it untouched while you develop, and report results on it.
3. **Upgrade retrieval.** Implement the same `fit` / `search` interface with multilingual
   embeddings (`intfloat/multilingual-e5-base` or `BAAI/bge-m3`) and FAISS. Report TF-IDF vs
   embeddings vs hybrid on your hand-labelled set.
4. **Upgrade query understanding.** Fine-tune a small token-classification model on code-mixed
   text (e.g. a multilingual BERT variant) and compare it with the rule-based parser.
5. **Add an LLM answer layer.** Let the LLM only rephrase retrieved records in the user's language,
   cite scheme names, and say "not sure" when evidence is weak. Measure hallucination rate by
   checking that every scheme in the output exists in the database.
6. **Stretch:** Hindi voice input, an "eligibility gap" feature, and a dashboard of which schemes
   people ask about most.

## Project layout

```
app.py                  Streamlit demo (editable parsed profile in the sidebar)
data/schemes.json       22 sample schemes
data/eval_questions.json  generated evaluation set
data/eval_hard.json     hand-written messy parser cases
scripts/generate_eval.py  synthetic eval generator (seeded)
src/                    query_parser, eligibility, retriever, pipeline, evaluate
tests/test_pipeline.py  17 tests
```

## Disclaimer

Sample data for learning and demonstration. This is not official guidance; always confirm
eligibility and documents on the official scheme portal before applying.
