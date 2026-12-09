# CCIS Research Similarity Detection Engine

Compares a proposed research title, background and problem statement against an
archive of existing CCIS studies, and reports the arithmetic behind every score.

Two similarity signals are combined:

- **TF-IDF** — lexical overlap. Available in three interchangeable term-frequency
  variants: **raw**, **logarithmic** and **augmented**.
- **SBERT** — semantic overlap, via sentence embeddings. Catches studies that mean
  the same thing in different words.

The default configuration is the **hybrid** of both:
`S(total) = 0.4 × TF-IDF_cosine + 0.6 × SBERT_cosine`, with the **raw** TF-IDF
variant. Either component can also be run entirely on its own.

---

## Quick start

```bash
pip install -r requirements.txt
```

```bash
python -m spacy download en_core_web_sm
```

```bash
cd backend && python manage.py migrate
```

```bash
cd backend && python manage.py seed_data
```

```bash
cd backend && python manage.py runserver
```

```bash
cd frontend && npm install && npm run dev
```

Open <http://localhost:5173>.

`seed_data` prints generated administrator and faculty passwords **once** — copy
them before closing the terminal. They are not stored anywhere else and differ on
every installation. To generate new ones:

```bash
cd backend && python manage.py seed_data --reset-passwords
```

### Running without MySQL

The default database is MySQL, matching the XAMPP setup. To run with no database
server at all — useful for development and required for the test suite — put this
in a `.env` file at the project root:

```
DB_ENGINE=sqlite
```

Copy `.env.example` to `.env` to see every available setting.

### Running without PyTorch

`sentence-transformers` pulls in PyTorch, several gigabytes of it. If it is not
installed, the engine still works: hybrid mode falls back to lexical-only scoring
and says so in the response, and `ENGINE_MODE=tfidf` runs at full capability with
nothing but numpy and scikit-learn. Install semantic scoring later with:

```bash
pip install sentence-transformers && cd backend && python manage.py reindex --semantic-only
```

---

## Selecting the mode and the TF-IDF variant

Both are chosen in `SIMILARITY_ENGINE` in
[backend/config/settings.py](backend/config/settings.py), then the server is
restarted. They are deliberately **not** request parameters: a score is only
interpretable against a known configuration, and letting a client choose would
make the stored comparison history incomparable.

```python
SIMILARITY_ENGINE = {
    'MODE': 'hybrid',            # 'hybrid' | 'tfidf' | 'sbert'
    'TFIDF_VARIANT': 'raw',      # 'raw' | 'logarithmic' | 'augmented'
    'WEIGHTS': {'tfidf': 0.4, 'sbert': 0.6},
    'TOP_K': 5,
    'SBERT_MODEL': 'all-MiniLM-L6-v2',
    'ALLOW_DEGRADED': True,
    'MAX_INPUT_CHARS': 10000,
}
```

Each value can also be set by environment variable — `ENGINE_MODE`,
`ENGINE_TFIDF_VARIANT`, `ENGINE_WEIGHT_TFIDF`, `ENGINE_WEIGHT_SBERT` — so a
configuration can be switched without editing source.

### Modes

| `MODE` | Formula | Requires |
| --- | --- | --- |
| `hybrid` *(default)* | `0.4 × TF-IDF + 0.6 × SBERT` | both components |
| `tfidf` | `TF-IDF_cosine` | numpy + scikit-learn |
| `sbert` | `SBERT_cosine` | sentence-transformers |

In `tfidf` and `sbert` mode the weights are forced to 1.0 and 0.0 automatically,
so an identical document reports 100% rather than 40%.

The modes are fully isolated. `tfidf` never imports `sentence_transformers`;
`sbert` never builds a TF-IDF index. If `hybrid` is configured and SBERT is
unavailable, it degrades to lexical-only and reports
`engine.degraded: true` plus an explanation in `warnings` — rather than failing
the request. Set `ALLOW_DEGRADED: False` to make that an error instead.

### TF-IDF variants

Each lives in its own module and is independently usable. All three share the
same vocabulary construction, IDF, L2 normalisation and cosine — they differ in
exactly one function, which is what makes them comparable.

| `TFIDF_VARIANT` | Term frequency | Module |
| --- | --- | --- |
| `raw` *(default)* | `TF = f(t,d)` | [raw.py](backend/engine/tfidf/raw.py) |
| `logarithmic` | `TF = 1 + log(f(t,d))` | [logarithmic.py](backend/engine/tfidf/logarithmic.py) |
| `augmented` | `TF = 0.5 + 0.5 × f(t,d) / max f(t′,d)` | [augmented.py](backend/engine/tfidf/augmented.py) |

**Raw** is the textbook baseline: repetition scales the weight linearly, making it
the most sensitive to emphasis and the most influenced by document length.

**Logarithmic** compresses repetition, so a term appearing twenty times weighs
about four times a single mention rather than twenty. Discrimination then comes
from *how many* distinctive terms two studies share rather than how insistently
either repeats one. This is the standard choice in information retrieval.

**Augmented** divides by the document's own maximum, making term frequency
independent of document length — the classical fix for comparing a short title
against a long abstract. Every present term lands in `[0.5, 1.0]`.

> **Reading variant scores.** Absolute scores are **not** comparable *between*
> variants. Augmented TF gives every present term a floor of 0.5, so it
> systematically produces higher cosines. Compare rankings and the gaps between
> documents *within* one variant.

Using a variant directly, outside Django:

```python
from engine.tfidf.logarithmic import LogarithmicTFIDF

index = LogarithmicTFIDF().fit(corpus_tokens)   # list of token lists
vector, counts = index.transform(query_tokens)
scores = index.cosine_scores(vector)            # one cosine per document
```

### Verifying a configuration

An invalid mode, an unknown variant, or weights that do not sum to 1.0 are
reported by Django's system check — so a typo blocks startup with a message
naming the valid options, instead of surfacing as a 500 on someone's first
analysis:

```bash
cd backend && python manage.py check
```

To score one query under all three variants and all three modes without editing
settings:

```bash
cd backend && python manage.py compare_variants --title "Your proposed title" --modes --show-terms
```

That reports each variant's ranking, whether the variants agree on the closest
study, and the per-term contributions behind the top match.

---

## How a score is computed

### 1. Sanitisation

HTML and script content is removed, entities are decoded, Unicode is normalised
to NFKC, zero-width and control characters are stripped, and length is bounded.

The gate does **not** strip SQL keywords. Removing `SELECT`, `CREATE`, `UPDATE`
and `DELETE` from free text deletes ordinary English — "the system will **create**
a dashboard and **update** records" loses both verbs — and buys nothing, because
this text is scored, never executed. All database access goes through the Django
ORM with bound parameters.

The report distinguishes `threats_neutralized` (a real security event) from
`normalizations` (routine tidying), so truncating a long abstract is no longer
reported as an attack.

### 2. Preprocessing

One pass over the text produces the token stream:

1. **Segmentation** into sentences.
2. **Tokenisation and normalisation** — lowercase, discard punctuation and bare
   numerals. Hyphenated domain terms such as `tf-idf` are kept whole.
3. **Stop-word removal** — English function words plus academic register
   ("this paper proposes", "the results show"), which appears in every abstract
   and therefore carries no discriminative signal. Domain terminology is exempt.
4. **Lemmatisation** — inflected forms reduced to dictionary form, so "detecting"
   matches "detect". Domain terms bypass the lemmatiser but are still folded to a
   canonical form, so "networks" and "network" match.

If spaCy or its model is unavailable, preprocessing degrades to a regex tokeniser
with suffix-rule lemmatisation and reports which backend ran.

### 3. TF-IDF

For the selected variant, with `f(t,d)` the raw count of term `t` in document `d`
and `N` the number of archived studies:

```
TF(t,d)  = per the variant table above
IDF(t)   = ln((N + 1) / (df(t) + 1)) + 1
w(t,d)   = TF(t,d) × IDF(t),  then w / ||w||
cosine   = Q · D               (both vectors are unit length)
```

Because the weights are non-negative and both vectors are normalised, the cosine
equals the sum of the per-term products — which is exactly what the interface
displays, so the score can be verified by hand from the table on screen.

### 4. SBERT

The cleaned text is WordPiece-tokenised and encoded into a dense sentence
embedding. Cosine similarity of the embeddings is the semantic score. The response
also exposes the angular distance `arccos(cosine)`, which unlike the cosine is a
true metric, so gaps between scores can be compared directly.

### 5. Interpretation

A score is a weighted cosine between vector representations: a measure of
**topical overlap**, not a percentage of copied text. Every score is therefore
paired with a band and the action it implies:

| Score | Band | Meaning |
| --- | --- | --- |
| ≥ 0.80 | Very high overlap | Topically very close to an existing study. Expect to justify what is new. |
| ≥ 0.65 | High overlap | Substantial overlap. Narrow the scope or shift the contribution. |
| ≥ 0.45 | Moderate overlap | Shares a domain and some methods. Normal in an active field; review the matches. |
| ≥ 0.25 | Low overlap | Only general subject vocabulary is shared. |
| < 0.25 | Minimal overlap | No meaningful similarity. |

---

## Indexing the archive

Every archived study stores its preprocessed token list and its SBERT embedding.
This is what makes comparison fast: without it, the full language pipeline runs
over the entire archive on every single request.

The local research archive is not included in this source-only repository. Add
archive records through the application or API; records saved through the API
are indexed automatically. If you import your own records outside Django, run:

```bash
cd backend && python manage.py reindex
```

| Command | Purpose |
| --- | --- |
| `reindex` | Index whatever is missing |
| `reindex --force` | Rebuild everything |
| `reindex --lexical-only` | Token lists only; needs no ML dependencies |
| `reindex --semantic-only` | Embeddings only |
| `reindex --report-duplicates` | List archive records sharing a title |

An unindexed record still scores correctly — it is preprocessed live — it is just
slow. The archive and security screens both show index coverage, and the API
reports it at `/api/research/engine/`.

Duplicate titles are reported rather than deleted: they inflate the document
frequency of their shared terms, which lowers those terms' IDF and weakens the
scores that depend on them, but removing archived studies is an administrator's
decision, not a migration's.

---

## Roles

| Role | Capabilities |
| --- | --- |
| Student | Run comparisons, view own history, browse the archive |
| Faculty | Also add and edit archive records |
| Administrator | Also delete records, manage accounts, view login monitoring |

Students self-register and are always created as students — `role` is not a field
on the public registration endpoint. Faculty and administrator accounts are
provisioned by an administrator.

An administrator cannot change their own role, deactivate themselves, or delete
their own account, and the server refuses any change that would leave no active
administrator.

Sign-in and registration are rate limited. Every attempt, successful or not, is
recorded with its IP address; `X-Forwarded-For` is only trusted when
`TRUST_PROXY_HEADERS=true`, since trusting it unconditionally would let any client
forge the address in the security log.

---

## Tests

```bash
cd backend && DB_ENGINE=sqlite python manage.py test
```

75 tests covering the term-frequency formulas against hand-computed values,
smoothed IDF, self-similarity, breakdown/score reconciliation, sanitiser
preservation of ordinary English, mode isolation including lexical-only with SBERT
absent, archive loading, the API, role safeguards and throttling.

On Windows PowerShell, set the variable separately:

```bash
cd backend; $env:DB_ENGINE='sqlite'; python manage.py test
```

---

## Layout

```
backend/
  config/            settings, URLs, pagination, exception handling
  engine/
    config.py        mode and variant resolution, validation, system check
    errors.py        typed engine exceptions
    sanitizer.py     input sanitisation gate
    stopwords.py     stop-word and protected-term vocabularies
    preprocessor.py  segmentation, tokenisation, stop-words, lemmatisation
    tfidf/
      base.py        shared machinery: vocabulary, IDF, cosine, breakdown
      raw.py         TF = f(t,d)
      logarithmic.py TF = 1 + log(f(t,d))
      augmented.py   TF = 0.5 + 0.5 f / max f
    sbert_engine.py  sentence embeddings, safe vector storage
    similarity.py    orchestrator: hybrid / tfidf / sbert
  accounts/          users, roles, authentication, login monitoring
  research/          archive, indexing service, comparison API
frontend/
  src/
    api/             axios client with token refresh, endpoint definitions
    context/         authentication state
    components/      UI primitives, app shell, score display
    pages/           one file per screen
    styles/          design tokens, base, component styles
```

Local secrets, databases, account credentials, research datasets, thesis
materials, backups, virtual environments and generated dependencies are
intentionally excluded. Tutorial screenshots are omitted because they contain
local account and archive data; the tutorial remains available in text-only
form. For local setup, copy `.env.example` to `.env`.

---

## Notes on this revision

This revision addresses defects that changed results:

- The comparison silently ran against a **truncated archive** — it abandoned its
  loop at the first study without an embedding, which on a standard install meant
  comparing against roughly 15 studies instead of 115.
- The sanitiser **deleted ordinary English verbs** from the text before scoring it.
- The displayed term frequency **did not match the one used in the score**, so the
  step-by-step table did not multiply out.
- Admin safeguards raised a non-existent exception class and returned **500
  instead of 403**, so those protections did not work.
- A display name containing a space was **rejected at registration**, because the
  field inherited Django's username validator.
- Saving an archive record **reported failure after succeeding**, because the form
  was reset after an `await`.

