"""
Text preprocessing and feature standardisation.

Pipeline, in order:

1. **Segmentation** -- split into sentences (reported for display).
2. **Tokenisation and normalisation** -- split into tokens, lowercase, discard
   punctuation, whitespace and bare numerals.
3. **Stop-word removal** -- the embedded English list plus an academic-register
   list, with domain terms exempted.
4. **Lemmatisation** -- morphological reduction, with domain terms preserved.

What changed and why
--------------------
**One spaCy pass instead of two.** The previous ``_lemmatize`` joined the token
list back into a string and re-ran the full pipeline over it. spaCy then
re-tokenised, splitting on internal punctuation, so ``tf-idf`` came back as three
tokens and the returned list could be *longer* than the input. The step display
then did ``zip(tokens_before, tokens_after)`` and reported misaligned pairs as
lemmatisation changes -- output like ``{original: 'neural', lemmatized: '-'}``.
Here each token carries its own surface form and lemma through a single pass, so
the change log is aligned by construction.

**Hyphenated domain terms survive.** ``tf-idf`` is in ``PROTECTED_TERMS`` but
under the old code never existed as a single token, so the protection never
fired. Protected hyphenated spans are now merged with spaCy's retokeniser before
any filtering.

**The parser and NER are excluded.** Only the tagger, attribute ruler and
lemmatiser contribute to lemmatisation; the dependency parser and entity
recogniser ran on every document and produced nothing this pipeline reads.

**The model loads lazily.** ``spacy.load`` sat at module scope, so the model was
loaded by *every* ``manage.py`` invocation -- ``migrate``, ``makemigrations``,
``shell``, ``collectstatic``. It now loads on first use.

**No ``nlp.vocab[...]`` lookups.** Stop-word checking went through
``self.nlp.vocab[token].is_stop``, and every lookup interns the string in the
vocabulary's ``StringStore`` -- unbounded memory growth in a long-running server.
Stop-word state is read from the parsed token instead.

**There is a fallback backend.** If spaCy or its model is missing, preprocessing
degrades to a regex tokeniser with suffix-rule lemmatisation rather than failing.
The active backend is reported in the result, so a degraded run is visible rather
than silent.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from functools import lru_cache

from .stopwords import (
    MEANINGFUL_SINGLE_CHARS,
    PROTECTED_TERMS,
    canonical_protected,
    load_stop_words,
)

#: Sentence boundary: terminal punctuation followed by whitespace. Avoids
#: splitting on a decimal point or a common abbreviation.
_SENTENCE_BOUNDARY = re.compile(r'(?<=[.!?])\s+(?=[A-Z(\[])')

#: Fallback tokeniser: word characters plus internal hyphens and apostrophes.
_FALLBACK_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9''-]*|[0-9]+(?:\.[0-9]+)?%?")

#: A bare numeral or percentage, discarded during normalisation -- "96.8%" says
#: nothing about what a study is *about*.
_PURE_NUMBER = re.compile(r'^[\d.,%/]+$')

#: Protected terms containing a hyphen, which tokenisers split by default.
_HYPHENATED_PROTECTED: frozenset[str] = frozenset(
    term for term in PROTECTED_TERMS if '-' in term
)

#: Longest protected hyphenated term, in tokens -- bounds the merge scan.
_MAX_MERGE_WINDOW = max(
    (len(re.split(r'(-)', term)) for term in _HYPHENATED_PROTECTED),
    default=1,
)

#: Suffix rules for the no-spaCy fallback, longest suffix first.
_FALLBACK_SUFFIX_RULES: tuple[tuple[str, str], ...] = (
    ('ies', 'y'), ('sses', 'ss'), ('ches', 'ch'), ('shes', 'sh'),
    ('xes', 'x'), ('zes', 'z'), ('ses', 's'),
    ('ing', ''), ('ed', ''), ('s', ''),
)


@dataclass
class PreprocessResult:
    """The output of preprocessing one text."""

    tokens: list[str]
    processed_text: str
    backend: str
    steps: list[dict] = field(default_factory=list)

    @property
    def token_count(self) -> int:
        return len(self.tokens)

    def as_dict(self) -> dict:
        payload = {
            'processed_text': self.processed_text,
            'tokens': self.tokens,
            'token_count': self.token_count,
            'backend': self.backend,
        }
        if self.steps:
            payload['steps'] = self.steps
        return payload


@dataclass
class _Token:
    """One token carrying its surface form and lemma together.

    Keeping both on the same object is what makes the lemmatisation change log
    correct: there is no positional zip between two separately-derived lists.
    """

    surface: str
    lemma: str
    is_stop: bool
    is_alpha: bool
    protected: bool = False

    @property
    def final(self) -> str:
        """
        The token as it enters the vector space.

        Protected terms bypass the lemmatiser but are still folded to their
        canonical form, so "networks" and "network" match each other while
        neither is mangled by general morphological rules.
        """
        if self.protected:
            return canonical_protected(self.surface)
        return self.lemma


class TextPreprocessor:
    """
    Preprocessing pipeline with per-step reporting.

    Thread-safe: the spaCy model is loaded once under a lock and is only ever
    read afterwards. No instance state changes per call.
    """

    #: Display names for the two backends.
    BACKEND_SPACY = 'spacy'
    BACKEND_FALLBACK = 'regex-fallback'

    def __init__(self, model_name: str = 'en_core_web_sm'):
        self.model_name = model_name
        self._nlp = None
        self._nlp_failed = False
        self._lock = threading.Lock()
        self._stop_words = load_stop_words()

    # ── Model management ───────────────────────────────────────────────

    @property
    def backend(self) -> str:
        """Which backend will run, without forcing a model load."""
        if self._nlp is not None:
            return self.BACKEND_SPACY
        if self._nlp_failed:
            return self.BACKEND_FALLBACK
        return 'undetermined'

    def _get_nlp(self):
        """
        Load the spaCy model on first use, or return ``None`` if unavailable.

        Only the components lemmatisation actually needs are kept. The
        ``en_core_web_sm`` lemmatiser is rule-based and reads part-of-speech
        tags, so ``tok2vec``, ``tagger`` and ``attribute_ruler`` must stay;
        ``parser``, ``ner`` and ``senter`` are excluded.
        """
        if self._nlp is not None or self._nlp_failed:
            return self._nlp

        with self._lock:
            if self._nlp is not None or self._nlp_failed:
                return self._nlp
            try:
                import spacy  # noqa: PLC0415 - optional, loaded lazily

                self._nlp = spacy.load(
                    self.model_name,
                    exclude=['parser', 'ner', 'senter'],
                )
                # Abstracts are a few hundred words; the default 1M-character
                # limit is irrelevant, but raise the batch efficiency ceiling.
                self._nlp.max_length = 2_000_000
            except Exception:
                # spaCy absent, or the model was never downloaded. Degrade
                # rather than take the request down.
                self._nlp_failed = True
                self._nlp = None
            return self._nlp

    def warm_up(self) -> str:
        """
        Force the model to load and report which backend won.

        Called from an AppConfig-free context such as a management command, so
        the first user request does not pay the load cost.
        """
        self._get_nlp()
        return self.backend

    # ── Public API ─────────────────────────────────────────────────────

    def preprocess(self, text: str, return_steps: bool = False) -> PreprocessResult:
        """
        Run the full pipeline.

        Args:
            text: Sanitised input text.
            return_steps: Include the intermediate per-step record used by the
                UI's "preprocessing procedure" panel. Off by default, because
                building it for every archived document was pure waste.

        Returns:
            A :class:`PreprocessResult`.
        """
        steps: list[dict] = []

        if not text or not text.strip():
            return PreprocessResult(
                tokens=[], processed_text='', backend=self.backend, steps=steps
            )

        # ── Step 1: segmentation ───────────────────────────────────────
        segments = self.segment(text)
        if return_steps:
            steps.append({
                'name': 'Text segmentation',
                'description': (
                    'Input is split into sentence segments on terminal '
                    'punctuation followed by a capitalised continuation.'
                ),
                'tool': 'Python re',
                'result': segments[:20],
                'count': len(segments),
            })

        # ── Step 2: tokenisation ───────────────────────────────────────
        parsed = self._parse(text)
        if return_steps:
            steps.append({
                'name': 'Tokenisation and normalisation',
                'description': (
                    'Text is split into tokens, lowercased, and stripped of '
                    'punctuation, whitespace and bare numerals. Hyphenated '
                    'domain terms such as "tf-idf" are kept as single tokens.'
                ),
                'tool': (
                    f'spaCy {self.model_name} (parser and NER excluded)'
                    if self.backend == self.BACKEND_SPACY
                    else 'regex fallback tokeniser'
                ),
                'result': [t.surface for t in parsed[:50]],
                'count': len(parsed),
            })

        # ── Step 3: stop-word removal ──────────────────────────────────
        before_stop = len(parsed)
        kept = [t for t in parsed if not self._is_stop_word(t)]
        if return_steps:
            removed = [t.surface for t in parsed if self._is_stop_word(t)]
            steps.append({
                'name': 'Stop-word removal',
                'description': (
                    'Removes English function words and academic-register '
                    'vocabulary that appears in nearly every abstract. Domain '
                    'terms are exempt from removal.'
                ),
                'tool': 'Embedded English list + academic list + spaCy flags',
                'result': [t.surface for t in kept[:50]],
                'removed_sample': removed[:25],
                'removed_count': before_stop - len(kept),
                'remaining_count': len(kept),
            })

        # ── Step 4: lemmatisation ──────────────────────────────────────
        tokens = [t.final for t in kept]
        if return_steps:
            # Aligned by construction: surface and lemma come off the same
            # token object, so a change is never a positional accident.
            changes = [
                {'original': t.surface, 'lemmatized': t.final}
                for t in kept if t.surface != t.final
            ]
            steps.append({
                'name': 'Lemmatisation',
                'description': (
                    'Inflected forms are reduced to their dictionary form so '
                    '"detecting" and "detected" match "detect". Domain '
                    'terminology is preserved unchanged.'
                ),
                'tool': (
                    f'spaCy {self.model_name} lemmatiser'
                    if self.backend == self.BACKEND_SPACY
                    else 'suffix-rule fallback lemmatiser'
                ),
                'result': tokens[:50],
                'changes': changes[:25],
                'changed_count': len(changes),
                'protected_preserved': sum(1 for t in kept if t.protected),
            })

        return PreprocessResult(
            tokens=tokens,
            processed_text=' '.join(tokens),
            backend=self.backend,
            steps=steps,
        )

    def tokens_for(self, text: str) -> list[str]:
        """Token list only -- the hot path used when indexing the archive."""
        return self.preprocess(text, return_steps=False).tokens

    def segment(self, text: str) -> list[str]:
        """Split text into sentence segments."""
        return [s.strip() for s in _SENTENCE_BOUNDARY.split(text.strip()) if s.strip()]

    # ── Tokenisation backends ──────────────────────────────────────────

    def _parse(self, text: str) -> list[_Token]:
        """Tokenise and lemmatise, via spaCy when available."""
        nlp = self._get_nlp()
        if nlp is None:
            return self._parse_fallback(text)
        return self._parse_spacy(nlp, text)

    def _parse_spacy(self, nlp, text: str) -> list[_Token]:
        doc = nlp(text)
        self._merge_protected_spans(doc)

        tokens: list[_Token] = []
        for token in doc:
            if token.is_space or token.is_punct:
                continue
            surface = token.text.lower().strip()
            if not self._keep_surface(surface):
                continue

            protected = surface in PROTECTED_TERMS
            lemma = (token.lemma_ or surface).lower().strip()
            if not lemma:
                lemma = surface

            tokens.append(_Token(
                surface=surface,
                lemma=lemma,
                is_stop=bool(token.is_stop),
                is_alpha=bool(token.is_alpha),
                protected=protected,
            ))
        return tokens

    def _parse_fallback(self, text: str) -> list[_Token]:
        """Regex tokenisation with suffix-rule lemmatisation."""
        tokens: list[_Token] = []
        for match in _FALLBACK_TOKEN.finditer(text):
            surface = match.group(0).lower()
            if not self._keep_surface(surface):
                continue
            protected = surface in PROTECTED_TERMS
            tokens.append(_Token(
                surface=surface,
                lemma=surface if protected else _fallback_lemma(surface),
                is_stop=False,      # the embedded list covers this
                is_alpha=surface.isalpha(),
                protected=protected,
            ))
        return tokens

    @staticmethod
    def _merge_protected_spans(doc) -> None:
        """
        Merge protected hyphenated terms back into single tokens.

        spaCy splits ``tf-idf`` into ``tf``, ``-``, ``idf``, so the protected-term
        check could never match it. This scans for token windows whose joined
        text is a protected hyphenated term and merges them in one retokenise
        pass.
        """
        if not _HYPHENATED_PROTECTED:
            return

        spans = []
        i = 0
        while i < len(doc):
            for width in range(min(_MAX_MERGE_WINDOW, len(doc) - i), 1, -1):
                span = doc[i:i + width]
                if span.text.lower().replace(' ', '') in _HYPHENATED_PROTECTED:
                    spans.append(span)
                    i += width
                    break
            else:
                i += 1

        if not spans:
            return
        with doc.retokenize() as retokenizer:
            for span in spans:
                # Attributes must be set explicitly; the merged token inherits
                # nothing useful from its parts.
                retokenizer.merge(span, attrs={'LEMMA': span.text.lower()})

    @staticmethod
    def _keep_surface(surface: str) -> bool:
        """Reject empties, bare numerals and uninformative single characters."""
        if not surface:
            return False
        if _PURE_NUMBER.match(surface):
            return False
        if len(surface) == 1 and surface not in MEANINGFUL_SINGLE_CHARS:
            return False
        return True

    def _is_stop_word(self, token: _Token) -> bool:
        """
        Decide whether a token is a stop word.

        Protected domain terms are never stop words -- "data" and "system" are
        on spaCy's stop list but are meaningful in a computing archive.
        """
        if token.protected:
            return False
        if token.surface in self._stop_words:
            return True
        if token.lemma in self._stop_words:
            return True
        # spaCy's own flag, read from the parsed token rather than via a
        # vocabulary lookup that would intern the string.
        return token.is_stop


@lru_cache(maxsize=4096)
def _fallback_lemma(word: str) -> str:
    """Crude suffix-stripping lemmatiser for the no-spaCy path."""
    if len(word) <= 3:
        return word
    for suffix, replacement in _FALLBACK_SUFFIX_RULES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)] + replacement
    return word


#: Shared instance. Safe to share: the only mutable state is the lazily loaded
#: model, guarded by a lock and never reassigned after a successful load.
preprocessor = TextPreprocessor()
