"""
Research similarity detection engine.

Layout
------

==========================  ===================================================
:mod:`engine.config`        Mode and variant resolution, validation, system check
:mod:`engine.errors`        Typed engine exceptions
:mod:`engine.sanitizer`     Input sanitisation gate
:mod:`engine.stopwords`     Stop-word and protected-term vocabularies
:mod:`engine.preprocessor`  Segmentation, tokenisation, stop-words, lemmatisation
:mod:`engine.tfidf`         Three interchangeable TF-IDF variants
:mod:`engine.sbert_engine`  Sentence embeddings and semantic similarity
:mod:`engine.similarity`    Orchestrator: hybrid / tfidf / sbert modes
==========================  ===================================================

Nothing is imported eagerly here. Importing this package must not pull in numpy,
spaCy, PyTorch or Django settings, because:

- :mod:`engine.tfidf` is usable standalone, outside Django entirely;
- ``mode='tfidf'`` must run on a machine where ``sentence-transformers`` was
  never installed;
- ``manage.py migrate`` should not load a language model.

Import the specific module you need.
"""
