"""
Stop-word lists.

The standard English list is embedded here rather than fetched from NLTK at
import time. The previous preprocessor did this::

    try:
        NLTK_STOP_WORDS = set(stopwords.words('english'))
    except LookupError:
        nltk.download('stopwords', quiet=True)
        NLTK_STOP_WORDS = set(stopwords.words('english'))

which reaches out to the network during module import. On a machine with no
connection -- a defense-room laptop, for instance -- that raises during Django
startup and takes the whole application down. The list is a fixed, stable
corpus, so embedding it removes the dependency entirely; NLTK is still consulted
opportunistically when it happens to be installed and already has the data.
"""

from __future__ import annotations

#: NLTK's English stop-word list, embedded verbatim.
ENGLISH_STOP_WORDS: frozenset[str] = frozenset({
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves',
    'you', "you're", "you've", "you'll", "you'd", 'your', 'yours',
    'yourself', 'yourselves', 'he', 'him', 'his', 'himself',
    'she', "she's", 'her', 'hers', 'herself', 'it', "it's", 'its', 'itself',
    'they', 'them', 'their', 'theirs', 'themselves',
    'what', 'which', 'who', 'whom', 'this', 'that', "that'll", 'these', 'those',
    'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
    'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing',
    'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until',
    'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between',
    'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to',
    'from', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again',
    'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how',
    'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some',
    'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too',
    'very', 's', 't', 'can', 'will', 'just', 'don', "don't", 'should',
    "should've", 'now', 'd', 'll', 'm', 'o', 're', 've', 'y',
    'ain', 'aren', "aren't", 'couldn', "couldn't", 'didn', "didn't",
    'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven', "haven't",
    'isn', "isn't", 'ma', 'mightn', "mightn't", 'mustn', "mustn't",
    'needn', "needn't", 'shan', "shan't", 'shouldn', "shouldn't",
    'wasn', "wasn't", 'weren', "weren't", 'won', "won't", 'wouldn', "wouldn't",
})

#: Vocabulary that appears in nearly every academic abstract and therefore
#: carries almost no discriminative signal. Removing it concentrates the
#: similarity score on subject matter rather than on academic register.
#:
#: These are stop words *for this corpus*: in a collection where every document
#: is a research abstract, "this study proposes" is the equivalent of "the".
ACADEMIC_STOP_WORDS: frozenset[str] = frozenset({
    'study', 'studies', 'paper', 'papers', 'research', 'researcher',
    'propose', 'proposed', 'proposes', 'present', 'presented', 'presents',
    'show', 'showed', 'shows', 'shown', 'result', 'results',
    'use', 'used', 'uses', 'using', 'utilize', 'utilized', 'utilizing',
    'base', 'based', 'approach', 'approaches', 'method', 'methods',
    'methodology', 'technique', 'techniques',
    'also', 'however', 'therefore', 'thus', 'moreover', 'furthermore',
    'additionally', 'consequently', 'hence',
    'aim', 'aims', 'aimed', 'objective', 'objectives', 'goal', 'goals',
    'conclusion', 'conclusions', 'conclude', 'concluded',
    'finding', 'findings', 'demonstrate', 'demonstrated', 'demonstrates',
    'evaluate', 'evaluated', 'evaluation', 'test', 'tested', 'testing',
    'develop', 'developed', 'development',
    'implement', 'implemented', 'implementation',
    'conduct', 'conducted', 'obtain', 'obtained',
    'provide', 'provided', 'provides', 'indicate', 'indicated', 'indicates',
    'respectively', 'various', 'several', 'significant', 'significantly',
})

#: Domain vocabulary that must survive both stop-word removal and
#: lemmatisation. Without protection, spaCy lemmatises "systems" to "system"
#: and "networks" to "network" -- harmless -- but also collapses distinctions
#: that matter in a computing archive, and "data"/"media" get mangled by
#: Latin plural rules.
#:
#: Entries containing a hyphen are merged back into a single token before
#: tokenisation; see ``TextPreprocessor._merge_protected_spans``.
PROTECTED_TERMS: frozenset[str] = frozenset({
    # Machine learning and AI
    'neural', 'network', 'networks', 'cnn', 'rnn', 'lstm', 'gru', 'gan',
    'transformer', 'transformers', 'bert', 'gpt', 'sbert', 'nlp', 'llm',
    'machine', 'learning', 'deep', 'reinforcement', 'supervised',
    'unsupervised', 'semi-supervised', 'classification', 'regression',
    'clustering', 'tensorflow', 'pytorch', 'keras', 'scikit', 'yolo',
    'mobilenet', 'resnet', 'efficientnet', 'transfer', 'ensemble',
    'random', 'forest', 'boosting', 'xgboost', 'svm', 'bayes', 'knn',
    'perceptron', 'backpropagation', 'overfitting', 'hyperparameter',
    # Web and mobile
    'api', 'rest', 'restful', 'graphql', 'react', 'angular', 'vue', 'django',
    'flask', 'nodejs', 'php', 'laravel', 'android', 'ios', 'flutter',
    'html', 'css', 'javascript', 'typescript', 'webapp', 'frontend',
    'backend', 'fullstack', 'responsive', 'progressive',
    # Data and databases
    'sql', 'nosql', 'mysql', 'postgresql', 'mongodb', 'firebase', 'redis',
    'database', 'databases', 'schema', 'query', 'queries', 'index', 'indexing',
    'dataset', 'datasets', 'data', 'warehouse', 'etl', 'olap',
    # Security
    'encryption', 'authentication', 'authorization', 'cybersecurity',
    'firewall', 'malware', 'phishing', 'vulnerability', 'vulnerabilities',
    'intrusion', 'penetration', 'owasp', 'xss', 'cryptographic', 'hashing',
    'blockchain', 'ledger', 'ethereum', 'smart', 'contract',
    # IoT and hardware
    'iot', 'arduino', 'raspberry', 'sensor', 'sensors', 'embedded',
    'microcontroller', 'rfid', 'bluetooth', 'wifi', 'ble', 'beacon',
    'ultrasonic', 'actuator', 'gpio', 'esp32',
    # NLP and IR
    'preprocessing', 'tokenization', 'tokenisation', 'vectorization',
    'embedding', 'embeddings', 'cosine', 'similarity', 'tfidf', 'tf-idf',
    'idf', 'frequency', 'lemmatization', 'stemming', 'corpus', 'ngram',
    'wordpiece', 'semantic', 'lexical', 'sentiment',
    # Computing generally
    'algorithm', 'algorithms', 'software', 'hardware', 'system', 'systems',
    'application', 'applications', 'framework', 'architecture', 'microservice',
    'performance', 'optimization', 'accuracy', 'precision', 'recall', 'f1',
    'detection', 'recognition', 'prediction', 'predictive', 'analysis',
    'analytics', 'mining', 'information', 'retrieval', 'processing',
    'image', 'text', 'speech', 'audio', 'video', 'computer', 'vision',
    'augmented', 'virtual', 'reality', 'cloud', 'edge', 'distributed',
    'parallel', 'concurrency', 'latency', 'throughput', 'scalability',
    'ocr', 'gis', 'gps', 'qr', 'ar', 'vr',
    # Academic computing context
    'lms', 'sims', 'erp', 'crm', 'usability', 'heuristic', 'agile', 'scrum',
})

#: The union applied during stop-word removal.
ALL_STOP_WORDS: frozenset[str] = ENGLISH_STOP_WORDS | ACADEMIC_STOP_WORDS

#: Single characters kept despite the minimum-length rule, because each names a
#: programming language or a standard metric in this domain.
MEANINGFUL_SINGLE_CHARS: frozenset[str] = frozenset({'r', 'c', 'k'})


def _build_protected_canonical() -> dict[str, str]:
    """
    Map inflected protected terms onto their singular form.

    Protecting a term from lemmatisation preserves its surface form, which is the
    point -- but it also blocks the plural fold, and that breaks matching: a
    proposal saying "neural networks" would share no lexical token with an
    archived study saying "neural network", because both forms are protected and
    therefore both survive unchanged.

    So protected terms are folded to a canonical form, but only when the
    singular is *itself* a protected term. That keeps the fold safe -- it can
    never invent a word the domain list does not already contain -- while
    restoring plural/singular matching.
    """
    canonical: dict[str, str] = {}
    for term in PROTECTED_TERMS:
        if term.endswith('ies') and f'{term[:-3]}y' in PROTECTED_TERMS:
            canonical[term] = f'{term[:-3]}y'          # queries -> query
        elif term.endswith('es') and term[:-2] in PROTECTED_TERMS:
            canonical[term] = term[:-2]                # microservices -> microservice
        elif term.endswith('s') and term[:-1] in PROTECTED_TERMS:
            canonical[term] = term[:-1]                # networks -> network
    return canonical


#: Inflected protected term -> canonical protected term.
PROTECTED_CANONICAL: dict[str, str] = _build_protected_canonical()


def canonical_protected(term: str) -> str:
    """Fold a protected term to its canonical form, or return it unchanged."""
    return PROTECTED_CANONICAL.get(term, term)


def load_stop_words() -> frozenset[str]:
    """
    Return the stop-word set, preferring NLTK's copy when it is already present.

    Never triggers a download. If NLTK is installed and its corpus is available,
    its list is unioned in (guarding against drift between the embedded copy and
    the installed one); otherwise the embedded list is used unchanged.
    """
    try:
        from nltk.corpus import stopwords  # noqa: PLC0415 - optional dependency

        return ALL_STOP_WORDS | frozenset(stopwords.words('english'))
    except Exception:
        # Covers ImportError (NLTK absent) and LookupError (corpus not
        # downloaded). Either way the embedded list is sufficient.
        return ALL_STOP_WORDS
