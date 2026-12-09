"""
Django settings for the CCIS Research Similarity Detection Engine.

Configuration is read from the environment with development-friendly defaults,
so nothing here needs editing to run locally and no secret has to be committed
to change for deployment. Copy ``.env.example`` to ``.env`` and adjust.

The one block worth knowing about is ``SIMILARITY_ENGINE`` at the bottom: it
selects the scoring mode and the TF-IDF variant.
"""

from __future__ import annotations

import os
from datetime import timedelta
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


# ── Environment helpers ────────────────────────────────────────────────────

def env(key: str, default: str = '') -> str:
    return os.environ.get(key, default)


def env_bool(key: str, default: bool = False) -> bool:
    raw = os.environ.get(key)
    if raw is None:
        return default
    return raw.strip().lower() in ('1', 'true', 'yes', 'on')


def env_list(key: str, default: str = '') -> list[str]:
    raw = os.environ.get(key, default)
    return [item.strip() for item in raw.split(',') if item.strip()]


# Load a .env file if one exists, without requiring python-dotenv.
_env_file = BASE_DIR.parent / '.env'
if _env_file.is_file():
    for _line in _env_file.read_text(encoding='utf-8').splitlines():
        _line = _line.strip()
        if not _line or _line.startswith('#') or '=' not in _line:
            continue
        _key, _, _value = _line.partition('=')
        # Existing environment variables win, so a shell export overrides .env.
        os.environ.setdefault(_key.strip(), _value.strip().strip('"\''))


# ── Core ───────────────────────────────────────────────────────────────────

DEBUG = env_bool('DJANGO_DEBUG', True)

# In DEBUG an ephemeral key is fine and keeps a usable default with no secret in
# the repository. With DEBUG off a real key is mandatory: falling back to a
# committed literal in production -- as the previous settings did -- means anyone
# with the source can forge session cookies and password-reset tokens.
SECRET_KEY = env('DJANGO_SECRET_KEY')
if not SECRET_KEY:
    if DEBUG:
        SECRET_KEY = 'django-insecure-dev-only-do-not-use-in-production'
    else:
        raise RuntimeError(
            'DJANGO_SECRET_KEY must be set when DJANGO_DEBUG is false. '
            'Generate one with:\n'
            '  python -c "from django.core.management.utils import '
            'get_random_secret_key; print(get_random_secret_key())"'
        )

ALLOWED_HOSTS = env_list(
    'DJANGO_ALLOWED_HOSTS',
    'localhost,127.0.0.1,[::1]' if DEBUG else '',
)

#: Only honour X-Forwarded-For when actually behind a proxy. Off by default, so
#: the IP in the security log cannot be forged by the client.
TRUST_PROXY_HEADERS = env_bool('TRUST_PROXY_HEADERS', False)


# ── Applications ───────────────────────────────────────────────────────────

INSTALLED_APPS = [
    'django.contrib.admin',
    'django.contrib.auth',
    'django.contrib.contenttypes',
    'django.contrib.sessions',
    'django.contrib.messages',
    'django.contrib.staticfiles',
    # Third party
    'rest_framework',
    'rest_framework_simplejwt',
    'rest_framework_simplejwt.token_blacklist',
    'corsheaders',
    # Local
    'accounts',
    'research',
    'engine',
]

MIDDLEWARE = [
    'corsheaders.middleware.CorsMiddleware',
    'django.middleware.security.SecurityMiddleware',
    'django.contrib.sessions.middleware.SessionMiddleware',
    'django.middleware.common.CommonMiddleware',
    'django.middleware.csrf.CsrfViewMiddleware',
    'django.contrib.auth.middleware.AuthenticationMiddleware',
    'django.contrib.messages.middleware.MessageMiddleware',
    'django.middleware.clickjacking.XFrameOptionsMiddleware',
]

ROOT_URLCONF = 'config.urls'
WSGI_APPLICATION = 'config.wsgi.application'
ASGI_APPLICATION = 'config.asgi.application'

TEMPLATES = [
    {
        'BACKEND': 'django.template.backends.django.DjangoTemplates',
        'DIRS': [],
        'APP_DIRS': True,
        'OPTIONS': {
            'context_processors': [
                'django.template.context_processors.debug',
                'django.template.context_processors.request',
                'django.contrib.auth.context_processors.auth',
                'django.contrib.messages.context_processors.messages',
            ],
        },
    },
]


# ── Database ───────────────────────────────────────────────────────────────
# MySQL is the default. Set ``DB_ENGINE=sqlite`` to run with no database server
# at all -- useful for tests, and for working on the app when MySQL is not
# running.
#
# The two engines read different name settings on purpose. They previously
# shared ``DB_NAME``, which meant that switching DB_ENGINE to sqlite while
# DB_NAME was still set to the MySQL database silently opened an empty SQLite
# file named after it, and the app came up with no tables and no explanation.
# ``DB_NAME`` now means the MySQL database and nothing else; the SQLite file is
# ``SQLITE_NAME``, which almost nobody needs to set.

if env('DB_ENGINE', 'mysql').lower() in ('sqlite', 'sqlite3'):
    DATABASES = {
        'default': {
            'ENGINE': 'django.db.backends.sqlite3',
            'NAME': env('SQLITE_NAME') or str(BASE_DIR / 'db.sqlite3'),
            'OPTIONS': {
                # Concurrency defaults that stop "database is locked" during
                # indexing, which writes many rows in sequence.
                #'timeout': 20,
                #'init_command': 'PRAGMA journal_mode=WAL;',
            },
        }
    }
else:
    DATABASES = {
        'default': {
            'ENGINE': 'django.db.backends.mysql',
            'NAME': env('DB_NAME', 'research_engine_db'),
            'USER': env('DB_USER', 'root'),
            'PASSWORD': env('DB_PASSWORD', ''),
            'HOST': env('DB_HOST', '127.0.0.1'),
            'PORT': env('DB_PORT', '3306'),
            'OPTIONS': {
                'charset': 'utf8mb4',
                'init_command': "SET sql_mode='STRICT_TRANS_TABLES'",
            },
            # Reuse connections rather than opening one per request.
            'CONN_MAX_AGE': int(env('DB_CONN_MAX_AGE', '60')),
        }
    }

DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'
AUTH_USER_MODEL = 'accounts.User'


# ── Authentication ─────────────────────────────────────────────────────────

AUTH_PASSWORD_VALIDATORS = [
    {'NAME': 'django.contrib.auth.password_validation.UserAttributeSimilarityValidator'},
    {
        'NAME': 'django.contrib.auth.password_validation.MinimumLengthValidator',
        'OPTIONS': {'min_length': 8},
    },
    {'NAME': 'django.contrib.auth.password_validation.CommonPasswordValidator'},
    {'NAME': 'django.contrib.auth.password_validation.NumericPasswordValidator'},
]


# ── REST framework ─────────────────────────────────────────────────────────

REST_FRAMEWORK = {
    'DEFAULT_AUTHENTICATION_CLASSES': (
        'rest_framework_simplejwt.authentication.JWTAuthentication',
    ),
    'DEFAULT_PERMISSION_CLASSES': (
        'rest_framework.permissions.IsAuthenticated',
    ),
    'DEFAULT_PAGINATION_CLASS': 'config.pagination.StandardPagination',
    'PAGE_SIZE': int(env('API_PAGE_SIZE', '20')),
    'DEFAULT_THROTTLE_CLASSES': (
        'rest_framework.throttling.ScopedRateThrottle',
    ),
    'DEFAULT_THROTTLE_RATES': {
        # Brute-force protection. The login monitor recorded failed attempts
        # and nothing acted on them, so guessing was unlimited.
        'login': env('THROTTLE_LOGIN', '10/min'),
        'register': env('THROTTLE_REGISTER', '5/hour'),
        # Comparison is the expensive endpoint: it scores the whole archive.
        'compare': env('THROTTLE_COMPARE', '30/min'),
    },
    'EXCEPTION_HANDLER': 'config.exception_handler.api_exception_handler',
}

#: Lock an account after this many consecutive failed sign-ins, for this long.
#: An administrator can unlock it sooner from the Accounts page.
LOGIN_LOCKOUT_THRESHOLD = int(env('LOGIN_LOCKOUT_THRESHOLD', '5'))
LOGIN_LOCKOUT_MINUTES = int(env('LOGIN_LOCKOUT_MINUTES', '15'))

SIMPLE_JWT = {
    'ACCESS_TOKEN_LIFETIME': timedelta(minutes=int(env('JWT_ACCESS_MINUTES', '120'))),
    'REFRESH_TOKEN_LIFETIME': timedelta(days=int(env('JWT_REFRESH_DAYS', '7'))),
    'ROTATE_REFRESH_TOKENS': True,
    # Rotation without blacklisting leaves every superseded refresh token valid
    # for its full lifetime, so rotation provided no protection.
    'BLACKLIST_AFTER_ROTATION': True,
    'AUTH_HEADER_TYPES': ('Bearer',),
    'UPDATE_LAST_LOGIN': False,   # handled explicitly in LoginView
}


# ── CORS ───────────────────────────────────────────────────────────────────

CORS_ALLOWED_ORIGINS = env_list(
    'CORS_ALLOWED_ORIGINS',
    'http://localhost:5173,http://127.0.0.1:5173',
)
# Allowing every origin was unconditional before. Now it is a development
# convenience that a production deployment turns off by setting DEBUG false.
CORS_ALLOW_ALL_ORIGINS = env_bool('CORS_ALLOW_ALL_ORIGINS', DEBUG)
CORS_ALLOW_CREDENTIALS = True

CSRF_TRUSTED_ORIGINS = env_list(
    'CSRF_TRUSTED_ORIGINS',
    'http://localhost:5173,http://127.0.0.1:5173',
)


# ── Production hardening ───────────────────────────────────────────────────
# Applied only when DEBUG is off, so local development over plain HTTP works.

if not DEBUG:
    SECURE_SSL_REDIRECT = env_bool('SECURE_SSL_REDIRECT', True)
    SESSION_COOKIE_SECURE = True
    CSRF_COOKIE_SECURE = True
    SECURE_HSTS_SECONDS = int(env('SECURE_HSTS_SECONDS', '31536000'))
    SECURE_HSTS_INCLUDE_SUBDOMAINS = True
    SECURE_HSTS_PRELOAD = True
    SECURE_CONTENT_TYPE_NOSNIFF = True
    SECURE_REFERRER_POLICY = 'same-origin'
    X_FRAME_OPTIONS = 'DENY'
    if TRUST_PROXY_HEADERS:
        SECURE_PROXY_SSL_HEADER = ('HTTP_X_FORWARDED_PROTO', 'https')


# ── Internationalisation ───────────────────────────────────────────────────

LANGUAGE_CODE = 'en-us'
TIME_ZONE = env('TIME_ZONE', 'Asia/Manila')
USE_I18N = True
USE_TZ = True


# ── Static files ───────────────────────────────────────────────────────────

STATIC_URL = 'static/'
STATIC_ROOT = BASE_DIR / 'staticfiles'


# ── Logging ────────────────────────────────────────────────────────────────

LOGGING = {
    'version': 1,
    'disable_existing_loggers': False,
    'formatters': {
        'standard': {
            'format': '[{asctime}] {levelname} {name}: {message}',
            'style': '{',
        },
    },
    'handlers': {
        'console': {
            'class': 'logging.StreamHandler',
            'formatter': 'standard',
        },
    },
    'root': {'handlers': ['console'], 'level': 'INFO'},
    'loggers': {
        'accounts': {'level': env('LOG_LEVEL', 'INFO')},
        'research': {'level': env('LOG_LEVEL', 'INFO')},
        'engine': {'level': env('LOG_LEVEL', 'INFO')},
        # sentence-transformers and spaCy are chatty at INFO on first load.
        'sentence_transformers': {'level': 'WARNING'},
    },
}


# ══════════════════════════════════════════════════════════════════════════
#  SIMILARITY ENGINE
# ══════════════════════════════════════════════════════════════════════════
#
#  This is the block to edit to change how similarity is scored.
#
#  MODE -- which components run:
#
#    'hybrid'  TF-IDF and SBERT combined, weighted below.   <-- DEFAULT
#              The complete system: lexical term overlap plus semantic meaning.
#    'tfidf'   TF-IDF only. Needs no ML dependencies at all, so it runs
#              anywhere. Use it to demonstrate lexical scoring in isolation.
#    'sbert'   SBERT only. Requires sentence-transformers.
#
#  TFIDF_VARIANT -- which term-frequency scheme the TF-IDF component uses.
#  Applies in 'hybrid' and 'tfidf' modes; ignored in 'sbert' mode.
#
#    'raw'          TF = f(t,d)                        <-- DEFAULT
#                   Textbook baseline. Repeated terms scale the weight
#                   linearly, so it is the most sensitive to emphasis.
#    'logarithmic'  TF = 1 + log(f(t,d))
#                   Diminishing returns on repetition. Favours documents
#                   sharing many distinct terms over one repeated keyword.
#    'augmented'    TF = 0.5 + 0.5 x f(t,d) / max f(t',d)
#                   Scaled by the document's own maximum, so it is
#                   length-independent. Best for short text against long text;
#                   produces higher absolute scores, so compare rankings
#                   rather than raw values.
#
#  Each variant lives in its own module under backend/engine/tfidf/ and can be
#  used standalone. A name that is not recognised is reported by
#  "manage.py check" with the valid options, not discovered at request time.
#
#  After editing, restart the server. Verify with:
#      python manage.py check
#      python manage.py compare_variants --title "Your title"
#
SIMILARITY_ENGINE = {
    'MODE': env('ENGINE_MODE', 'hybrid'),
    'TFIDF_VARIANT': env('ENGINE_TFIDF_VARIANT', 'raw'),

    # Hybrid weights. Must sum to 1.0; enforced by a system check.
    # SBERT carries more weight because semantic overlap is the harder signal
    # and the one a reviewer cares about; TF-IDF anchors the score to shared
    # technical terminology, which embeddings can smooth over.
    'WEIGHTS': {
        'tfidf': float(env('ENGINE_WEIGHT_TFIDF', '0.4')),
        'sbert': float(env('ENGINE_WEIGHT_SBERT', '0.6')),
    },

    'TOP_K': int(env('ENGINE_TOP_K', '5')),
    'SBERT_MODEL': env('SBERT_MODEL', 'all-MiniLM-L6-v2'),

    # When True, 'hybrid' falls back to lexical-only scoring if SBERT is
    # unavailable, and says so in the response, instead of failing the request.
    'ALLOW_DEGRADED': env_bool('ENGINE_ALLOW_DEGRADED', True),

    # One authoritative input limit, shared by the serializer and the sanitiser.
    'MAX_INPUT_CHARS': int(env('ENGINE_MAX_INPUT_CHARS', '10000')),

    # How SBERT reads a text longer than its 256-word-piece input limit.
    # 'truncate' (the evaluated default) reads only the first 256 word pieces;
    # 'chunk' encodes the whole text in sentence-aligned pieces and averages
    # them. Changing it makes the stored vectors stale: run
    #     python manage.py reindex
    # afterwards so every study is re-encoded the same way.
    'SBERT_LONG_TEXT': env('ENGINE_SBERT_LONG_TEXT', 'truncate'),

    # Load the SBERT model on a background thread at startup. Importing torch
    # and loading the model costs around forty seconds on a cold process; doing
    # it here means the server absorbs that while starting rather than the
    # first person to run a comparison. Turn it off to start faster when only
    # the lexical presets will be used.
    'WARM_SBERT_ON_START': env_bool('ENGINE_WARM_SBERT', True),
}
