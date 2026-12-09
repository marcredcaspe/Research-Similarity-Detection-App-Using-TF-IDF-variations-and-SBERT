"""Engine app configuration."""

import logging
import os
import sys
import threading

from django.apps import AppConfig

logger = logging.getLogger(__name__)

#: Management commands that must not pay for a model load. Migrations, tests
#: and shells have no use for SBERT, and warming it would add half a minute of
#: background work to every one of them.
SKIP_WARMUP_COMMANDS = frozenset({
    'migrate', 'makemigrations', 'showmigrations', 'sqlmigrate', 'test',
    'collectstatic', 'shell', 'dbshell', 'createsuperuser', 'check',
    'compilemessages', 'makemessages', 'flush', 'dumpdata', 'loaddata',
})


class EngineConfig(AppConfig):
    """
    Registers the engine as an app so its system checks are discovered.

    The engine was previously a bare package, so ``engine.config``'s
    ``@register()`` check never ran -- Django only imports checks from installed
    apps. A misconfigured variant name therefore stayed silent until a request
    hit it.
    """

    default_auto_field = 'django.db.models.BigAutoField'
    name = 'engine'
    verbose_name = 'Similarity Engine'

    def ready(self):
        # Importing the module executes its @register() decorator.
        from . import config  # noqa: F401, PLC0415

        self._warm_sbert_in_background()

    # ── Startup warm-up ────────────────────────────────────────────────

    def _warm_sbert_in_background(self):
        """
        Load the SBERT model on a background thread at startup.

        Importing sentence-transformers pulls in torch and transformers, and
        together with the model load that costs roughly forty seconds on a cold
        process. Left lazy, the first person to run a comparison pays all of it
        while staring at a spinner.

        Doing it here, off the request path, means the cost is absorbed while
        the server is starting and nobody is waiting. The thread is a daemon, so
        it never holds shutdown open, and any failure is logged and ignored --
        an unavailable model degrades to lexical-only scoring, which is already
        handled everywhere it matters.
        """
        if not self._should_warm():
            return

        def warm():
            try:
                from .sbert_engine import get_sbert_engine  # noqa: PLC0415

                result = get_sbert_engine().warm_up()
                if result.get('loaded'):
                    logger.info(
                        'SBERT model %s is loaded and ready.',
                        result.get('model_name'),
                    )
                else:
                    logger.info(
                        'SBERT is unavailable; scoring will be lexical only. %s',
                        result.get('reason') or '',
                    )
            except Exception:
                logger.exception('Background SBERT warm-up failed')

        threading.Thread(
            target=warm, name='sbert-warmup', daemon=True,
        ).start()

    @staticmethod
    def _should_warm() -> bool:
        """Whether this process is one that will actually serve comparisons."""
        from django.conf import settings  # noqa: PLC0415

        if not (getattr(settings, 'SIMILARITY_ENGINE', None) or {}).get(
            'WARM_SBERT_ON_START', True
        ):
            return False

        command = sys.argv[1] if len(sys.argv) > 1 else ''
        if command in SKIP_WARMUP_COMMANDS:
            return False

        # runserver's autoreloader starts two processes; only the child actually
        # serves requests, so warming the parent would load the model twice.
        if command == 'runserver' and os.environ.get('RUN_MAIN') != 'true':
            return False

        return True
