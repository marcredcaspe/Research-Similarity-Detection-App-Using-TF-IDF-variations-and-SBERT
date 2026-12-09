#!/usr/bin/env python
"""Django command-line entry point."""

import os
import sys


def main():
    # Force UTF-8 on stdout/stderr. The Windows console defaults to cp1252,
    # which cannot encode the mathematical notation the engine prints -- the
    # prime in "max f(t',d)" or a multiplication sign would raise
    # UnicodeEncodeError mid-command and abort an otherwise successful run.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='replace')

    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'config.settings')
    try:
        from django.core.management import execute_from_command_line
    except ImportError as exc:
        raise ImportError(
            "Could not import Django. Is it installed and is your virtual "
            "environment active?"
        ) from exc
    execute_from_command_line(sys.argv)


if __name__ == '__main__':
    main()
