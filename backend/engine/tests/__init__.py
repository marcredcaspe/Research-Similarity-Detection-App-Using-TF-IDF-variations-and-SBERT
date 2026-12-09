"""
Engine test suite.

This file is load-bearing. Without it ``engine/tests/`` is a namespace package
rather than a regular one, and unittest's discovery walks straight past it -- so
``manage.py test`` silently ran only the app-level ``tests.py`` modules and
reported success while every engine test sat unexecuted.
"""
