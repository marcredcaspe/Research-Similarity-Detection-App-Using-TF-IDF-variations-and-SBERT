"""
Input sanitisation gate.

Runs before any text enters preprocessing. Its job is to neutralise markup and
control characters, normalise Unicode, and bound length -- and then to get out of
the way.

What changed and why
--------------------
The previous gate stripped SQL keywords from free text::

    r"(\\b(SELECT|INSERT|UPDATE|DELETE|DROP|UNION|ALTER|CREATE|EXEC)\\b)"
    r"(--|;|\\/\\*|\\*\\/)"

matched case-insensitively and substituted away. On academic prose that deletes
ordinary English:

    "The system will **create** a dashboard and **update** records."
    "Users **select** a course; the module **deletes** stale entries."

Both sentences lost their verbs, every semicolon in every abstract was removed,
and the student was shown a "Potential SQL injection pattern detected" warning
for writing normal English. Since the text is scored, never executed -- all
database access goes through the Django ORM with bound parameters -- the
stripping bought no security whatsoever while corrupting the exact input the
similarity scores are computed from. It was the single largest source of score
error in the system.

So keyword stripping is gone. Defence against SQL injection is the ORM's
parameterisation, which is where it belongs. What remains here is the
sanitisation that genuinely matters for text that will be stored and later
rendered in a browser: HTML and script removal, control-character stripping,
Unicode normalisation, and a length bound.

Reporting
---------
The report distinguishes two things the old gate conflated:

- ``threats_neutralized`` -- markup or script content was found and removed.
  This is a real security event.
- ``normalizations`` -- the text was tidied: whitespace collapsed, Unicode
  normalised, or length truncated. This is routine and is *not* a security event.

``is_safe`` now reflects only the first category. Previously, truncating a
10,001-character abstract set ``is_safe = False`` and reported benign length
handling as an attack.
"""

from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass, field

#: Elements whose entire contents must go, not just their tags -- leaving the
#: body of a <script> block behind would strip the tags and keep the payload.
_DANGEROUS_BLOCKS = re.compile(
    r'<\s*(script|style|iframe|object|embed|applet|svg|math)\b[^>]*>.*?'
    r'<\s*/\s*\1\s*>',
    re.IGNORECASE | re.DOTALL,
)

#: An unclosed dangerous element: drop from the opening tag to end of input.
_UNCLOSED_DANGEROUS = re.compile(
    r'<\s*(script|style|iframe|object|embed|applet)\b[^>]*>.*',
    re.IGNORECASE | re.DOTALL,
)

#: Any remaining HTML/XML tag. Contents are kept; only the markup is removed.
_ANY_TAG = re.compile(r'<[^>]*>')

#: Script-bearing URL schemes.
_SCRIPT_URI = re.compile(r'\b(?:javascript|vbscript|data)\s*:', re.IGNORECASE)

#: Inline event handlers such as ``onclick=`` or ``onerror=``.
_EVENT_HANDLER = re.compile(
    r'\bon[a-z]{3,}\s*=\s*(?:"[^"]*"|\'[^\']*\'|[^\s>]+)',
    re.IGNORECASE,
)

#: C0/C1 control characters, excluding tab, newline and carriage return.
_CONTROL_CHARS = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]')

#: Zero-width and bidirectional formatting characters. These are invisible and
#: can be used to hide or reorder text, so they are removed rather than kept.
_INVISIBLE = re.compile(r'[​-‏‪-‮⁠-⁤﻿]')

_WHITESPACE = re.compile(r'\s+')


@dataclass
class SanitizationReport:
    """The outcome of sanitising one field."""

    clean_text: str
    original_length: int
    clean_length: int
    threats_neutralized: list[str] = field(default_factory=list)
    normalizations: list[str] = field(default_factory=list)

    @property
    def is_safe(self) -> bool:
        """
        True when no threat was found.

        Deliberately independent of :attr:`normalizations`: collapsing
        whitespace or truncating an over-long abstract is housekeeping, not an
        attack, and must not be reported to a student as one.
        """
        return not self.threats_neutralized

    @property
    def was_modified(self) -> bool:
        return bool(self.threats_neutralized or self.normalizations)

    def as_dict(self) -> dict:
        return {
            'clean_text': self.clean_text,
            'is_safe': self.is_safe,
            'was_modified': self.was_modified,
            'original_length': self.original_length,
            'clean_length': self.clean_length,
            'threats_neutralized': list(self.threats_neutralized),
            'normalizations': list(self.normalizations),
            # Retained so existing API consumers keep working; it is the union
            # of the two categories above.
            'warnings': list(self.threats_neutralized) + list(self.normalizations),
        }


class InputSanitizer:
    """
    Stateless multi-stage sanitiser.

    Holds no mutable state, so a single shared instance is safe across threads.
    """

    DEFAULT_MAX_LENGTH = 10_000

    def sanitize(self, text: str | None, max_length: int | None = None) -> SanitizationReport:
        """
        Sanitise one field of input.

        Args:
            text: Raw user input. ``None`` and blank are handled.
            max_length: Character cap. Defaults to :attr:`DEFAULT_MAX_LENGTH`;
                callers pass ``SIMILARITY_ENGINE['MAX_INPUT_CHARS']`` so the
                engine has one authoritative limit rather than the three
                mutually inconsistent ones the old code had.

        Returns:
            A :class:`SanitizationReport`.
        """
        limit = max_length or self.DEFAULT_MAX_LENGTH
        original = text or ''
        original_length = len(original)

        if not original.strip():
            return SanitizationReport(
                clean_text='',
                original_length=original_length,
                clean_length=0,
            )

        threats: list[str] = []
        normalizations: list[str] = []
        working = original

        # ── Stage 1: neutralise markup and script content ──────────────
        # Entity-decode first, so an encoded payload such as
        # &lt;script&gt; is caught by the tag patterns below rather than
        # surviving as literal text and being decoded later downstream.
        decoded = html.unescape(working)
        if decoded != working:
            normalizations.append('HTML entities decoded')
            working = decoded

        working, removed = _sub_and_report(_DANGEROUS_BLOCKS, ' ', working)
        if removed:
            threats.append('Embedded script or style block removed')

        working, removed = _sub_and_report(_UNCLOSED_DANGEROUS, ' ', working)
        if removed:
            threats.append('Unterminated script or embed element removed')

        working, removed = _sub_and_report(_EVENT_HANDLER, ' ', working)
        if removed:
            threats.append('Inline event handler attribute removed')

        working, removed = _sub_and_report(_SCRIPT_URI, ' ', working)
        if removed:
            threats.append('Script-bearing URI scheme removed')

        working, removed = _sub_and_report(_ANY_TAG, ' ', working)
        if removed:
            normalizations.append('HTML tags stripped')

        # A second unescape pass: stripping tags can reveal entities that were
        # previously inside an attribute value.
        working = html.unescape(working)

        # ── Stage 2: Unicode normalisation ─────────────────────────────
        # NFKC folds compatibility forms, so full-width and styled characters
        # cannot be used to smuggle a variant spelling past tokenisation.
        normalized = unicodedata.normalize('NFKC', working)
        if normalized != working:
            normalizations.append('Unicode normalised to NFKC')
            working = normalized

        working, removed = _sub_and_report(_INVISIBLE, '', working)
        if removed:
            threats.append('Zero-width or bidirectional control characters removed')

        working, removed = _sub_and_report(_CONTROL_CHARS, ' ', working)
        if removed:
            normalizations.append('Control characters removed')

        # ── Stage 3: whitespace ────────────────────────────────────────
        collapsed = _WHITESPACE.sub(' ', working).strip()
        if collapsed != working.strip():
            normalizations.append('Whitespace collapsed')
        working = collapsed

        # ── Stage 4: length bound ──────────────────────────────────────
        # Truncate on a word boundary where possible, so the final token of the
        # analysed text is a real word rather than a fragment that would become
        # a spurious vocabulary entry.
        if len(working) > limit:
            cut = working[:limit]
            boundary = cut.rfind(' ')
            if boundary > limit * 0.9:
                cut = cut[:boundary]
            working = cut.rstrip()
            normalizations.append(
                f'Input truncated to {limit} characters'
            )

        return SanitizationReport(
            clean_text=working,
            original_length=original_length,
            clean_length=len(working),
            threats_neutralized=threats,
            normalizations=normalizations,
        )


def _sub_and_report(pattern: re.Pattern, replacement: str, text: str) -> tuple[str, bool]:
    """Substitute, reporting whether anything actually matched."""
    result, count = pattern.subn(replacement, text)
    return result, count > 0


#: Shared stateless instance.
sanitizer = InputSanitizer()
