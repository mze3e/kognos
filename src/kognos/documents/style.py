"""A small set of CSS that cannot hide text. Everything else is refused.

This is not a browser. It does not compute what a page shows. It accepts
declarations that leave text readable wherever they apply, so a selector or
an inheritance rule never has to be evaluated, and refuses the rest.
"""
from __future__ import annotations

import re

from .errors import DocumentError

_NAMED = {
    "black": (0, 0, 0), "navy": (0, 0, 128), "maroon": (128, 0, 0), "green": (0, 128, 0),
    "purple": (128, 0, 128), "darkblue": (0, 0, 139), "darkred": (139, 0, 0), "darkgreen": (0, 100, 0),
    "blue": (0, 0, 255), "dimgray": (105, 105, 105), "dimgrey": (105, 105, 105),
    "white": (255, 255, 255), "whitesmoke": (245, 245, 245), "ivory": (255, 255, 240),
    "lightyellow": (255, 255, 224), "snow": (255, 250, 250), "azure": (240, 255, 255),
}
_KEYWORDS = {
    "display": "block inline inline-block list-item table table-row table-cell table-caption "
               "table-row-group table-header-group table-footer-group",
    "visibility": "visible",
    "overflow": "visible auto", "overflow-x": "visible auto", "overflow-y": "visible auto",
    "position": "static",
    "float": "left right none", "clear": "left right both none",
    "text-align": "left right center justify start end",
    "text-transform": "none uppercase lowercase capitalize",
    "font-style": "normal italic oblique", "font-variant": "normal small-caps",
    "white-space": "normal nowrap pre pre-wrap pre-line",
    "vertical-align": "baseline top middle bottom sub super text-top text-bottom",
    "border-collapse": "collapse separate", "table-layout": "auto fixed",
    "box-sizing": "border-box content-box", "list-style-type": "disc circle square decimal none",
    "word-wrap": "normal break-word", "overflow-wrap": "normal break-word anywhere",
    "word-break": "normal break-word break-all keep-all", "direction": "ltr rtl",
    "break-before": "auto page avoid", "break-after": "auto page avoid", "break-inside": "auto avoid",
    "page-break-before": "auto always avoid", "page-break-after": "auto always avoid",
    "page-break-inside": "auto avoid",
}
_KEYWORDS = {name: frozenset(values.split()) for name, values in _KEYWORDS.items()}
_FONT_SIZES = frozenset("medium large x-large xx-large larger".split())
_SPACING = re.compile(r"(?:margin|padding)(?:-(?:top|right|bottom|left))?|text-indent|border-spacing")
_BORDER = re.compile(r"border(?:-(?:top|right|bottom|left))?(?:-(?:width|style|color))?|border-radius")
_LENGTH = re.compile(r"(\d{1,4}(?:\.\d{1,6})?|\.\d{1,6})(px|pt|em|rem|ex|ch|mm|cm|in|pc|%)?")
#: The most a length may move or indent text, by unit.
_LIMITS = {"": 0, "px": 200, "pt": 150, "em": 12, "rem": 12, "ex": 24, "ch": 24,
           "mm": 50, "cm": 5, "in": 2, "pc": 12, "%": 50}
#: Each declaration is checked on its own, with no selector or cascade
#: resolution, so a ``rem`` value cannot be resolved against the real root
#: font size. The floor assumes the worst case the module itself allows for
#: a root, 8px, so a passing ``rem`` value can never resolve below 8px.
_SMALLEST_FONT = {"px": 8, "pt": 6, "rem": 1, "em": 1, "%": 100}


def _refuse(what: str) -> DocumentError:
    return DocumentError(f"Cannot certify visible offsets for hidden HTML: unsupported style {what[:60]!r}")


def _luminance(value: str) -> float | None:
    rgb = _NAMED.get(value)
    if match := re.fullmatch(r"#([0-9a-f]{3}|[0-9a-f]{6})", value):
        digits = match[1] if len(match[1]) == 6 else "".join(c * 2 for c in match[1])
        rgb = tuple(int(digits[i:i + 2], 16) for i in (0, 2, 4))
    elif match := re.fullmatch(r"rgb\( ?(\d{1,3}) ?, ?(\d{1,3}) ?, ?(\d{1,3}) ?\)", value):
        rgb = tuple(int(part) for part in match.groups())
        if max(rgb) > 255:
            return None
    if rgb is None:
        return None
    parts = [c / 255 for c in rgb]
    red, green, blue = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in parts)
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def readable_text_color(value: str) -> bool:
    """Dark enough to read on every background :func:`light_background` accepts."""
    luminance = _luminance(value)
    return luminance is not None and luminance <= 0.2


def light_background(value: str) -> bool:
    luminance = _luminance(value)
    return value in {"none", "transparent"} or luminance is not None and luminance >= 0.7


def _lengths(value: str, *, positive: bool = False) -> bool:
    parts = value.split()
    for part in parts:
        match = _LENGTH.fullmatch(part)
        if part == "auto":
            continue
        if match is None or not positive and float(match[1]) > _LIMITS[match[2] or ""]:
            return False
        if positive and (not match[2] or float(match[1]) < 1):
            return False
    return 1 <= len(parts) <= 4


def _allowed(name: str, value: str) -> bool:
    if name in _KEYWORDS:
        return value in _KEYWORDS[name]
    if name == "opacity":
        return re.fullmatch(r"1(?:\.0+)?", value) is not None
    if name == "color":
        return value == "inherit" or readable_text_color(value)
    if name in {"background", "background-color"}:
        return light_background(value)
    if name == "font-size":
        match = _LENGTH.fullmatch(value)
        return value in _FONT_SIZES or bool(
            match and match[2] in _SMALLEST_FONT and _SMALLEST_FONT[match[2]] <= float(match[1]) <= 400)
    if name == "font-weight":
        return re.fullmatch(r"normal|bold|bolder|lighter|[1-9]00", value) is not None
    if name == "font-family":
        return re.fullmatch(r"[\w ,'\"-]+", value) is not None
    if name == "line-height":
        match = _LENGTH.fullmatch(value)
        smallest = {None: 1, "em": 1, "rem": 1, "%": 100, "px": 8, "pt": 6}
        return value == "normal" or bool(
            match and match[2] in smallest and smallest[match[2]] <= float(match[1]) <= 400)
    if name in {"text-decoration", "text-decoration-line"}:
        return value in {"none", "underline", "line-through"}
    if name in {"width", "height", "max-width", "min-width", "min-height"}:
        return value == "none" or _lengths(value, positive=True)
    if name in {"orphans", "widows"}:
        return re.fullmatch(r"\d{1,2}", value) is not None
    if _SPACING.fullmatch(name):
        return _lengths(value)
    if _BORDER.fullmatch(name):
        return re.fullmatch(r"[\w #.,()%-]+", value) is not None
    return False


def _without_comments(text: str) -> str:
    parts = []
    while True:
        before, opened, rest = text.partition("/*")
        parts.append(before)
        if not opened:
            return " ".join(parts)
        _, closed, text = rest.partition("*/")
        if not closed:
            raise _refuse("/*")


def check_declarations(text: str) -> None:
    """Refuse any declaration that is not known to keep text readable."""
    text = _without_comments(text)
    if re.search(r"[\\{}<>@]|--|\*/", text):
        raise _refuse(text.strip())
    for declaration in text.split(";"):
        if not declaration.strip():
            continue
        name, colon, value = declaration.partition(":")
        name = name.strip().lower()
        value = " ".join(value.split()).lower()
        value = re.sub(r" ?! ?important$", "", value)
        if not colon or not _allowed(name, value):
            raise _refuse(declaration.strip())


def check_stylesheet(text: str) -> None:
    """Check every rule, whichever elements its selector matches."""
    if "\\" in text or "<" in text:
        raise _refuse(text.strip())
    rest = _without_comments(text).strip()
    media = re.compile(r"@media\b[^{};@]*\{((?:[^{}]*\{[^{}]*\})*[^{}]*)\}")
    rule = re.compile(r"[^{};@]+\{([^{}]*)\}")
    while rest:
        if match := media.match(rest):
            check_stylesheet(match[1])
        elif match := rule.match(rest):
            check_declarations(match[1])
        else:
            raise _refuse(rest)
        rest = rest[match.end():].lstrip()


__all__ = ["check_declarations", "check_stylesheet", "light_background", "readable_text_color"]
