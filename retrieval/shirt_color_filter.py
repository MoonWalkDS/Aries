"""Match shirt-colour requirements to distinct people in indexed images."""
import re

from common import remove_accents


_QUERY_COLORS = {
    "xanh den": ("navy",), "xanh dam": ("navy",), "xanh nuoc bien": ("blue",),
    "xanh duong": ("blue",), "xanh lam": ("blue",), "xanh la cay": ("green",),
    "xanh la": ("green",), "xanh": ("blue", "navy", "green"),
    "trang kem": ("cream",), "trang tinh": ("white",), "trang": ("white", "cream"), "kem": ("cream",),
    "den": ("black",), "do": ("red",), "xam": ("gray",), "ghi": ("gray",),
    "vang": ("yellow",), "cam": ("orange",), "nau": ("brown",),
    "tim": ("purple",), "hong": ("pink",), "be": ("beige",),
}
_COLORS = "|".join(_QUERY_COLORS)
_SHIRT = re.compile(
    rf"\bao\s+(?:(?:len|so mi|thun|phong|khoac|caro|polo|tay dai|tay ngan|cotton)\s+)*"
    rf"(?:mau\s+)?(?P<color>{_COLORS})\b"
)
_MORE_COLOR = re.compile(rf"\s+(?:(?P<join>va|hoac|hay)\s+)?(?P<color>{_COLORS})\b")
_NEGATED_PREFIX = re.compile(r"\b(?:khong|chang|chua)(?:\s+\w+){0,4}\s*$")
_METADATA_COLOR = re.compile(
    r"\b(dark blue|navy|blue|green|white|cream|black|red|gray|grey|yellow|orange|brown|purple|pink|beige)\b"
)


def metadata_colors(value):
    aliases = {"grey": "gray", "dark blue": "navy"}
    return frozenset(aliases.get(color, color) for color in _METADATA_COLOR.findall(remove_accents(value or "")))


def _shirt_colors(text):
    for clause in re.split(r"[,;.!?]", remove_accents(text)):
        for match in _SHIRT.finditer(clause):
            if _NEGATED_PREFIX.search(clause[:match.start()]):
                continue
            required = [frozenset(_QUERY_COLORS[match["color"]])]
            end = match.end()
            while following := _MORE_COLOR.match(clause, end):
                color = frozenset(_QUERY_COLORS[following["color"]])
                if following["join"] in ("hoac", "hay"):
                    required[-1] |= color
                else:
                    required.append(color)
                end = following.end()
            return tuple(required)
    return ()


def color_requirements(parsed):
    requirements = [colors for person in parsed["people"] if (colors := _shirt_colors(person["text"]))]
    if (group := parsed.get("group")) and (colors := _shirt_colors(group["text"])):
        requirements.extend([colors] * group["n"])
    return requirements


def matches_colors(requirements, people):
    if len(requirements) > len(people):
        return False
    choices = [[i for i, colors in enumerate(people) if all(options & colors for options in requirements_i)]
               for requirements_i in requirements]
    assigned = {}

    def assign(requirement, seen):
        for person in choices[requirement]:
            if person in seen:
                continue
            seen.add(person)
            if person not in assigned or assign(assigned[person], seen):
                assigned[person] = requirement
                return True
        return False

    return all(assign(i, set()) for i in sorted(range(len(choices)), key=lambda i: len(choices[i])))
