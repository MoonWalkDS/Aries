"""Rebuild engine clauses from the original fragments classified by Qwen."""
import re

import requests

from ai_parser import openai_parser
from ai_parser.query_pipeline import LlamaServerParser
from common import find_names
from query_parser import detect_gender, parse_query, person_subject


class QueryParserError(RuntimeError):
    """Parser error retained for existing web handlers."""


_FRAGMENT_BREAK = re.compile(
    r"(?<=[,;:])\s+|\s+(?=(?:và|còn|va|con)\s+(?:người|nguoi|một\s+người|mot\s+nguoi|đàn ông|phụ nữ)\b)",
    re.IGNORECASE,
)


def _segment_ids(values, limit: int, *, allow_empty: bool = False) -> set[int]:
    if (not isinstance(values, list) or (not values and not allow_empty)
            or any(type(i) is not int or not 1 <= i <= limit for i in values)
            or len(set(values)) != len(values)):
        raise ValueError("Invalid source segment IDs")
    return set(values)


def _person_count(value) -> int:
    if type(value) is not int or not 0 <= value <= 20:
        raise ValueError("Invalid person count")
    return value


def parse_ai_query(query: str, known_names: list[str], *, use_openai: bool = False) -> dict:
    rule = parse_query(query, known_names, include_count_origin=True)
    explicit_count = None if rule.pop("count_from_opening_group") else rule["count"]
    if not rule["sentences"]:
        return rule

    fragments = [part for sentence in rule["sentences"] for part in _FRAGMENT_BREAK.split(sentence) if part]
    source = dict(enumerate(fragments, 1))
    try:
        result = openai_parser.parse(fragments) if use_openai else LlamaServerParser().parse(fragments)
    except openai_parser.OpenAIQueryError as exc:
        raise QueryParserError(str(exc)) from None
    except requests.RequestException:
        return {**rule, "parser_fallback": ["server"]}
    except (ValueError, LookupError, TypeError, AttributeError):
        return {**rule, "parser_fallback": ["response"]}

    parsed = dict(rule)
    fallback = []
    assigned: set[int] = set()
    try:
        people = []
        for person in result["people"]:
            ids = _segment_ids(person, len(source))
            if assigned & ids:
                raise ValueError("A fragment was assigned to multiple people")
            assigned.update(ids)
            description = " ".join(source[i] for i in sorted(ids))
            names = find_names(description, known_names)
            subject, _ = person_subject(description)
            people.append({"text": description, "gender": detect_gender(subject), "name": names[0] if names else None})
        group = result["group"]
        if group is not None:
            ids = _segment_ids(group["segments"], len(source))
            count = _person_count(group["n"])
            if not count or assigned & ids:
                raise ValueError("Invalid group")
            assigned.update(ids)
            group = {"text": " ".join(source[i] for i in sorted(ids)), "n": count}
        if ((rule["people"] and not people and group is None) or (rule["group"] and group is None)
                or (explicit_count == 0 and (people or group))):
            raise ValueError("SLM omitted or contradicted a person constraint")
        if explicit_count is not None and len(people) + (group["n"] if group else 0) > explicit_count:
            raise ValueError("SLM identified more people than the explicit total")
        parsed.update(people=people, group=group)
    except (ValueError, KeyError, TypeError):
        assigned.clear()
        fallback.append("people_group")

    try:
        scene_ids = _segment_ids(result["scene"], len(source), allow_empty=True)
        if not fallback:
            scene_ids.update(source.keys() - assigned)
        scene = [source[i] for i in sorted(scene_ids)]
        parsed["scene"] = list(dict.fromkeys(rule["scene"] + scene)) if fallback else scene
    except (ValueError, KeyError, TypeError):
        fallback.append("scene")

    slots = len(parsed["people"]) + (parsed["group"]["n"] if parsed["group"] else 0)
    if explicit_count is not None:
        parsed.update(count_min=explicit_count, count_max=explicit_count)
    else:
        parsed["count_min"] = max(rule["count_min"], slots)
        try:
            bounds = result["person_count_constraint"]
            minimum = max(_person_count(bounds["min_count"]), parsed["count_min"])
            maximum = bounds["max_count"]
            if maximum is not None and _person_count(maximum) < minimum:
                raise ValueError("Inconsistent person count bounds")
            parsed.update(count=maximum if minimum == maximum else None, count_min=minimum, count_max=maximum)
        except (ValueError, KeyError, TypeError):
            fallback.append("count")

    if fallback:
        parsed["parser_fallback"] = fallback
    return parsed
