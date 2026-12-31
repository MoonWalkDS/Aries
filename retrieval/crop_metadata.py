"""Score object and clothing cues against indexed scene metadata."""

import json
import re
from pathlib import Path

import numpy as np

from common import remove_accents
from grounded_match import COLORS, NOUNS, graph_requests
from shirt_color_filter import matches_colors, metadata_colors


ZONES = {
    "sink": r"bon rua|chau rua|sink", "island": r"dao bep|kitchen island",
    "stove": r"bep nau|bep lo|stove", "fridge": r"tu lanh|refrigerator|fridge",
    "counter_left": r"mat ban bep ben trai|mat ban bep|quay bep|ban bep|counter",
    "coffee_corner": r"quay ca phe|ban pha ca phe|quay pha ca phe|coffee (?:corner|station)",
}
ZONE_LABELS = {"sink":"sink","kitchen island":"island","stove":"stove","counter":"counter_left","faucet":"sink"}
OBJECTS = {**NOUNS, "pineapple": r"qua dua|trai dua|pineapples?", "pot": r"noi|cooking pot|pot",
           "towel": r"khan(?: lau(?: tay| bep)?| tay| bep)?|(?:tea |dish |hand )?towel",
           "cup": r"coc|ly|cup|mug|cups", "fridge": ZONES["fridge"]}
OBJECT_RE = {k: re.compile(rf"(?<!\w)(?:{v})(?!\w)") for k,v in OBJECTS.items()}
ZONE_RE = re.compile(r"(?<!\w)(?:" + "|".join(f"(?P<{k}>{v})" for k,v in ZONES.items()) + r")(?!\w)")
CLOTHES = re.compile(r"\bao\b[^,.;]{0,26}?\b(" + "|".join(COLORS.values()) + r")\b")
PEOPLE_WORDS = re.compile(r"\b(nguoi|nam|nu|dan ong|phu nu|thay|co gai)\b")


def object_labels(text):
    return {k for k,pattern in OBJECT_RE.items() if pattern.search(text)}


def clean(text):
    return remove_accents(text or "")


def indexed_metadata(record):
    local = {zone: set() for zone in ZONES}
    for item in record.get("trang_thai_vung", []):
        zone = item.get("vung_ma")
        if zone in local:
            state = clean(item.get("trang_thai")) + " " + clean(item.get("trang_thai_en"))
            if not re.search(r"\b(khong co|no|without)\b",state):
                local[zone].update(object_labels(state))
    for item in record.get("do_vat_theo_vung", []):
        if zone := ZONE_RE.search(clean(item.get("vung"))):
            for label in item.get("do_vat", []):
                local[zone.lastgroup].update(object_labels(clean(label)))
    persons = []
    for person in record.get("nguoi", []):
        zone = person.get("vung")
        color = clean((person.get("ngoai_hinh") or {}).get("top_color"))
        colors = {k for k,v in COLORS.items() if re.search(rf"\b(?:{v})\b",color)}
        persons.append((zone, colors))
    return local, persons


def query_constraints(parsed):
    item_zones = set()
    person_zones = set()
    for sentence in parsed["sentences"]:
        text = clean(sentence)
        for req in graph_requests(sentence):
            if req.predicate in {"located_on","draped_over"} and req.object and req.object.label in ZONE_LABELS:
                item_zones.add((ZONE_LABELS[req.object.label], req.subject.label))
        for match in ZONE_RE.finditer(text):
            after = text[match.end():]
            follows = re.match(r"\s+(?:co|bay|dat|de)\s+([^;.!?]+)",after)
            if follows:
                tail = re.split(r",\s*(?:phia|ben|gan|canh|o|vung)|\b(?:trong khi|phia sau)\b",follows[1],maxsplit=1)[0]
                other_zone = ZONE_RE.search(tail)
                if other_zone:
                    tail = tail[:other_zone.start()]
                item_zones.update((match.lastgroup, tag) for tag in object_labels(tail) if tag != match.lastgroup)
        for clause in re.split(r"[,;]|\b(?:phia sau|ben canh) la\b",text):
            color = CLOTHES.search(clause)
            zone = ZONE_RE.search(clause)
            # Colour and region must be in the same person clause.
            if color and zone and PEOPLE_WORDS.search(clause) and color.start() < zone.start():
                canonical = next(k for k,v in COLORS.items() if re.fullmatch(v,color[1]))
                person_zones.add((zone.lastgroup, canonical))
    return sorted(item_zones), sorted(person_zones)



class MetadataConstraints:
    def __init__(self, path):
        records = json.loads(Path(path).read_text(encoding="utf-8"))
        self.images = {Path(image).stem: indexed_metadata(row) for image, row in records.items()}
        self.shirt_colors = {}
        label_catalog = {}
        for image, row in records.items():
            colors = []
            for person in row.get("nguoi", []):
                shirt = metadata_colors((person.get("ngoai_hinh") or {}).get("top_color"))
                colors.append(shirt)
                if label := person.get("ten"):
                    label_catalog.setdefault(label, set()).update(shirt)
            self.shirt_colors[Path(image).stem] = colors
        self.label_catalog = {label: sorted(colors) for label, colors in sorted(label_catalog.items())}

    def color_compatible_ids(self, requirements):
        return {image for image, colors in self.shirt_colors.items() if matches_colors(requirements, colors)}

    def score(self, parsed, image_ids):
        objects, persons = query_constraints(parsed)
        return self._score(objects, persons, image_ids)

    def score_rewrite(self, parsed, image_ids):
        cues = parsed.get("metadata_query", {})
        objects = {(item["zone"], item["object"]) for item in cues.get("object_zones", [])}
        persons = {(item["zone"], item["color"]) for item in cues.get("person_zones", [])}
        return self._score(objects, persons, image_ids)

    def _score(self, objects, persons, image_ids):
        total = len(objects) + len(persons)
        scores = np.zeros(len(image_ids), dtype=np.float64)
        if not total:
            return scores
        for i, image in enumerate(image_ids):
            zones, people = self.images.get(image, ({}, []))
            matches = sum(tag in zones.get(zone, ()) for zone, tag in objects)
            matches += sum(any(region == zone and color in colors for region, colors in people)
                           for zone, color in persons)
            scores[i] = matches / total
        return scores
