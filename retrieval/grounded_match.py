"""Bounded Vietnamese/English relation patterns and instance-level graph evidence."""
from __future__ import annotations

import re
from dataclasses import dataclass

from common import remove_accents


@dataclass(frozen=True)
class Node:
    label: str
    color: str = ""
    gender: str = ""


@dataclass(frozen=True)
class Request:
    subject: Node
    predicate: str = "present"
    object: Node | None = None
    # A requested location belongs to this particular object instance.
    location: Node | None = None


NOUNS = {
    "cutting board": r"thot|cutting board|chopping board",
    "towel": r"khan(?: lau(?: tay| bep)?| tay| bep)?|(?:hand |dish |tea |kitchen )?towel|dishcloth",
    "faucet": r"voi(?: nuoc| rua(?: bat| chen)?)?|faucet|tap",
    "sink": r"bon(?: rua(?: bat| chen| dia| tay)?)?|chau rua(?: bat| chen)?|(?:kitchen )?sink",
    "kitchen island": r"(?:mat )?(?:ban )?dao bep|(?:kitchen )?island",
    "knife": r"dao|knife", "cup": r"coc|ly|cup|mug", "bowl": r"bat|chen|to|bowl",
    "plate": r"dia|plate", "pan": r"chao|frying pan|pan", "pot": r"noi|pot",
    "stove": r"bep nau|bep lo|stove|stovetop",
    "chair": r"lung ghe|ghe|(?:back of (?:a |the )?)?chair",
    "table": r"ban an|dining table|table", "counter": r"quay bep|mat ban bep|(?:kitchen )?(?:counter|countertop)",
    "apron": r"tap de|apron", "cloth": r"vai|cloth", "jacket": r"ao khoac|jacket",
    "phone": r"dien thoai(?: di dong)?|(?:mobile |cell )?phone|smartphone",
    "laptop": r"may tinh xach tay|laptop", "bottle": r"chai(?: nuoc)?|(?:water )?bottle",
    "glass": r"ly thuy tinh|glass", "spoon": r"muong|thia|spoon", "fork": r"nia|dia an|fork",
    "spatula": r"xeng nau an|phoi det|spatula", "ladle": r"muoi muc canh|va muc canh|ladle",
    "kettle": r"am dun nuoc|am nuoc|kettle", "lid": r"nap(?: noi| chao)?|lid",
    "tray": r"khay|tray", "can": r"lon(?: nuoc)?|can", "carton": r"hop giay|carton",
    "food container": r"hop dung (?:thuc an|do an)|food container",
    "bag": r"tui(?: xach)?|bag", "box": r"hop|box", "packet": r"goi|packet",
    "fruit": r"trai cay|hoa qua|fruit", "bread": r"banh mi|bread",
    "sponge": r"mieng rua (?:bat|chen)|sponge", "book": r"sach|book",
    "backpack": r"ba lo|balo|backpack", "paper": r"giay|paper",
}
SUPPORTS = ("kitchen island", "faucet", "chair", "counter", "table", "stove", "sink")
FABRICS = ("towel", "cloth", "apron", "jacket")
COLORS = {"orange": "cam|orange", "red": "do|red", "blue": "xanh duong|xanh lam|blue",
          "green": "xanh la|green", "yellow": "vang|yellow", "white": "trang|white",
          "black": "den|black", "brown": "nau|brown", "gray": "xam|ghi|grey|gray"}
COLOR = "|".join(COLORS.values())
CLASSIFIER = r"(?:(?:mot|chiec|cai|tam|mieng|con|o|quyen|to|a|an|the)\s+)*"
PERSON = r"\b(dan ong|chang trai|nam gioi|nguoi nam|phu nu|co gai|nguoi nu|man|male|woman|female|nguoi|person)\b"
ACTIONS = {
    "holds": r"(?:cam(?: tren tay)?|nam giu|holding|holds|carrying)",
    "wash_hands_at": r"(?:rua (?:hai |doi )?tay|wash(?:es|ing)? (?:his |her |their )?hands)\s+(?:(?:tai|o|trong|ben|bang|at|in|using|the)\s+)*",
    "wash_dishes_at": r"(?:rua (?:bat|chen|dia)|wash(?:es|ing)? dishes)\s+(?:(?:tai|o|trong|at|in|the)\s+)*",
}


def _noun(label: str) -> str:
    return rf"(?:{NOUNS[label]})"


def _canonical_color(word: str | None) -> str:
    return next((c for c, variants in COLORS.items() if word and re.fullmatch(variants, word)), "")


def _colored_noun(label: str) -> str:
    return rf"(?:(?P<before>{COLOR})\s+)?{_noun(label)}(?:\s+(?:mau\s+)?(?P<after>{COLOR}))?\b"


def _named_noun(labels: tuple[str, ...], name: str) -> str:
    return rf"(?P<{name}>{'|'.join(_noun(label) for label in labels)})\b"


def _label(word: str, choices: tuple[str, ...]) -> str:
    return next(label for label in choices if re.fullmatch(NOUNS[label], word))


ALL_NOUNS = tuple(NOUNS)
SCENE_PREFIX = re.compile(r"^(?:(?:trong (?:can )?(?:anh|bep)|(?:anh|can) bep|bep|there)\s+)?"
                          r"(?:(?:co|xuat hien|nhin thay|is|are)\s+)?")
ITEM = rf"{CLASSIFIER}(?:(?P<before>{COLOR})\s+)?{_named_noun(ALL_NOUNS, 'item')}(?:\s+(?:mau\s+)?(?P<after>{COLOR}))?"
ON_SURFACE = rf"(?:tren|on)\s+{CLASSIFIER}{_named_noun(SUPPORTS, 'surface')}"
ITEM_ON_SURFACE = re.compile(rf"{ITEM}\s+(?:(?:nam|dat|duoc dat|located|is|rests)\s+)?{ON_SURFACE}")
SURFACE_WITH_ITEM = re.compile(rf"{ON_SURFACE}\s+(?:co|la|is|lies|sits)\s+{ITEM}")
BARE_ITEM = re.compile(ITEM)


def _scene_request(phrase: str) -> Request | None:
    phrase = SCENE_PREFIX.sub("", phrase.strip(), count=1)
    phrase = re.sub(r"\s+(?:o |ben )?trong (?:can bep|bep|anh|hinh|khung hinh)$", "", phrase)
    for pattern in (ITEM_ON_SURFACE, SURFACE_WITH_ITEM, BARE_ITEM):
        match = pattern.fullmatch(phrase)
        if match:
            item = Node(_label(match["item"], ALL_NOUNS), _canonical_color(match["after"] or match["before"]))
            if pattern is BARE_ITEM:
                return Request(item)
            return Request(item, "located_on", Node(_label(match["surface"], SUPPORTS)))
    return None


def _person(prefix: str) -> Node:
    mentions = list(re.finditer(PERSON, prefix))
    subject = mentions[-1][1] if mentions else ""
    gender = {"dan ong": "male", "chang trai": "male", "nam gioi": "male", "nguoi nam": "male",
              "man": "male", "male": "male", "woman": "female", "female": "female",
              "phu nu": "female", "co gai": "female", "nguoi nu": "female"}.get(subject, "")
    return Node("person", gender=gender)


def graph_requests(text: str) -> list[Request]:
    """Recognize affirmative relation phrases. Unsupported text uses existing search channels."""
    requests = []
    for clause in re.split(r"[.!?;]|(?:,|\bva\b)\s*(?=co\b)", remove_accents(text)):
        if re.search(r"\b(khong|chang|chua|not|never|without|no)\b", clause):
            continue
        start = len(requests)
        for predicate, verb in ACTIONS.items():
            for action in re.finditer(rf"\b{verb}\b", clause):
                tail = clause[action.end():].lstrip()
                labels = NOUNS if predicate == "holds" else ("sink",)
                for label in labels:
                    obj = re.match(CLASSIFIER + _colored_noun(label), tail)
                    if obj:
                        color = _canonical_color(obj["after"] or obj["before"])
                        place = None
                        location = re.match(rf"\s+(?:(?:nam|duoc dat|duoc lap|located|mounted)\s+)?"
                                            rf"(?:o|tai|tren|cua|on|in)\s+{CLASSIFIER}{_named_noun(SUPPORTS, 'place')}",
                                            tail[obj.end():])
                        if location:
                            place = Node(_label(location["place"], SUPPORTS))
                        requests.append(Request(_person(clause[:action.start()]), predicate, Node(label, color), place))
                        break

        drape = (r"(?:duoc |dang |is |was )?(?:vat|treo|phu|draped|hanging|hung)"
                 r"(?:\s+(?:ngang|len|tren|qua|o|vao|tai|over|on|across|from|the))*")
        fabric = rf"(?:(?P<before>{COLOR})\s+)?{_named_noun(FABRICS, 'fabric')}(?:\s+(?:mau\s+)?(?P<after>{COLOR}))?"
        support = _named_noun(SUPPORTS, "support")
        for pattern in (rf"\b{fabric}\s+{drape}\s+{CLASSIFIER}{support}",
                        rf"\b(?:tren|over|on)\s+{CLASSIFIER}{support}\s+(?:co\s+)?{drape}\s+{CLASSIFIER}{fabric}"):
            for match in re.finditer(pattern, clause):
                color = _canonical_color(match["after"] or match["before"])
                requests.append(Request(Node(_label(match["fabric"], FABRICS), color), "draped_over",
                                        Node(_label(match["support"], SUPPORTS))))
        if len(requests) == start:
            phrases = re.split(r"\s+(?:va|and)\s+|,", clause)
            scene = [request for phrase in phrases if (request := _scene_request(phrase))]
            surfaces = {r.object for r in scene if r.predicate == "located_on"}
            for request in scene:
                if request.predicate == "present" and surfaces:
                    # A list sharing one surface ("trên đảo có dao và thớt") needs an edge per item.
                    if len(surfaces) == 1 and len(scene) == len(phrases):
                        requests.append(Request(request.subject, "located_on", next(iter(surfaces))))
                else:
                    requests.append(request)
    return list(dict.fromkeys(requests))
