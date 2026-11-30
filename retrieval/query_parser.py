"""Tách đề tiếng Việt thành cấu trúc mà engine dùng: số người, tên, cụm-người, cụm-nhóm, cụm-cảnh.

Chỉ dùng luật, không gọi LLM lúc truy vấn: câu mở đầu bằng chủ ngữ người ("một người đàn ông", "người kia",
"thầy Linh") mở một cụm-người; câu đại từ ("anh ấy…") hoặc tả tiếp đồ mặc ("áo len có…") gộp vào cụm trước;
"những người khác…" là cụm-nhóm; còn lại là cảnh. Các mẫu regex chạy trên chữ đã bỏ dấu.
"""
from __future__ import annotations

import re
import unicodedata

from common import find_names, remove_accents, split_sentences

_NUMBER_WORDS = {"mot": 1, "hai": 2, "ba": 3, "bon": 4, "nam": 5, "sau": 6, "bay": 7, "tam": 8, "chin": 9, "muoi": 10}
_NUMBER = rf"(\d+|{'|'.join(_NUMBER_WORDS)})"
_PERSON_NOUN = r"(?:nguoi|dan ong|phu nu|dan ba|chang trai|co gai|con trai|con gai|ong|anh|chi|thay|nam|nu)"
_PLURAL_SUBJECT = re.compile(rf"^(?:(?:co|chi co)\s+)?{_NUMBER}\s+{_PERSON_NOUN}\b")          # "hai người đàn ông…"
_SINGLE_SUBJECT = re.compile(rf"^(?:(?:co|chi co)\s+)?(?:mot\s+)?(?:nguoi (?:kia|con lai|thu \w+|khac nua)\b|{_PERSON_NOUN}\b)")
_CONTINUES_PREVIOUS = re.compile(r"^(?:anh|co|ong|ba|chi|cau)\s+(?:ay|ta)\b|^(?:nguoi nay|nguoi do|ao|quan|phan|toc|mu|non|kinh|giay|tay|ho)\b")
_OTHER_PEOPLE = re.compile(r"^(?:nhung|cac|moi)?\s*nguoi\s+(?:khac|con lai|xung quanh)\b|^moi nguoi\b")
_LOCATION_PREFIX = re.compile(
    rf"^(?:phia|o|ben|gan|canh|tren|trong|sau|truoc)\b[^,]{{0,40}}?\b"
    rf"(?:co\s+(?={_NUMBER}\s+nguoi\b)|la\s+(?=(?:{_NUMBER}\s+)?(?:nguoi|dan ong|phu nu)\b))"
)
_ARCHIVE_LOCATION_PREFIX = re.compile(
    rf"^(?:phia|o|ben|gan|canh|tren|trong|sau|truoc)\b[^,]{{0,40}}?\bco\s+(?={_NUMBER}\s+nguoi\b)"
)
_ONLY_ONE_PERSON = re.compile(r"^chi (?:co )?mot (?:nguoi\b|minh\b)")
_LEGACY_ONLY_ONE_PERSON = re.compile(r"^chi (?:co )?mot nguoi\b")
_NOBODY_ELSE = re.compile(r"^(?:trong bep )?khong (?:co )?(?:ai|nguoi nao) khac\b")
_COUNT_IN_SENTENCE = re.compile(rf"(?<!\w)co\s+{_NUMBER}\s+nguoi\b")                          # "ảnh bếp có 3 người" giữa câu
_TOTAL_WITH_HIDDEN = re.compile(rf"(?<!\w)co\s+{_NUMBER}\s+nguoi[^.]{{0,40}}?va\s+{_NUMBER}\s+nguoi\s+bi\s+che")  # "có 3 người rõ và 2 người bị che" = tổng 5
_ZERO_PEOPLE = re.compile(r"(?<!\w)(?:co 0 nguoi|0 nguoi|khong co (?:ai|mot ai|nguoi nao|nguoi|bong nguoi)|khong (?:mot )?bong nguoi"
                          r"|vang (?:nguoi|ve|tanh)|khong nguoi)(?! khac| nao khac)(?!\w)")
_PHOTO_WORDS = ("ảnh", "bức", "hình", "tấm", "khung", "cảnh", "căn", "bếp")   # "Ảnh bếp…" bỏ dấu thành "anh bep", không phải "anh"
_MALE_WORDS = ("đàn ông", "chàng trai", "con trai", "thầy", "ông", "anh", "cậu", "nam")
_FEMALE_WORDS = ("phụ nữ", "đàn bà", "cô gái", "con gái", "cô", "chị", "bà", "nữ")
_MALE_WORDS_NO_ACCENT = ("dan ong", "chang trai", "con trai", "thay", "nam")      # không dấu: bỏ "co/ba/anh" vì trùng "có/ba/ánh"
_FEMALE_WORDS_NO_ACCENT = ("phu nu", "dan ba", "co gai", "con gai", "nu")


def _to_number(word: str) -> int:
    return int(word) if word.isdigit() else _NUMBER_WORDS[word]


def detect_gender(clause: str) -> str | None:
    """"male" / "female" theo chủ ngữ (5 từ đầu), None nếu không rõ."""
    head = " ".join(clause.lower().split()[:5])
    no_accent = head == remove_accents(head)
    for words, gender in ((_MALE_WORDS_NO_ACCENT if no_accent else _MALE_WORDS, "male"),
                          (_FEMALE_WORDS_NO_ACCENT if no_accent else _FEMALE_WORDS, "female")):
        if any(re.search(rf"(?<!\w){w}(?!\w)", head) for w in words):
            return gender
    return None


def _is_photo_subject(text: str) -> bool:
    words = text.lower().split()
    return bool(words) and words[0] in _PHOTO_WORDS


def _starts_with_person(text: str, known_names: list[str], normalize_location: bool = True) -> bool:
    if _is_photo_subject(text):
        return False
    plain = remove_accents(text).strip()
    if normalize_location:
        plain = _LOCATION_PREFIX.sub("", plain)
    return bool(_SINGLE_SUBJECT.match(plain)) or any(plain.startswith(remove_accents(n)) for n in known_names)


def _split_clauses(sentence: str, known_names: list[str], normalize_location: bool = True) -> list[str]:
    """Tách "Một người mặc áo xanh, người kia mặc áo caro" thành hai vế; chỉ tách khi vế sau có chủ ngữ người."""
    parts = re.split(r"\s*[,;]\s*|\s+(?:và|còn|va)\s+", sentence)
    clauses = [parts[0]]
    for part in parts[1:]:
        if _starts_with_person(part, known_names, normalize_location) and not _OTHER_PEOPLE.match(remove_accents(part)):
            clauses.append(part)
        else:
            clauses[-1] = f"{clauses[-1]}, {part}"
    return clauses


def person_subject(clause: str) -> tuple[str, str]:
    subject = unicodedata.normalize("NFC", clause).strip()
    plain = remove_accents(subject)
    if location := _LOCATION_PREFIX.match(plain):
        return subject[location.end():], plain[location.end():]
    return subject, plain


def parse_query(
    text: str, known_names: list[str], *, include_count_origin: bool = False, profile: str = "current",
) -> dict:
    """Trả dict (giữ nguyên khoá vì web hiển thị):
    sentences, names, count (số người nêu rõ hoặc None), count_min, people [{text, gender, name}],
    group ({text, n} hoặc None), scene [cụm-cảnh].
    Các profile archive và legacy giữ cách tách đề của hai cấu hình hybrid cũ."""
    if profile not in ("current", "archive", "legacy"):
        raise ValueError(f"Unknown rule parser profile: {profile}")
    normalize_location = profile == "current"
    location_pattern = _LOCATION_PREFIX if normalize_location else _ARCHIVE_LOCATION_PREFIX
    only_one = _LEGACY_ONLY_ONE_PERSON if profile == "legacy" else _ONLY_ONE_PERSON
    sentences = split_sentences(text)
    parsed = {"sentences": sentences, "names": find_names(" ".join(sentences), known_names), "count": None, "count_min": 0,
              "people": [], "group": None, "scene": []}
    plural_gender, plural_text, total_is_exact = None, None, False
    opening_group_count = False
    for sentence_index, sentence in enumerate(sentences):
        # Tổng "3 người rõ và 2 người bị che" phải đếm trước khi tách câu theo "và",
        # nếu không mỗi vế sẽ được đọc thành một nhóm riêng và tổng số người sai.
        if profile != "legacy" and parsed["count"] is None and (hidden := _TOTAL_WITH_HIDDEN.search(remove_accents(sentence))):
            parsed["count"] = _to_number(hidden.group(1)) + _to_number(hidden.group(2))
        for clause in _split_clauses(sentence, known_names, normalize_location):
            if normalize_location:
                subject, plain = person_subject(clause)
            else:
                subject = unicodedata.normalize("NFC", clause).strip()
                plain = remove_accents(subject)
                if location := location_pattern.match(plain):
                    plain = plain[location.end():]
            if _ZERO_PEOPLE.search(plain) and not _NOBODY_ELSE.match(plain):
                parsed["count"] = 0
                opening_group_count = False
                parsed["scene"].append(clause)
                continue
            if profile != "legacy" and parsed["count"] is None and (hidden := _TOTAL_WITH_HIDDEN.search(plain)):
                parsed["count"] = _to_number(hidden.group(1)) + _to_number(hidden.group(2))
            plural = _PLURAL_SUBJECT.match(plain)
            if not plural and parsed["count"] is None and not _starts_with_person(clause, known_names, normalize_location) and (in_sentence := _COUNT_IN_SENTENCE.search(plain)):
                parsed["count"] = _to_number(in_sentence.group(1))
                parsed["scene"].append(clause)
                continue
            plural_count = _to_number(plural.group(1)) if plural else 0
            if plural_count >= 2 and sentence_index == 0 and not parsed["people"]:   # câu mở đầu "Hai người đàn ông…" = tổng số người
                parsed["count"], plural_gender, plural_text = plural_count, detect_gender(subject), clause
                opening_group_count = not plain.startswith("chi co ")
                parsed["scene"].append(clause)
            elif plural_count >= 2:                                                # "phía xa có ba người…" = n người nữa
                parsed["group"] = {"text": clause, "n": plural_count}
            elif only_one.match(plain):
                if parsed["people"]:
                    total_is_exact = True
                else:
                    parsed["count"] = 1
                    opening_group_count = False
                    parsed["people"].append({"text": clause, "gender": detect_gender(subject), "name": None})
            elif _NOBODY_ELSE.match(plain):
                total_is_exact = True
            elif _OTHER_PEOPLE.match(plain):
                group = parsed["group"] or {"text": "", "n": 1}
                parsed["group"] = {"text": f"{group['text']} {clause}".strip(), "n": group["n"]}
            elif _CONTINUES_PREVIOUS.match(plain) and parsed["people"]:
                parsed["people"][-1]["text"] += f" {clause}"
            elif (_starts_with_person(plain, known_names, normalize_location) and not _is_photo_subject(clause)) or _CONTINUES_PREVIOUS.match(plain):
                parsed["people"].append({"text": clause, "gender": detect_gender(subject) or plural_gender, "name": None})
            else:
                parsed["scene"].append(clause)
    if plural_text:
        parsed["scene"].remove(plural_text)
        if not parsed["people"]:     # "Hai người đàn ông đang nấu ăn": n cụm giống nhau, ghép vào n người khác nhau
            parsed["people"] = [{"text": plural_text, "gender": plural_gender, "name": None} for _ in range(parsed["count"])]
        else:                        # hành động/vị trí của câu số nhiều áp cho từng người được tả sau đó
            for person in parsed["people"]:
                person["text"] += f" {plural_text}"
    if parsed["count"] == 0:         # "có 0 người": mọi cụm-người là tách nhầm
        parsed["scene"] += [p["text"] for p in parsed["people"]] + ([parsed["group"]["text"]] if parsed["group"] else [])
        parsed["people"], parsed["group"] = [], None
    for person in parsed["people"]:
        found = find_names(person["text"], parsed["names"])
        person["name"] = found[0] if found else None
    parsed["count_min"] = len(parsed["people"]) + (parsed["group"]["n"] if parsed["group"] else 0)
    if total_is_exact:               # "Không có ai khác" / "Chỉ có một người": tổng = số người đã tả
        parsed["count"] = parsed["count_min"]
        opening_group_count = False
    if include_count_origin:
        parsed["count_from_opening_group"] = opening_group_count
    return parsed


def apply_edits(parsed: dict, edits: dict, known_names: list[str]) -> dict:
    """Ghi đè kết quả tách đề bằng bản người dùng sửa tay trên giao diện. Giữ `sentences` của đề gốc.

    Đầu vào từ trình duyệt: kiểm tra kiểu, cắt độ dài, bỏ tên không có trong dữ liệu. Sai kiểu -> ValueError.
    """
    if not isinstance(edits, dict):
        raise ValueError("parsed phải là object")

    def text(v) -> str:
        if not isinstance(v, str):
            raise ValueError("text phải là chuỗi")
        return v.strip()[:500]

    def num(v, lo: int = 0, hi: int = 20) -> int | None:
        if v is None or v == "":
            return None
        if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
            raise ValueError(f"số phải là int từ {lo} đến {hi}")
        return v

    known = set(known_names)
    names = list(dict.fromkeys(n for n in (edits.get("names") or []) if isinstance(n, str) and n in known))
    required_names = names.copy()
    people = []
    for p in edits.get("people") or []:
        if not isinstance(p, dict) or p.get("gender") not in (None, "male", "female"):
            raise ValueError("người: gender phải là null/male/female")
        name = p.get("name") if p.get("name") in known else None
        t = text(p.get("text", "")) or name
        if not t:
            continue
        if name is None and ("count_max" not in edits or "name" not in p):
            found = find_names(t, names or known_names)
            name = found[0] if found else None
        if name and name not in names:
            names.append(name)
        people.append({"text": t, "gender": p.get("gender"), "name": name})
    g = edits.get("group")
    group = None
    if g:
        if not isinstance(g, dict):
            raise ValueError("group phải là object")
        gt, gn = text(g.get("text", "")), num(g.get("n"), 1) or 1
        group = {"text": gt, "n": gn} if gt else None
    scene = [s for s in (text(x) for x in edits.get("scene") or []) if s]
    hour_filter = text(edits.get("hour_filter", ""))
    if hour_filter:
        hour_range = re.fullmatch(r"([0-9]{1,2})(?:\s*[-–]\s*([0-9]{1,2}))?", hour_filter)
        if not hour_range:
            raise ValueError("Khung giờ phải theo dạng 09 hoặc 09-11.")
        start = int(hour_range[1])
        end = int(hour_range[2]) if hour_range[2] is not None else start
        if not 0 <= start <= end <= 23:
            raise ValueError("Khung giờ phải từ 00 đến 23 và giờ bắt đầu không vượt giờ kết thúc.")
        hour_filter = f"{start:02d}" if start == end else f"{start:02d}-{end:02d}"
    result = {**parsed, "names": names, "people": people, "group": group, "scene": scene, "edited": True}
    if "hour_filter" in edits:
        result["hour_filter"] = hour_filter
    if "count_max" in edits:
        minimum, maximum = num(edits.get("count_min")), num(edits.get("count_max"))
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError("Số người tối thiểu không được vượt số người tối đa.")
        return {**result, "count": minimum if minimum == maximum else None, "count_min": minimum or 0,
                "count_max": maximum, "count_filter": [minimum, maximum], "required_names": required_names}
    count = num(edits.get("count"))
    count_min = max(len(people) + (group["n"] if group else 0), num(edits.get("count_min")) or 0)
    if count is not None and count < count_min:
        count = count_min
    return {**result, "count": count, "count_min": count_min}
