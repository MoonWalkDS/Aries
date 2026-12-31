"""Request source-grounded search phrases and canonical metadata cues."""
import re

from common import remove_accents
from crop_metadata import OBJECTS, ZONES
from grounded_match import COLORS


def _items(**properties):
    fields = {
        "segments": {"type": "array", "items": {"type": "integer", "minimum": 1}},
        **properties,
    }
    return {
        "type": "array",
        "items": {
            "type": "object", "properties": fields,
            "required": list(fields), "additionalProperties": False,
        },
    }


_ZONE = {"type": "string", "enum": list(ZONES)}
REWRITE_SCHEMA = {
    "type": "object",
    "properties": {
        "phrases": _items(text={"type": "string"}),
        "object_zones": _items(zone=_ZONE, object={"type": "string", "enum": sorted(OBJECTS)}),
        "person_zones": _items(zone=_ZONE, color={"type": "string", "enum": sorted(COLORS)}),
    },
    "required": ["phrases", "object_zones", "person_zones"],
    "additionalProperties": False,
}
REWRITE_PROMPT = """

Điền thêm metadata_query để giúp công cụ tìm ảnh truy vấn bộ nhãn bếp.
- phrases: tối đa 4 cụm ngắn tiếng Việt, chỉ gồm những chi tiết nhìn thấy có ích để tìm ảnh. Viết giống nhãn ảnh, dùng từ chuẩn như bồn rửa, đảo bếp, bếp nấu, thớt, cốc. Giữ chủ thể, hành động, vị trí và quan hệ đi cùng nhau. Mỗi cụm có segments dẫn đến tất cả đoạn làm bằng chứng. Không chép cả câu dài, lặp từ hoặc thêm chi tiết suy đoán.
- object_zones: đồ vật thật sự ở vùng đã nêu. Không suy ra đồ đang cầm nằm trên mặt bàn. person_zones: màu áo và vùng phải mô tả cùng một người. Không gộp màu của người này với vị trí của người khác.
- Vùng: sink = bồn/chậu rửa, island = bàn đảo, stove = bếp nấu, fridge = tủ lạnh, counter_left = mặt bàn bếp bên trái, coffee_corner = quầy pha cà phê. Nếu chỉ ghi “bàn bếp” hoặc vị trí mơ hồ thì để trống điều kiện vùng.
- Chỉ dùng chi tiết khẳng định. Bỏ qua chi tiết phủ định, giả định, hoặc không rõ. “Một người mặc áo trắng” mô tả một người và không giới hạn tổng số người trong ảnh. Không thay đổi các trường tách đề để cho khớp bộ nhãn.
- Ví dụ với 1: Một người mặc áo xanh dương cạnh chậu rửa. 2: Trên đảo bếp có thớt. 3: Không có chảo. metadata_query có phrases [{"segments":[1],"text":"người áo xanh dương cạnh bồn rửa"},{"segments":[2],"text":"thớt trên đảo bếp"}], person_zones [{"segments":[1],"zone":"sink","color":"blue"}], object_zones [{"segments":[2],"zone":"island","object":"cutting board"}].
"""
_NEGATED = re.compile(r"\b(?:khong|chua|chang|khong ro|co the|hinh nhu|no|not|without)\b")


def person_label_schema(labels):
    return _items(labels={"type": "array", "items": {"type": "string", "enum": list(labels)}})


def validated_rewrite(value, fragments):
    """Ignore unsupported cues individually and retain source references for audit."""
    if not isinstance(value, dict):
        return {}
    cleaned = {field: [] for field in REWRITE_SCHEMA["required"]}
    for field, accepted in cleaned.items():
        items = value.get(field)
        if not isinstance(items, list):
            continue
        seen = set()
        for item in items:
            if not isinstance(item, dict):
                continue
            segments = item.get("segments")
            if (not isinstance(segments, list) or not segments
                    or any(type(i) is not int or not 1 <= i <= len(fragments) for i in segments)):
                continue
            segments = sorted(set(segments))
            if any(_NEGATED.search(remove_accents(fragments[i - 1])) for i in segments):
                continue
            if field == "phrases":
                text = item.get("text")
                if not isinstance(text, str):
                    continue
                text = " ".join(text.split())
                key = remove_accents(text)
                if not 1 <= len(text) <= 160 or _NEGATED.search(key):
                    continue
                cue = {"text": text}
            else:
                attribute, allowed = ("object", OBJECTS) if field == "object_zones" else ("color", COLORS)
                zone, label = item.get("zone"), item.get(attribute)
                if not isinstance(zone, str) or zone not in ZONES or not isinstance(label, str) or label not in allowed:
                    continue
                key = zone, label
                cue = {"zone": zone, attribute: label}
            if key not in seen:
                seen.add(key)
                accepted.append({"segments": segments, **cue})
            if len(accepted) == (4 if field == "phrases" else 8):
                break
    return cleaned if any(cleaned.values()) else {}
