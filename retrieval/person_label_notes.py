"""User-confirmed relationships and descriptions for the person labels."""
import re

from common import remove_accents


_SAME_PERSON = frozenset(("Áo thun xanh đen", "Áo khoác xanh đen có in hình"))
_LINH_OUTFIT = re.compile(r"\bao len (?:mau )?xanh(?: duong)? dai tay\b")
_NEGATION = re.compile(r"\b(?:khong|chang|chua)\b")

PERSON_LABEL_PROMPT = (
    "\nÁo thun xanh đen và Áo khoác xanh đen có in hình là hai nhãn của cùng một người. "
    "sơ mi trắng và Nam áo thun trắng là hai người khác nhau. Hai nhãn trắng hay bị gán nhầm, "
    "nên giữ riêng và chỉ ưu tiên nhãn có bằng chứng phù hợp. "
    "Áo len xanh dài tay là mô tả gợi ý cho Linh, không phải một nhãn mới."
)


def equivalent_labels(label):
    return _SAME_PERSON if label in _SAME_PERSON else frozenset((label,))


def description_label(text):
    normalized = remove_accents(text)
    match = _LINH_OUTFIT.search(normalized)
    return "Linh" if match and not _NEGATION.search(normalized[:match.start()]) else None
