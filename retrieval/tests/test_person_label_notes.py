from ai_query_adapter import _label_hints
from person_label_notes import equivalent_labels


NAVY_SHIRT = "Áo thun xanh đen"
NAVY_JACKET = "Áo khoác xanh đen có in hình"


def test_confirmed_aliases_are_interchangeable_and_white_labels_are_distinct():
    assert equivalent_labels(NAVY_SHIRT) == equivalent_labels(NAVY_JACKET)
    assert equivalent_labels(NAVY_SHIRT) == frozenset((NAVY_SHIRT, NAVY_JACKET))
    assert equivalent_labels("sơ mi trắng") == frozenset(("sơ mi trắng",))


def test_hint_expands_real_aliases_without_substituting_mislabeled_white_person():
    catalog = {NAVY_SHIRT: ["navy"], NAVY_JACKET: ["navy"], "sơ mi trắng": ["white"], "Nam áo thun trắng": ["cream"]}
    for source, text, expected in [
        (NAVY_SHIRT, "Người mặc áo xanh đen", {NAVY_SHIRT, NAVY_JACKET}),
        ("sơ mi trắng", "Người mặc áo trắng", {"sơ mi trắng"}),
    ]:
        items = [{"segments": [1], "labels": [source]}]
        assert set(_label_hints(items, {1}, {"text": text}, catalog, 1)) == expected


def test_linh_description_becomes_a_hint_without_a_model_label():
    catalog = {"Linh": ["blue"]}
    assert _label_hints([], {1}, {"text": "Người mặc áo len xanh dài tay."}, catalog, 1) == ["Linh"]
