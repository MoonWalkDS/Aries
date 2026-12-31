from shirt_color_filter import color_requirements, matches_colors, metadata_colors


def test_shirt_type_does_not_constrain_color_and_other_objects_do_not_trigger():
    parsed = {"people": [{"text": "Một người mặc áo len xanh, cầm cốc đỏ."}]}
    requirements = color_requirements(parsed)
    assert matches_colors(requirements, [metadata_colors("navy")])
    assert not matches_colors(requirements, [metadata_colors("red")])
    assert not matches_colors(requirements, [metadata_colors(None)])
    assert not color_requirements({"people": [{"text": "Người mặc áo len đang cầm cốc xanh."}]})
    assert not color_requirements({"people": [{"text": "Người không mặc áo xanh."}]})


def test_distinct_people_and_multicolored_shirts():
    parsed = {"people": [{"text": "Một người mặc áo đỏ."}, {"text": "Một người mặc áo trắng."}]}
    requirements = color_requirements(parsed)
    assert not matches_colors(requirements, [metadata_colors("red and white")])
    assert matches_colors(requirements, [metadata_colors("red and white"), metadata_colors("red")])
    assert matches_colors(requirements, [metadata_colors("red"), metadata_colors("cream")])
    patterned = color_requirements({"people": [{"text": "Người mặc áo caro đỏ xanh đen."}]})
    assert matches_colors(patterned, [metadata_colors("red and navy")])
    assert not matches_colors(patterned, [metadata_colors("red"), metadata_colors("navy")])
