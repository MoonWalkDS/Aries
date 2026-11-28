import numpy as np

from modules.action_fuse import caption_person, clause_zone_hit, person_clauses


def test_person_clauses_splits_people_and_skips_groups():
    text = ("In the kitchen, three individuals are engaged in various activities. One person stands near the counter, "
            "possibly preparing food, while another is at the sink area. No people are eating.")
    assert person_clauses(text) == ["one person stands near the counter, possibly preparing food", "another is at the sink area."]


def test_clause_zone_hit():
    assert clause_zone_hit("another is at the sink area.", "sink") == 1.0
    assert clause_zone_hit("another is at the sink area.", "fridge") == -1.0
    assert clause_zone_hit("another person is cutting", "fridge") == 0.0


def test_caption_person_uses_verbs_not_places():
    names = ["washing dishes", "opening the refrigerator", "preparing food"]
    emb = np.eye(2)                       # hai người, crop trực giao
    clauses = ["one person is washing dishes at the sink", "another stands near the refrigerator"]
    m = caption_person(names, ["a", "b"], emb, ["sink", "fridge"], clauses, np.eye(2))
    assert m[0, 0] > 0.9                  # mệnh đề rửa chén về người ở bồn rửa
    assert m[1, 1] == 0                   # đứng cạnh tủ lạnh không phải mở tủ lạnh


def test_back_facing_person_cannot_be_washing_dishes():
    from modules.action_fuse import _scores

    class Flat:   # mô hình giả: mọi lớp cùng điểm
        def decision_function(self, X):
            return np.zeros(len(X))

    names = ["washing dishes", "opening the refrigerator", "preparing food"]
    from modules.action_fuse import FEATURES

    base = {p: np.zeros((3, len(FEATURES) - 1)) for p in ("front", "back")}
    ctx = {"names": names, "zones": ["sink"], "zone": {"front": "sink", "back": "sink"}, "base": base, "back": {"back"}}
    s = _scores(ctx, Flat(), np.zeros((2, 3)), ["front", "back"])
    assert np.isfinite(s[0, 0]) and s[1, 0] == -np.inf


def test_cv_scores_on_detector_labels_and_can_leave_drawn_boxes_out_of_training():
    """Box tự vẽ góp nhãn để học; điểm đo chéo vẫn chấm trên box máy dò để so được với trước."""
    from modules.action_fuse import FACE_FRONT_ONLY, FEATURES, HARD_ZONES, cv_accuracy

    names = list(dict.fromkeys(["walking", "sitting", *HARD_ZONES, *FACE_FRONT_ONLY]))
    rng = np.random.default_rng(0)
    base, human, zone = {}, {}, {}
    for i in range(40):
        label = i % 2
        f = np.zeros((len(names), len(FEATURES) - 1))
        f[:, 1] = rng.normal(0, .3, len(names))
        f[label, 1] += 2                                # cột SigLIP mạnh cho đúng lớp
        pid = f"08_{i}_{'m01' if i >= 30 else 'p01'}"
        base[pid], human[pid], zone[pid] = f, names[label], None
    ctx = {"names": names, "zones": [], "zone": zone, "base": base, "back": set(), "human": human}
    detector = {p for p in human if p.endswith("p01")}
    assert cv_accuracy(ctx, only=detector) > .9
    assert cv_accuracy(ctx, only=detector, train_on=detector) > .9


def test_embed_classifier_predicts_unlabeled_and_cross_fits_labeled():
    from modules.action_fuse import embed_classifier

    rng = np.random.default_rng(1)
    centers = np.eye(4)[:2]
    ids = [f"08_{i}_p01" for i in range(40)] + ["09_1_m01"]
    emb = np.stack([centers[i % 2] + rng.normal(0, .1, 4) for i in range(40)] + [centers[1]])
    row = {p: j for j, p in enumerate(ids)}
    labels = {ids[i]: i % 2 for i in range(40)}
    out = embed_classifier(emb, row, labels, 3, 1.0)
    assert out["09_1_m01"].argmax() == 1 and out["09_1_m01"].shape == (3,)
    assert np.mean([out[ids[i]].argmax() == i % 2 for i in range(40)]) > .9    # dự đoán chéo vẫn đúng
