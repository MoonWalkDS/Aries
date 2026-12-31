import json

import numpy as np
import pytest

import crop_semantic_channels as semantic


class FakeE5:
    batches = []

    def __init__(self, model, device):
        pass

    def encode_passages(self, documents):
        self.batches.append(list(documents))
        return np.array([[0.0, 1.0] if line.startswith("second") else [1.0, 0.0] for line in documents],
                        dtype=np.float32)

    def encode_query(self, query):
        return np.array([0.0, 1.0] if query == "second" else [1.0, 0.0], dtype=np.float32)

    def offload(self):
        pass


class FakeVL:
    batches = []

    def __init__(self, model, device):
        pass

    def encode_images(self, paths):
        self.batches.append([p.stem for p in paths])
        return np.array([[0.0, 1.0] if p.stem == "02_2" else [1.0, 0.0] for p in paths],
                        dtype=np.float32)

    def encode_query(self, query):
        return FakeE5.encode_query(self, query)

    def offload(self):
        pass


@pytest.fixture
def assets(tmp_path, monkeypatch):
    FakeE5.batches.clear()
    FakeVL.batches.clear()
    monkeypatch.setattr(semantic, "E5Encoder", FakeE5)
    monkeypatch.setattr(semantic, "VisualEncoder", FakeVL)
    teacher = tmp_path / "teacher.csv"
    teacher.write_text("imageID,description\nday1_Kitchen_02_1,second teacher\n"
                       "day1_Kitchen_02_2,first teacher\n", encoding="utf-8")
    caption = tmp_path / "captions.jsonl"
    caption.write_text("\n".join(json.dumps(row) for row in [
        {"image_id": "02_2", "caption": "second caption"},
        {"image_id": "02_1", "caption": "first caption"},
    ]), encoding="utf-8")
    images = tmp_path / "images"
    images.mkdir()
    for image_id in ("02_1", "02_2"):
        (images / f"{image_id}.jpg").write_bytes(image_id.encode())
    for name in ("e5", "vl"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "config.json").write_text("{}", encoding="utf-8")

    def channels():
        return semantic.SemanticChannels.from_paths(
            ["02_2", "02_1"], teacher_metadata=teacher, captions=caption, image_dir=images,
            vl_model=tmp_path / "vl", e5_model=tmp_path / "e5",
            cache_dir=tmp_path / "vectors", device="cpu",
        )

    return channels, images, teacher


def test_semantic_channels_keep_input_order_and_encode_new_queries(assets):
    channels, _, _ = assets
    first = channels()
    first.prepare()
    np.testing.assert_array_equal(first.score("first"), [[-1, 1], [1, -1], [0, 1]])
    np.testing.assert_array_equal(channels().score("second"), [[1, -1], [-1, 1], [1, 0]])
    assert FakeE5.batches == [["first caption", "second caption"], ["second teacher", "first teacher"]]
    assert FakeVL.batches == [["02_1", "02_2"]]


def test_semantic_channels_rebuild_only_changed_index(assets):
    channels, images, teacher = assets
    channels().prepare()
    (images / "02_1.jpg").write_bytes(b"changed image")
    channels().prepare()
    assert len(FakeE5.batches) == 2
    assert len(FakeVL.batches) == 2
    teacher.write_text(teacher.read_text(encoding="utf-8").replace("second teacher", "first teacher"),
                       encoding="utf-8")
    np.testing.assert_array_equal(channels().score("second"), [[1, -1], [0, 0], [1, 0]])
    assert len(FakeE5.batches) == 4
    assert len(FakeVL.batches) == 2
