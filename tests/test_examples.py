"""Small, offline checks for the training examples."""

import sys
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import ducky
from examples import text_lm


def test_language_windows_are_stable_and_train_only(tmp_path, monkeypatch):
    (tmp_path / "a.py").write_text("!" * 129)
    (tmp_path / "b.py").write_text("ab" * 65)
    monkeypatch.setattr(
        text_lm, "sysconfig", SimpleNamespace(get_paths=lambda: {"stdlib": str(tmp_path)})
    )
    with ducky.connect() as con:
        train, val, vocab = text_lm.prepare(con, 2)
    assert train.shape == val.shape == (2, 65)
    assert "!" not in vocab
    assert (val == text_lm.VOCAB - 1).all()
    assert "".join(vocab[i] for i in train[:, :-1].ravel()) == "ab" * 64
    with ducky.connect() as con:
        repeated = text_lm.prepare(con, 2)
    np.testing.assert_array_equal(train, repeated[0])
    np.testing.assert_array_equal(val, repeated[1])
    with pytest.raises(ValueError, match="two files"):
        text_lm.prepare(con, 1)


def test_classification_reprepare_and_partial_batches(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from examples import text_classification as demo

    def tokenize(texts, max_length, **kwargs):
        assert len(texts) <= 2048
        values = np.asarray(texts, dtype=np.int32)
        return {"input_ids": np.repeat(values[:, None], max_length, axis=1)}

    fake = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda _: tokenize))
    monkeypatch.setitem(sys.modules, "transformers", fake)
    for split in ("train", "test"):
        ids = np.arange(4101)
        table = pa.table({"text": ids.astype(str), "label": ids % 4})
        pq.write_table(table, tmp_path / f"raw-{split}.parquet")
    for shards in (5, 2):
        demo.prepare(tmp_path, 8, shards)
    loader, _ = demo.ducky_loader(tmp_path, "train", 8, 64, 0, train=True)
    observed = []
    for batch in loader:
        x = batch["input_ids"][:, 0].numpy()
        np.testing.assert_array_equal(batch["labels"].numpy(), x % 4)
        observed.extend(x.tolist())
    assert sorted(observed) == list(range(4101))
