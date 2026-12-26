"""Problems that used to break the whole app: bad files, half-finished syncs, changed settings, parallel requests."""

import hashlib
import threading

import numpy as np
import pytest

from rag.gemini import EMBED_DIM
from rag.indexer import Indexer
from rag.store import VectorStore


class FakeEmbedder:
    def __init__(self, fail_on: str | None = None):
        self.fail_on = fail_on
        self.calls = 0

    def embed_documents(self, texts):
        if self.fail_on and any(self.fail_on in t for t in texts):
            raise RuntimeError("quota finished")
        self.calls += 1
        out = np.zeros((len(texts), EMBED_DIM), dtype=np.float32)
        for row, text in enumerate(texts):
            out[row, int(hashlib.sha256(text.encode()).hexdigest(), 16) % EMBED_DIM] = 1
        return out


@pytest.fixture
def docs(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    return folder


def make(tmp_path, embedder=None, **kwargs):
    store = VectorStore.load(tmp_path / "store", EMBED_DIM)
    return Indexer(store, embedder or FakeEmbedder(), **kwargs)


def test_a_broken_pdf_does_not_stop_the_other_files(tmp_path, docs):
    (docs / "a.txt").write_text("apples")
    (docs / "b.pdf").write_bytes(b"this is not a pdf")
    (docs / "c.txt").write_text("cherries")
    report = make(tmp_path).sync(docs)
    assert len(report.added) == 2
    assert [p.rsplit("/", 1)[-1] for p in report.failed] == ["b.pdf"]


def test_finished_work_is_saved_when_embedding_fails_halfway(tmp_path, docs):
    (docs / "a.txt").write_text("apples")
    (docs / "b.txt").write_text("BOOM")
    with pytest.raises(RuntimeError):
        make(tmp_path, FakeEmbedder(fail_on="BOOM")).sync(docs)
    assert len(VectorStore.load(tmp_path / "store", EMBED_DIM).docs) == 1


def test_search_is_safe_while_documents_change(tmp_path):
    store = VectorStore(tmp_path / "store", EMBED_DIM)
    embed = FakeEmbedder().embed_documents
    texts = [f"text {i}" for i in range(400)]
    vectors = embed(texts)
    store.upsert_doc("keep", "h", texts, vectors)
    problems, stop = [], threading.Event()

    def search():
        while not stop.is_set():
            try:
                store.search(vectors[0], k=5)
            except Exception as exc:  # noqa: BLE001
                problems.append(exc)
                return

    workers = [threading.Thread(target=search) for _ in range(4)]
    [w.start() for w in workers]
    for i in range(400):
        store.upsert_doc("changing", str(i), texts[:50], vectors[:50])
        store.remove_doc("changing")
    stop.set()
    [w.join() for w in workers]
    assert problems == []


def test_index_is_rebuilt_when_the_embedding_model_changes(tmp_path, docs):
    (docs / "a.txt").write_text("apples")
    old = VectorStore.load(tmp_path / "store", EMBED_DIM, built_with={"embed_model": "old"})
    Indexer(old, FakeEmbedder()).sync(docs)
    same = VectorStore.load(tmp_path / "store", EMBED_DIM, built_with={"embed_model": "old"})
    assert len(same.docs) == 1
    new = VectorStore.load(tmp_path / "store", EMBED_DIM, built_with={"embed_model": "new"})
    assert new.docs == {}
