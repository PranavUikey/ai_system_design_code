"""
The vector database: a pure-Python store saved to one JSON file.

Why not Chroma? On some Windows machines the native Chroma library crashes
(access violation) while writing. This store has no native code. It keeps
the same small set of methods the rest of the app uses (add_documents, get,
reset_collection, as_retriever), so nothing else has to change.
"""
from pathlib import Path

from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore

from app.config import ROOT, Settings


class JsonVectorStore(InMemoryVectorStore):
    """An in-memory vector store that saves itself to a JSON file after every write."""

    def __init__(self, embedding: Embeddings, path: str | Path):
        super().__init__(embedding)
        self.path = Path(path)
        if self.path.exists():  # reload what was stored in an earlier run
            self.store = InMemoryVectorStore.load(str(self.path), embedding).store

    def add_documents(self, documents, ids=None, **kwargs):
        result = super().add_documents(documents, ids=ids, **kwargs)
        self.dump(str(self.path))  # saved to disk, so data survives restarts
        return result

    def get(self, include=None, **kwargs) -> dict:
        """Chroma-style listing: {"ids": [...], "documents": [...], "metadatas": [...]}."""
        ids = list(self.store)
        return {
            "ids": ids,
            "documents": [self.store[i]["text"] for i in ids],
            "metadatas": [self.store[i]["metadata"] for i in ids],
        }

    def reset_collection(self) -> None:
        """Delete everything in the store, in memory and on disk."""
        self.store = {}
        if self.path.exists():
            self.path.unlink()


def get_vector_store(settings: Settings, embeddings: Embeddings) -> JsonVectorStore:
    """The vector database, saved to a JSON file under the storage folder."""
    return JsonVectorStore(embeddings, ROOT / settings.chroma_path / "documind_store.json")