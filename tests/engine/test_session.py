from __future__ import annotations

from ragdoll import paths
from ragdoll.config import EngineConfig
from ragdoll.engine.session import open_store
from ragdoll.engine.store import MemoryGraphStore
from ragdoll.knowledge import load_kg

TOY_KG = paths.REPO_ROOT / "examples" / "toy-kg.json"


def test_memory_store_session():
    kg = load_kg(TOY_KG)
    with open_store(EngineConfig(kg_path=TOY_KG), kg) as store:
        assert isinstance(store, MemoryGraphStore)
        assert store.info().content_hash == kg.content_hash()
