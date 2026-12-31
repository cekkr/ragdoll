from __future__ import annotations

from ragdoll import paths
from ragdoll.engine.text import STOPWORDS, node_kind, node_texts, terms, tokens
from ragdoll.knowledge import load_kg

TOY_KG = paths.REPO_ROOT / "examples" / "toy-kg.json"


def test_tokens_and_terms():
    assert tokens("Zorvex-7's PS_4 Pressure") == ["zorvex", "7", "s", "ps", "4", "pressure"]
    assert terms("What is the opening pressure of the valve? The valve!") == (
        "opening",
        "pressure",
        "valve",
    )
    assert terms(["Pump P2", "pump"]) == ("pump", "p2")
    assert "what" in STOPWORDS and "valve" not in STOPWORDS


def test_node_texts_cover_every_node():
    kg = load_kg(TOY_KG)
    texts = node_texts(kg)
    assert texts["f-kaltra-hq"] == "Kaltra Fluidics headquarters city Varnhollow"
    assert texts["e-zorvex7"] == "Zorvex-7 relief valve valve"
    assert "Calibrate the PS-4 pressure sensor" in texts["p-calibrate-ps4"]
    assert "reference gauge" in texts["p-calibrate-ps4"]  # step texts are searchable
    assert texts["c-valve-intro"].startswith("Zorvex-7 relief valve service manual")
    assert {node_kind(kg.node(i)) for i in texts} == {"entity", "fact", "procedure", "chunk"}
    assert node_kind(kg.node("src-valve-manual")) == "source"  # provenance, not searched


def test_unicode_tokens_and_spelling_keys():
    from ragdoll.engine.text import spelling_key

    assert terms("CAFÉ cafe\u0301 soft\u00adhyphen एक\u200bदो हिन्दी") == (
        "café",
        "softhyphen",
        "एक",
        "दो",
        "हिन्दी",
    )
    assert spelling_key("café") == "cafe"
    assert spelling_key("straße") == "strasse"
    assert spelling_key("łódź") == "lodz"
    assert spelling_key("й") != spelling_key("и")
    assert spelling_key("が") != spelling_key("か")
