from __future__ import annotations

import json
import re
from dataclasses import replace
from types import SimpleNamespace

import pytest

from ragdoll.config import ConfigError, run_config_from_dict
from ragdoll.context import ContextBundle
from ragdoll.engine.store import MemoryGraphStore
from ragdoll.finetune import checkpoint_eval, probe
from ragdoll.probes import FactIndex, build_probe_messages, read_probes, write_probes


@pytest.fixture
def trained(export_sft, fake_train_run):
    return fake_train_run("t", *export_sft("one", 1, 12), steps=40, best_step=30)


def config(train_run, **settings):
    probing = {"train_dir": str(train_run), "store": "memory", "per_slice": 6, **settings}
    if train_run is None:
        del probing["train_dir"]
    return run_config_from_dict(
        {
            "name": "p",
            "kind": "eval",
            "seed": 5,
            "retrieval": {"token_budget": 4096},
            "probe": probing,
        }
    )


def completion(text):
    return SimpleNamespace(text=text, mean_logprob=-0.1)


def reply(entries):
    return json.dumps({"answers": [{"facts": list(f), "value": v} for v, f in entries]})


def oracle(probes, change=None):
    """A stand-in model that knows the probes; ``change(probe, entries)`` alters its replies."""
    known = {}
    index = FactIndex(probes.graph)
    for chosen in probes.probes:
        entries = [(a.value, a.facts) for a in probe.resolve(index, chosen.probe.parts)]
        for wording in ("plain", "indirect"):
            known[chosen.probe.question(wording)] = (chosen.probe, entries)

    def chat(messages, *, max_tokens, grammar):
        assert grammar.startswith("root ::= ") and max_tokens == probe.PROBE_MAX_TOKENS
        text = messages[-1]["content"]
        found, entries = known[text.split("Question:\n", 1)[1]]
        if "Context:" not in text:
            return completion(reply([(None, ())] * len(entries)))
        return completion(reply(change(found, entries) if change else entries))

    return chat


def rows(run_dir, name=probe.ANSWERS_FILE):
    return [json.loads(line) for line in (run_dir / name).open()]


def test_selection_is_seeded_spread_and_split_safe(trained):
    settings = config(trained)
    first = probe.prepare(settings, trained, 30)
    assert first.probes == probe.prepare(settings, trained, 30).probes
    slices = {s: [p for p in first.probes if p.slice == s] for s in ("old", "new", "unseen")}
    assert len(slices["old"]) == len(slices["unseen"]) == 6
    assert len({p.probe.kind for p in slices["unseen"]}) >= 4
    other = probe.prepare(settings, trained, 20)
    assert {p.probe.id for p in other.probes} != {p.probe.id for p in first.probes}
    learned = probe.exposure(probe.history(trained, 30))
    recent = first.info["recent_from"]
    nodes = {f.id: f for f in first.graph.facts}
    for chosen in first.probes:
        facts = [nodes[i] for i in chosen.probe.facts]
        assert learned.slice_of(facts, recent) == chosen.slice
        group = learned.held_out if chosen.slice == "unseen" else learned.train
        assert chosen.probe.group in group


def test_right_answers_solve_every_probe(trained):
    settings = config(trained, closed_book=True)
    chat = oracle(probe.prepare(settings, trained, None))
    run_dir, report = probe.run(settings, chat=chat)
    assert report["selection"]["step"] == 30  # the exported step
    everything = report["metrics"]["plain"]["all"]
    assert report["store"]["ok"] and set(report["store"]["operations"]) >= {"about", "search"}
    found = [r for r in rows(run_dir) if r["mode"] == "graph"]
    # The stand-in is right even about facts retrieval alone did not find.
    assert (everything["solved"], everything["parts_correct"], everything["cited"]) == (1, 1, 1)
    assert everything["consistent"] == 1 and everything["causes"] == {}
    assert everything["probes"] == len(found) == len(read_probes(run_dir / probe.PROBES_FILE))
    memory = report["memory"]["all"]
    assert memory["parts_correct"] < 0.2  # only what the graph lacks is rightly unknown
    assert "solved" in probe.format_report(report)


def test_wrong_parts_get_a_cause(trained):
    prepared = probe.prepare(config(trained, kinds=["chain", "holders"]), trained, 30)
    index = FactIndex(prepared.graph)
    chain = next(p.probe for p in prepared.probes if p.probe.kind == "chain")
    answers = probe.resolve(index, chain.parts)
    bundle = ContextBundle.from_graph(prepared.graph, chain.facts)
    good = [(a.value, a.facts) for a in answers]
    bad = [("Nobody", ()), *good[1:]]

    def causes(entries, bundle, **settings):
        scored = probe.score(chain, index, reply(entries), bundle, **settings)
        return [p.get("cause") for p in scored["parts"]], scored["parts"]

    found, parts = causes(bad, bundle)
    assert found[:2] == ["answer", None]
    assert parts[1]["correct"] and not parts[1]["reasoned"]  # right after a wrong step
    assert causes([*good[:-1], (None, ())], ContextBundle.from_graph(prepared.graph, []))[0][
        -1
    ] == ("lookup")
    assert causes([("Nobody", ()), *[(None, ())] * (len(good) - 1)], bundle)[0][1] == "earlier"
    assert causes(bad, bundle, store_right=False)[0][0] == "store"
    broken = probe.score(chain, index, "no json", bundle)
    assert broken["problem"] and {p["cause"] for p in broken["parts"]} == {"format"}

    holders = next(p.probe for p in prepared.probes if p.probe.kind == "holders")
    invented = reply([(["A", "B", "C"], ()), (3, ())])
    scored = probe.score(holders, index, invented, None)["parts"]
    assert not scored[1]["correct"] and scored[1]["consistent"]  # three is what it listed


def test_a_store_that_drops_results_is_caught(trained):
    prepared = probe.prepare(config(trained), trained, 30)
    index = FactIndex(prepared.graph)
    probes = [p.probe for p in prepared.probes]

    class Lossy(MemoryGraphStore):
        def edges(self, *args, **kwargs):
            return super().edges(*args, **kwargs)[1:]

    with MemoryGraphStore(prepared.graph) as store:
        report, right = probe.check_store(store, index, probes, 5)
        assert report["ok"] and all(right.values()) and not report["wrong"]
    with Lossy(prepared.graph) as store:
        report, right = probe.check_store(store, index, probes, 5)
    assert not report["ok"] and not all(right.values())
    assert report["wrong"][0]["query"]["op"] == "about"


def test_store_only_needs_no_model(trained, capsys):
    path = trained.parent / "c.toml"
    path.write_text(
        'name = "s"\nkind = "eval"\n[probe]\nstore = "memory"\nstore_only = true\n'
        f'train_dir = "{trained}"\n'
    )
    assert probe.main([str(path)]) == 0
    assert "store memory: all results right" in capsys.readouterr().out
    assert probe.main([str(path), "--set", "probe.step=99"]) == 2
    assert "no step 99" in capsys.readouterr().err


def test_repeating_a_run_reports_what_changed(trained):
    settings = config(trained)
    prepared = probe.prepare(settings, trained, None)
    target = prepared.probes[0].probe.id

    def forget(found, entries):
        return [("Nobody", ())] * len(entries) if found.id == target else entries

    first, _ = probe.run(settings, chat=oracle(prepared))
    again = replace(config(None, repeat_dir=str(first)), name="q")
    second, report = probe.run(again, chat=oracle(prepared, forget))
    assert report["since"]["changes"]["all"] == {"kept": len(prepared.probes) - 1, "lost": 1}
    assert report["probes"]["repeated"] == len(prepared.probes)
    assert (second / probe.GRAPH_FILE).read_bytes() == (first / probe.GRAPH_FILE).read_bytes()
    with pytest.raises(ConfigError, match="not a finished probe run"):
        probe.run(config(None, repeat_dir=str(trained)), chat=oracle(prepared))
    with pytest.raises(ConfigError, match="needs train_dir"):
        probe.run(config(None), chat=oracle(prepared))


def test_report_says_whether_the_model_comes_from_the_probed_training(trained, tmp_path):
    export = tmp_path / "export"
    export.mkdir()
    gguf = export / "model.gguf"
    assert probe.model_origin(gguf, str(trained), 30)["matches"] is None
    record = export / probe.EXPORT_REPORT
    record.write_text(json.dumps({"train_dir": f"/gpu/runs/finetune/{trained.name}"}))
    origin = probe.model_origin(gguf, str(trained), 30)
    assert (origin["trained_by"], origin["matches"]) == ("t", True)
    assert probe.model_origin(gguf, str(trained), 20)["matches"] is False  # exports step 30
    assert probe.model_origin(gguf, None, 30)["matches"] is False
    # An export of another kept step says so itself.
    record.write_text(json.dumps({"train_dir": f"/gpu/{trained.name}", "step": 20}))
    assert probe.model_origin(gguf, str(trained), 20)["matches"] is True
    assert probe.model_origin(gguf, str(trained), 30)["matches"] is False
    record.write_text(json.dumps({"train_dir": None}))
    origin = probe.model_origin(gguf, str(trained), 30)
    assert "control" in origin["trained_by"] and not origin["matches"]
    settings = config(trained)
    _, report = probe.run(settings, chat=oracle(probe.prepare(settings, trained, None)))
    assert "note:" not in probe.format_report(report)
    text = probe.format_report({**report, "model": origin})
    assert "note: the model comes from no training (control), old and new describe t, step" in text


def test_both_wordings_are_asked_and_compared(trained, tmp_path):
    plain = probe.prepare(config(trained), trained, 30)
    worded = [
        replace(p.probe, parts=tuple(
            replace(part, indirect=f"Reworded: {part.question}") if part.predicate else part
            for part in p.probe.parts))
        for p in plain.probes
    ]  # fmt: skip
    directory = tmp_path / "wordings"
    directory.mkdir()
    write_probes(directory / probe.PROBES_FILE, worded)
    settings = config(trained, wording="both", wordings_dir=str(directory))
    prepared = probe.prepare(settings, trained, None)
    assert {p.probe.id for p in prepared.probes} <= {p.id for p in worded}
    _, report = probe.run(settings, chat=oracle(prepared))
    assert set(report["metrics"]) == {"plain", "indirect"}
    assert report["agreement"] == {"probes": len(prepared.probes), "same_answers": 1}


def test_checkpoints_repeat_some_probes_and_report_errors(trained, tmp_path):
    settings = config(None, repeat_share=0.5)
    known = {}

    def chat(messages, *, max_tokens, grammar):
        return known["chat"](messages, max_tokens=max_tokens, grammar=grammar)

    model = SimpleNamespace(
        chat=chat,
        count_tokens=len,
        placement=SimpleNamespace(to_dict=lambda: {"device": "cpu", "reason": "test"}),
    )
    known["chat"] = oracle(probe.prepare(settings, trained, 20))
    first = probe.probe_checkpoint(settings, trained, 20, model, None)
    assert first["store_ok"] and first["by_slice"]["plain"]["old"]["solved"] == 1
    assert first["changes"] is None
    log = trained / checkpoint_eval.SCORES_FILE
    assert checkpoint_eval.previous_probes(trained) is None
    log.write_text(json.dumps({"probes": first}) + "\n" + json.dumps({"checkpoint_step": 25}))
    previous = checkpoint_eval.previous_probes(trained)
    assert str(previous) == first["dir"]
    before = [p.probe for p in probe.read_earlier(previous).probes]
    known["chat"] = oracle(probe.prepare(settings, trained, 30, earlier=before))
    later = replace(settings, name="p2")  # run directories are named to the second
    second = probe.probe_checkpoint(later, trained, 30, model, previous)
    assert "error" not in second
    assert second["changes"]["all"]["kept"] >= 1
    asked = [r for r in rows(probe.Path(second["dir"]), probe.PROBES_FILE) if r["repeated"]]
    assert len(asked) == second["changes"]["all"]["kept"]
    assert {r["id"] for r in asked} <= {p.id for p in before}
    (tmp_path / "nothing").mkdir()
    failed = probe.probe_checkpoint(settings, tmp_path / "nothing", 5, model, None)
    assert re.match("ExposureError: .*train_data.json", failed["error"])


@pytest.mark.cheetah
def test_probes_on_cheetah(trained, cheetah_server):
    settings = config(trained, store="cheetah", cheetah_port=cheetah_server.port)
    prepared = probe.prepare(settings, trained, None)
    _, report = probe.run(settings, chat=oracle(prepared))
    assert report["store"]["backend"] == "cheetah" and report["store"]["ok"]
    assert set(report["store"]["operations"]) == {"about", "path", "search"}
    assert report["metrics"]["plain"]["all"]["solved"] == 1


@pytest.mark.model
def test_model_replies_follow_the_grammar(trained, reference_inference_config):
    from ragdoll.backends.gguf import GGUFModel

    prepared = probe.prepare(config(trained), trained, 30)
    kinds = {p.probe.kind: p.probe for p in prepared.probes}
    with GGUFModel(replace(reference_inference_config, n_ctx=4096)) as model:
        for found in kinds.values():
            bundle = ContextBundle.from_graph(prepared.graph, found.facts)
            result = model.chat(
                build_probe_messages(found.question(), bundle),
                max_tokens=probe.PROBE_MAX_TOKENS,
                grammar=probe.reply_grammar(found),
            )
            scored = probe.score(found, FactIndex(prepared.graph), result.text, bundle)
            assert scored["problem"] is None
