from __future__ import annotations

import io

from ragdoll.engine import chat
from ragdoll.engine.service import open_service


def test_session_answers_lines_and_commands(toy_engine_config, citing_chat):
    out = io.StringIO()
    lines = [
        "What happens if Pump P2 trips?",
        "",
        ":help",
        ":trace",
        "What is the opening pressure of Zorvex-7 relief valve?",
        ":bogus",
        ":quit",
        "never asked",
    ]
    with open_service(toy_engine_config, chat=citing_chat) as service:
        answered = chat.run_session(service, lines, out)
        assert service.requests == 2
    text = out.getvalue()
    assert answered == 2
    assert text.count("context: ") >= 2
    assert ":trace  toggle" in text
    assert "trace on" in text
    assert '  query {"op": "search"' in text
    assert "unknown command :bogus" in text
    assert "never asked" not in text


def test_format_answer_lists_sources(toy_engine_config, citing_chat):
    with open_service(toy_engine_config, chat=citing_chat) as service:
        served = service.answer("What is the opening pressure of Zorvex-7 relief valve?")
    text = chat.format_answer(served.answer)
    assert text.startswith("See [f-zorvex7-open].")
    assert "[f-zorvex7-open] " in text.splitlines()[2]


def test_cli_needs_an_engine_config(tmp_path, capsys):
    config = tmp_path / "e.toml"
    config.write_text('name = "e"\nkind = "smoke"\n')
    assert chat.main([str(config)]) == 2
    assert 'needs kind = "engine"' in capsys.readouterr().err
