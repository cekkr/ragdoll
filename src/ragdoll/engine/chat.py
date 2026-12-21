"""Interactive question session on the local engine.

    python -m ragdoll.engine.chat CONFIG [--trace] [--verbose]

Loads the model and the graph store once (``kind = "engine"`` config, see
:func:`ragdoll.engine.service.open_service`), then answers one question per
input line until end of input or ``:quit``. Only explicit :learn commands persist statements
with [learning] enabled. Each answer is printed with its cited sources.

Commands: ``:trace`` toggles printing the retrieval and planning trace,
``:help`` lists commands, ``:quit`` (or ``:q``, Ctrl-D) ends the session.

Every session gets a run directory ``runs/engine/<UTC>-<name>/`` with
``run.json`` and ``requests.jsonl`` (one line per question: answer, sources,
timings, prompt sizes and the full trace, or metadata only with learning). Exit status: 0 ended normally, 2
config, graph, store or model error.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import TextIO

from ragdoll.engine.answer import format_answer
from ragdoll.engine.service import EngineService

PROMPT = "question> "
HELP = ":refresh  import configured documents\n:learn JSON or statement  save a dated claim\n:recall JSON  compare evidence\n:trace  toggle the retrieval trace\n:help   show this help\n:quit   end the session"


def format_trace(retrieval: dict) -> str:
    """Compact trace: graph queries run, planning rounds and context size."""
    lines = []
    for entry in retrieval["trace"]:
        query = json.dumps(entry["query"], ensure_ascii=False)
        lines.append(f"  query {query} -> {len(entry['ids'])} ids")
    for entry in retrieval["rounds"]:
        plan = json.dumps(entry["plan"], ensure_ascii=False) if entry["plan"] else "(invalid)"
        lines.append(
            f"  round {entry['round']}: {plan}; new items {entry['new_items'] or '-'}; "
            f"prompt {entry['prompt_tokens']} tokens"
        )
        lines.extend(f"    error: {error}" for error in entry["errors"])
    lines.append(f"  context: {retrieval['context_tokens']} tokens, skipped {retrieval['skipped']}")
    return "\n".join(lines)


def run_session(
    service: EngineService,
    lines: Iterable[str],
    out: TextIO,
    *,
    trace: bool = False,
) -> int:
    """Answer each question in ``lines``; returns the number of questions answered."""
    answered = 0
    for line in lines:
        text = line.strip()
        if text in (":quit", ":q"):
            break
        if text == ":help":
            out.write(HELP + "\n")
        elif text == ":trace":
            trace = not trace
            out.write(f"trace {'on' if trace else 'off'}\n")
        elif text == ":refresh":
            try:
                service.refresh()
                out.write("documents imported\n")
            except (OSError, ValueError) as exc:
                out.write(f"error: {exc}\n")
        elif text.startswith((":learn ", ":recall ")):
            try:
                cmd, raw = text.split(" ", 1)
                data = (
                    {"statement": raw}
                    if cmd == ":learn" and not raw.lstrip().startswith("{")
                    else json.loads(raw)
                )
                if not isinstance(data, dict):
                    raise ValueError("expected a JSON object")  # noqa: TRY004
                if cmd == ":learn":
                    out.write(f"saved [{service.learn(data)}]\n")
                else:
                    served = service.answer("Compare evidence", evidence=data)
                    out.write(format_answer(served.answer) + "\n")
                    answered += 1
            except ValueError as exc:
                out.write(f"error: {exc}\n")
        elif text.startswith(":"):
            out.write(f"unknown command {text}; :help lists commands\n")
        elif text:
            try:
                served = service.answer(text)
            except ValueError as exc:
                out.write(f"error: {exc}\n")
            else:
                answered += 1
                out.write(format_answer(served.answer) + "\n")
                if trace:
                    out.write(format_trace(served.answer.retrieval.to_dict()) + "\n")
        out.flush()
    return answered


def prompt_lines() -> Iterator[str]:
    """Lines typed at the terminal, with line editing where available."""
    try:
        import readline  # noqa: F401  (enables history and editing for input())
    except ImportError:  # pragma: no cover - not on every platform
        pass
    while True:
        try:
            yield input(PROMPT)
        except EOFError:
            print()
            return


def main(argv: list[str] | None = None) -> int:
    from ragdoll.config import ConfigError, add_override_argument, load_run_config
    from ragdoll.engine.service import SERVICE_ERRORS, open_service
    from ragdoll.runs import create_run_dir

    parser = argparse.ArgumentParser(
        prog="python -m ragdoll.engine.chat",
        description="Ask the knowledge graph questions, one per line.",
    )
    parser.add_argument("config", type=Path)
    add_override_argument(parser)
    parser.add_argument("--trace", action="store_true", help="print the retrieval trace")
    parser.add_argument("--verbose", action="store_true", help="show llama.cpp logs")
    args = parser.parse_args(argv)
    try:
        config = load_run_config(args.config, args.overrides)
        if config.kind != "engine":
            raise ConfigError('the chat session needs kind = "engine"')
        print("loading the model and the graph...", file=sys.stderr)
        run_dir = create_run_dir(config)
        with open_service(config, run_dir=run_dir, verbose=args.verbose) as service:
            print(
                f"graph {service.graph.get('kg_id')} {service.graph.get('version')}; "
                f"requests are logged to {service.log_path}; :help lists commands",
                file=sys.stderr,
            )
            lines = prompt_lines() if sys.stdin.isatty() else sys.stdin
            run_session(service, lines, sys.stdout, trace=args.trace)
    except SERVICE_ERRORS as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print(file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
