"""Smoke test of local GGUF inference.

    python -m ragdoll.smoke [CONFIG]      # default: configs/gguf-smoke.toml

Loads the model named by the run config (by default the quantized reference
model), runs a few fixed chat requests, and writes ``run.json`` and
``smoke.json`` into a new run directory (see ragdoll.runs). The checks are
deliberately coarse: they prove that the architecture loads, the chat template
renders, thinking mode can be switched off and on, and a fact given in the
prompt context is used in the answer. They are not an evaluation.

Exit status: 0 if every check passed, 1 if a check failed, 2 on a load or
configuration error.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ragdoll import paths
from ragdoll.backends.gguf import (
    VERIFIED_ARCHITECTURES,
    BackendUnavailableError,
    GGUFModel,
    ModelLoadError,
)
from ragdoll.config import ConfigError, RunConfig, add_override_argument, load_run_config
from ragdoll.runs import create_run_dir, write_json

DEFAULT_CONFIG = paths.REPO_ROOT / "configs" / "gguf-smoke.toml"

#: Context with a made-up fact, so the answer cannot come from pretraining.
GROUNDING_CONTEXT = (
    "[doc:valve-manual#3] The Zorvex-7 relief valve opens when inlet pressure reaches 42 kPa. "
    "It closes again below 35 kPa."
)
SYSTEM_PROMPT = (
    "Answer using only the provided context. Cite the source id in square brackets. "
    "If the context does not contain the answer, say that it is not in the context."
)


def _grounded_messages(question: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{GROUNDING_CONTEXT}\n\nQuestion: {question}"},
    ]


#: (name, messages, chat() overrides, check on the Completion, check description)
CASES: list[tuple[str, list[dict[str, str]], dict[str, Any], Callable[..., bool], str]] = [
    (
        "grounded_fact",
        _grounded_messages("At what inlet pressure does the Zorvex-7 valve open?"),
        {"enable_thinking": False},
        lambda c: "42" in c.text and c.reasoning is None,
        "answer contains '42' and no reasoning block",
    ),
    (
        "insufficient_context",
        _grounded_messages("Who manufactures the Zorvex-7 valve?"),
        {"enable_thinking": False},
        lambda c: bool(c.text) and c.finish_reason == "stop",
        "non-empty answer that ends normally (wording is recorded, not graded)",
    ),
    (
        "thinking_mode",
        _grounded_messages("Above which pressure is the valve open, and below which closed?"),
        # Greedy decoding makes the reasoning long (often > 1000 tokens), so this
        # case only checks that the block opens; the answer itself is not graded.
        {"enable_thinking": True, "max_tokens": 256},
        lambda c: c.reasoning is not None and c.prompt.endswith("<think>\n"),
        "prompt opens a reasoning block and the reply is parsed as reasoning",
    ),
]


def run(config: RunConfig, *, verbose: bool = False) -> int:
    started = time.perf_counter()
    with GGUFModel(config.inference, seed=config.seed, verbose=verbose) as model:
        load_s = time.perf_counter() - started
        run_dir = create_run_dir(config)  # after loading: no run dir for a missing model
        print(f"run directory: {run_dir}")
        arch = model.architecture
        print(f"loaded {model.path.name} ({arch}) in {load_s:.1f} s")
        report: dict[str, Any] = {
            "architecture": arch,
            "architecture_verified": arch in VERIFIED_ARCHITECTURES,
            "load_seconds": round(load_s, 3),
            "cases": [],
        }
        ok = report["architecture_verified"]
        for name, messages, overrides, check, expectation in CASES:
            t0 = time.perf_counter()
            completion = model.chat(messages, **overrides)
            seconds = time.perf_counter() - t0
            passed = bool(check(completion))
            ok = ok and passed
            report["cases"].append(
                {
                    "name": name,
                    "passed": passed,
                    "expectation": expectation,
                    "overrides": overrides,
                    "seconds": round(seconds, 3),
                    "tokens_per_second": round(completion.completion_tokens / seconds, 2)
                    if seconds > 0
                    else None,
                    "completion": asdict(completion),
                }
            )
            status = "PASS" if passed else "FAIL"
            print(f"[{status}] {name}: {completion.text[:200]!r}")
            print(
                f"       {completion.prompt_tokens} prompt + {completion.completion_tokens} "
                f"generated tokens in {seconds:.1f} s ({completion.finish_reason})"
            )
    report["passed"] = ok
    write_json(run_dir / "smoke.json", report)
    print(f"{'all checks passed' if ok else 'CHECKS FAILED'}; report: {run_dir / 'smoke.json'}")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ragdoll.smoke", description="Smoke test of local GGUF inference."
    )
    parser.add_argument("config", nargs="?", type=Path, default=DEFAULT_CONFIG)
    add_override_argument(parser)
    parser.add_argument("--verbose", action="store_true", help="show llama.cpp logs")
    args = parser.parse_args(argv)
    try:
        config = load_run_config(args.config, args.overrides)
        return run(config, verbose=args.verbose)
    except (ConfigError, ModelLoadError, BackendUnavailableError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
