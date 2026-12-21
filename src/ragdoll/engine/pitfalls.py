"""Maintain a pitfall catalogue: the engine's memory of classic mistakes.

    python -m ragdoll.engine.pitfalls list CATALOGUE
    python -m ragdoll.engine.pitfalls validate CATALOGUE
    python -m ragdoll.engine.pitfalls check CATALOGUE [FILE ...]     (stdin without FILE)
    python -m ragdoll.engine.pitfalls add CATALOGUE --name NAME --applies-to TEXT \\
        --mistake TEXT --fix TEXT --pattern REGEX --wrong CODE --right CODE \\
        [--risk REGEX] [--id ID] [--out FILE]

A catalogue is a knowledge-graph JSON file of ``pitfall`` entities
(:mod:`ragdoll.pitfalls`; example: ``examples/pitfalls/python-pitfalls.json``)
that ``[engine] pitfalls`` merges into the engine graph. Facts stay in the
graph, so a mistake found in production — a reviewed request whose code went
wrong (``python -m ragdoll.dataset.requests --reason pitfall`` lists the ones
the engine already caught) — becomes a pitfall here, and every engine started
on the catalogue looks it up (retrieval and planning find its facts) and,
with ``[pitfalls] check``, intercepts it, with no retraining.

``add`` refuses a pitfall unless the whole catalogue stays sound
(:func:`ragdoll.pitfalls.catalogue_problems`): its pattern catches ``--wrong``
and spares ``--right`` and every right example already there, and the other
patterns spare ``--right``. In ``--wrong``/``--right`` the two characters
``\\n`` stand for a line break. The file is replaced atomically with the
version raised by one; running engines read catalogues at start, so restart
them. ``check`` prints the pitfalls found in Python code (whole files, or the
fenced blocks of an answer with ``--answer``).

Exit status: 0 done (``check``: no pitfall found), 1 ``check`` found pitfalls
or ``validate`` found problems, 2 bad input or a refused pitfall.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from ragdoll.knowledge import KnowledgeGraphError, load_kg, save_kg
from ragdoll.pitfalls import (
    APPLIES,
    FIX,
    PitfallError,
    add_pitfall,
    catalogue_problems,
    detect,
    pitfalls,
)


def _save_atomic(kg, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(fd)
    try:
        save_kg(kg, tmp)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ragdoll.engine.pitfalls",
        description="List, validate, check against or extend a pitfall catalogue.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("list", "validate"):
        sub.add_parser(name).add_argument("catalogue", type=Path)
    check = sub.add_parser("check")
    check.add_argument("catalogue", type=Path)
    check.add_argument("files", type=Path, nargs="*")
    check.add_argument(
        "--answer", action="store_true", help="read fenced Python blocks, not whole files"
    )
    add = sub.add_parser("add")
    add.add_argument("catalogue", type=Path)
    add.add_argument("--name", required=True)
    add.add_argument("--applies-to", required=True)
    add.add_argument("--mistake", required=True)
    add.add_argument("--fix", required=True)
    add.add_argument("--pattern", required=True, help="detection pattern (Python regex)")
    add.add_argument("--wrong", required=True, help="code that makes the mistake")
    add.add_argument("--right", required=True, help="the same code done right")
    add.add_argument("--risk", help="risk pattern: the construct the mistake lives in")
    add.add_argument("--id", dest="pitfall_id", help="entity id (default pit-<name slug>)")
    add.add_argument("--out", type=Path, help="write here instead of replacing CATALOGUE")
    args = parser.parse_args(argv)

    try:
        kg = load_kg(args.catalogue)
    except (OSError, KnowledgeGraphError, ValueError) as exc:
        print(f"error: {args.catalogue}: {exc}", file=sys.stderr)
        return 2

    if args.command == "validate":
        problems = catalogue_problems(kg)
        for problem in problems:
            print(problem)
        print(f"{args.catalogue}: {'ok' if not problems else f'{len(problems)} problem(s)'}")
        return 1 if problems else 0

    try:
        catalogue = pitfalls(kg)
    except PitfallError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.command == "list":
        for pitfall in catalogue:
            print(f"{pitfall.id}: {pitfall.name} ({pitfall.values[APPLIES]})")
            print(f"    fix: {pitfall.values[FIX]}")
        print(f"{len(catalogue)} pitfalls in {kg.id} version {kg.version}")
        return 0

    if args.command == "check":
        sources = [(str(f), f.read_text(encoding="utf-8")) for f in args.files] or [
            ("<stdin>", sys.stdin.read())
        ]
        found = 0
        for name, text in sources:
            for hit in detect(text, catalogue, code=not args.answer):
                found += 1
                print(json.dumps({"file": name, **hit.to_dict()}, ensure_ascii=False))
        return 1 if found else 0

    try:
        new = add_pitfall(
            kg,
            name=args.name,
            applies_to=args.applies_to,
            mistake=args.mistake,
            fix=args.fix,
            detection=args.pattern,
            wrong=args.wrong,
            right=args.right,
            risk=args.risk,
            pitfall_id=args.pitfall_id,
        )
    except PitfallError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    out = args.out or args.catalogue
    _save_atomic(new, out)
    added = next(e for e in new.entities if e not in kg.entities)
    print(f"added {added.id} to {out} (version {new.version}); restart engines that use it")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
