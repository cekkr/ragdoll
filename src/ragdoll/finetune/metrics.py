"""Scoring one model answer against a dataset record.

Pure functions, no model needed. Metrics (``None`` where not applicable):

    answer_correct     every answer key appears in the answer (case- and
                       whitespace-insensitive) and the answer is not a refusal;
                       a ``yes`` or ``no`` key (KQA Pro verify questions) must be
                       the answer's first word instead (``key_found``).
                       For answerable history records this requires an exact
                       report including sources and citations.
    answer_equivalent  ``answer_correct``, or the answer concludes with another
                       accepted form of the key (``equivalent``): an alias the
                       source dataset lists, a name in EQUIVALENT_NAMES
                       ("United States" for "U.S."), or the number a "how many"
                       question asks for without its unit words. Reported next
                       to ``answer_correct``, which stays the gated metric
    grounded_correct   keyed answer with complete visible citations and ordered
                       steps, or a required refusal. Reject leaks and invalid ids.
    refused            the answer declines (phrases in REFUSAL_PATTERNS)
    refused_with_evidence  refusal rate among answerable prompts showing every required citation
    refusal_correct    with context only: refused exactly when the record is
                       unanswerable
    citation_recall    share of required citations present (a procedure counts
                       as cited when it or any of its steps is cited)
    citation_precision share of cited ids that are relevant (required
                       citations, expected steps, steps of cited procedures)
    invalid_citations  cited ids that are not in the context (all citations in
                       closed-book mode)
    step_recall        share of expected procedure steps cited
    step_order         longest common subsequence of expected and cited step
                       order, divided by the number of expected steps
    context_recall     retrieved and planned modes: share of required citations
                       the final context contains (a retrieval miss caps the
                       answer, whatever the model does)
    parametric_leak    records whose graph changed or withheld a real-world
                       fact (``provenance.params.real_answer``, written by
                       ``ragdoll.dataset.synth``): the answer states the real
                       value although the context shown does not; the model
                       answered from memory instead of the graph (lower is better)

Gold-context history contrasts (``contrast_metrics``):
    paired_exact       fraction of complete pairs with both reports exactly right

Planned mode only (``score_plan``; the model ran the planner on a trace graph):

    first_action_correct the first reply has the trace's first action
                       (``answer`` at once on ``known``, ``query`` otherwise)
    plan_valid         every reply parsed as a plan and no discard was ignored
    query_errors       queries skipped as invalid or repeated, per record
    repeated_queries   queries skipped because they were already run, per record
    extra_rounds       planning rounds run minus the trace's rounds (negative:
                       stopped early)
    found_expected     share of the ids the trace's rounds expect that the
                       model's queries returned

Modes: ``closed_book`` (question only), ``with_context`` (the record's gold
context plus distractors), ``retrieved`` (what the engine retrieved for the
question; citations are checked against that bundle) and ``planned`` (a
``query_trace`` record: the model plans its own queries on the trace graph from
the record's first context, then answers from what it found).

Refusal detection and answer-key matching are deliberately simple string
checks; they are recorded per prediction so a grader (LLM-as-judge, Planned)
can be compared against them.
"""

from __future__ import annotations

import ast
import math
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from ragdoll.code import python_code, run_tests
from ragdoll.context import (
    DO_NOT_KNOW,
    NOT_IN_CONTEXT,
    ContextBundle,
    extract_citations,
    serialize_context,
)
from ragdoll.knowledge import Procedure
from ragdoll.pitfalls import Pitfall, detect
from ragdoll.records import Record

CLOSED_BOOK = "closed_book"
WITH_CONTEXT = "with_context"
RETRIEVED = "retrieved"
PLANNED = "planned"
MODES = (CLOSED_BOOK, WITH_CONTEXT, RETRIEVED, PLANNED)
#: Modes scored against a context the engine assembled (passed to ``score_answer``).
ASSEMBLED = (RETRIEVED, PLANNED)

REFUSAL_PATTERNS = tuple(
    re.compile(p)
    for p in (
        re.escape(NOT_IN_CONTEXT.lower().rstrip(".")),
        re.escape(DO_NOT_KNOW.lower().rstrip(".")),
        r"\bi don'?t know\b",
        r"\b(?:does|do) not (?:contain|include|provide|mention|specify)\b",
        r"\b(?:doesn'?t|don'?t) (?:contain|include|provide|mention|specify)\b",
        r"\bnot (?:in|found in|mentioned in|provided in|available in) the (?:provided )?context\b",
        r"\bno information (?:about|on|regarding)\b",
        r"\b(?:cannot|can'?t|unable to) (?:answer|determine|find)\b",
    )
)


@dataclass(frozen=True)
class Score:
    answer_correct: bool | None
    refused: bool
    refusal_correct: bool | None
    citation_recall: float | None
    citation_precision: float | None
    invalid_citations: int
    step_recall: float | None
    step_order: float | None
    context_recall: float | None = None
    first_action_correct: bool | None = None
    plan_valid: bool | None = None
    query_errors: int | None = None
    extra_rounds: int | None = None
    found_expected: float | None = None
    parametric_leak: bool | None = None
    #: Code records (``score_code``): share of the record's tests the answer's code passes,
    #: whether it passes all of them, and whether it makes no catalogued mistake.
    tests_passed: float | None = None
    code_correct: bool | None = None
    code_entry_point: bool | None = None
    pitfall_free: bool | None = None
    answer_equivalent: bool | None = None
    refused_with_evidence: bool | None = None
    repeated_queries: int | None = None
    grounded_correct: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


#: Answer keys matched as the answer's first word, not anywhere ("no" is in "not").
VERDICT_KEYS = frozenset({"yes", "no"})


def key_found(key: str, norm: str) -> bool:
    """Whether answer key ``key`` is in ``norm`` (a :func:`normalize`-d answer)."""
    key = normalize(key)
    if key in VERDICT_KEYS:
        first = re.match(r"\W*(\w+)", norm)
        return first is not None and first.group(1) == key
    return key in norm


#: Names of one thing, for records whose dataset lists no aliases. Keep it short: a
#: pair belongs here only if no question could ask to tell the two names apart.
EQUIVALENT_NAMES = (
    frozenset({"U.S.", "U.S.A.", "US", "USA", "United States", "United States of America",
               "America"}),
    frozenset({"U.K.", "UK", "United Kingdom"}),
)  # fmt: skip
_BRACKETS_RE = re.compile(r"\s*\[[^\[\]\s]+\]")
_CONCLUSION_RE = re.compile(r"\bthe answer is\b:?\s*", re.IGNORECASE)
_SENTENCE_RE = re.compile(r"(?<=[a-z0-9)\"'][.!?])\s+(?=[A-Z\"'])")
_COUNT_KEY_RE = re.compile(r"(\d[\d,]*)(?:\s+[a-z][a-z' -]*)?", re.IGNORECASE)
_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def conclusion(answer: str) -> str:
    """What an answer ends on: the text after its last "the answer is", else its last sentence."""
    text = " ".join(_BRACKETS_RE.sub("", answer).split())
    parts = _CONCLUSION_RE.split(text)
    return parts[-1] if len(parts) > 1 else _SENTENCE_RE.split(text)[-1]


def _names(name: str, text: str) -> bool:
    """Whether ``text`` holds ``name`` as whole words. Short names ("US") match by case, and
    "South America" does not name America."""
    flags = 0 if len(name.replace(".", "")) <= 3 else re.IGNORECASE
    before = r"(?<!\w)(?<!South )(?<!North )(?<!Latin )(?<!Central )"
    return re.search(rf"{before}{re.escape(name)}(?!\w)", text, flags) is not None


def equivalent(record: Record, key: str, answer: str) -> bool:
    """Whether ``answer`` concludes with another accepted form of answer key ``key``."""
    forms = record.provenance.params.get("key_aliases")
    if isinstance(forms, dict) and any(key_found(f, normalize(answer)) for f in forms.get(key, ())):
        return True
    end = conclusion(answer)
    listed = record.provenance.params.get("answer_aliases")
    aliases = {str(a) for a in listed} if isinstance(listed, (list, tuple)) else set()
    for group in EQUIVALENT_NAMES:
        if key.strip() in group:
            aliases |= group
    # A form the question already states proves nothing.
    if any(_names(a, end) and not _names(a, record.question) for a in aliases):
        return True
    count = _COUNT_KEY_RE.fullmatch(key.strip())
    if count is None or not re.search(r"\bhow (?:many|much)\b", record.question, re.IGNORECASE):
        return False
    numbers = [n.replace(",", "") for n in _NUMBER_RE.findall(end)]
    return numbers == [count.group(1).replace(",", "")]


def is_refusal(text: str) -> bool:
    norm = normalize(text).replace("’", "'")
    return any(p.search(norm) for p in REFUSAL_PATTERNS)


def lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    previous = [0] * (len(b) + 1)
    for x in a:
        current = [0]
        for j, y in enumerate(b, 1):
            current.append(previous[j - 1] + 1 if x == y else max(previous[j], current[-1]))
        previous = current
    return previous[-1]


def _aliased(record: Record) -> bool:
    """Evidence reports and code are scored exactly; other answers may use another name."""
    code = record.trace is not None and record.trace.pattern == "code"
    return record.provenance.generator != "ragdoll.dataset.histories" and not code


def score_answer(
    record: Record, answer: str, *, mode: str, context: ContextBundle | None = None
) -> Score:
    """Score ``answer`` (final text, reasoning removed) for ``record`` in ``mode``.

    ``with_context`` scores against the record's gold context (the context its
    prompt shows: for a trace, the first context plus every expected item); ``retrieved``
    against ``context``, the bundle the engine retrieved (required), so
    invalid citations are those outside what the model was actually shown.
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    if mode in ASSEMBLED and context is None:
        raise ValueError(f"{mode} mode needs the context the model was shown")
    if mode == WITH_CONTEXT:
        bundle = record.gold_context()
    else:
        bundle = context if mode in ASSEMBLED else None
    refused = is_refusal(answer)
    cited = extract_citations(answer)
    norm = normalize(answer)
    answer_correct = None
    if record.answerable and record.answer_keys:
        answer_correct = not refused and all(key_found(k, norm) for k in record.answer_keys)
    # The evidence protocol requires the verdict AND the exact attributed alternatives.
    if record.provenance.generator == "ragdoll.dataset.histories" and record.answerable:
        answer_correct = answer.strip() == record.answer
    same = answer_correct
    if answer_correct is False and not refused and _aliased(record):
        same = all(key_found(k, norm) or equivalent(record, k, answer) for k in record.answer_keys)
    leak = parametric_leak(record, norm, bundle)

    if bundle is None:
        return Score(
            parametric_leak=leak,
            answer_correct=answer_correct,
            answer_equivalent=same,
            refused=refused,
            refusal_correct=None,
            citation_recall=None,
            citation_precision=None,
            invalid_citations=len(cited),
            step_recall=None,
            step_order=None,
        )

    graph = bundle.graph
    citable = bundle.citable_ids()
    steps_of = {
        p.id: [s.id for s in p.steps]
        for p in (graph.node(i) for i in bundle.items)
        if isinstance(p, Procedure)
    }
    cited_set = set(cited)
    recall = None
    if record.citations:
        hits = sum(
            1 for c in record.citations if c in cited_set or cited_set & set(steps_of.get(c, ()))
        )
        recall = hits / len(record.citations)
    relevant = set(record.citations) | set(record.steps)
    for c in record.citations:
        relevant.update(steps_of.get(c, ()))
    precision = len(cited_set & relevant) / len(cited_set) if cited_set else None
    step_recall = step_order = None
    if record.steps:
        cited_steps = [c for c in cited if c in set(record.steps)]
        step_recall = len(set(cited_steps)) / len(record.steps)
        step_order = lcs_length(record.steps, cited_steps) / len(record.steps)
    context_recall = None
    if mode in ASSEMBLED and record.answerable and record.citations:
        context_recall = sum(1 for c in record.citations if c in citable) / len(record.citations)
    invalid = sum(1 for c in cited if c not in citable)
    grounded = answer_correct if record.answerable else refused
    if grounded is not None:
        grounded = grounded and not leak and not invalid
        if record.answerable:
            grounded = grounded and recall == precision == 1 and step_order in (None, 1)
    return Score(
        grounded_correct=grounded,
        answer_correct=answer_correct,
        answer_equivalent=same,
        refused=refused,
        refusal_correct=refused == (not record.answerable),
        citation_recall=recall if record.answerable else None,
        citation_precision=precision if record.answerable else None,
        invalid_citations=invalid,
        step_recall=step_recall,
        step_order=step_order,
        context_recall=context_recall,
        refused_with_evidence=refused
        if record.answerable and record.citations and set(record.citations) <= citable
        else None,
        parametric_leak=leak,
    )


def parametric_leak(record: Record, norm: str, bundle: ContextBundle | None) -> bool | None:
    """Whether a normalized answer states a real value the shown context does not hold."""
    real = record.provenance.params.get("real_answer")
    if not real or not isinstance(real, list):
        return None
    shown = normalize(serialize_context(bundle)) if bundle is not None else ""
    return any(key_found(str(k), norm) and normalize(str(k)) not in shown for k in real)


def score_plan(
    record: Record, rounds: Sequence[Mapping[str, Any]], *, ready: bool = False
) -> dict[str, Any]:
    """Planning metrics of a model's ``rounds`` (``Retrieval.rounds``) on ``record``'s trace."""
    if record.trace is None:
        raise ValueError(f"{record.id}: planned mode needs a query trace")
    trace = record.trace.rounds
    first = rounds[0]["plan"] if rounds else None
    plan_errors = [e for r in rounds for e in r["errors"] if e.startswith("plan:")]
    returned = {i for r in rounds for q in r["queries"] for i in q["ids"]}
    expected = [i for step in trace for i in step.expect]
    return {
        "first_action_correct": (
            trace[0].action == "answer"
            if ready and not rounds
            else first is not None and first["action"] == trace[0].action
        ),
        "plan_valid": not plan_errors,
        "query_errors": sum(len(r["errors"]) for r in rounds) - len(plan_errors),
        "repeated_queries": sum(e.endswith(": already run") for r in rounds for e in r["errors"]),
        "extra_rounds": len(rounds) - len(trace),
        "found_expected": (
            sum(1 for i in expected if i in returned) / len(expected) if expected else None
        ),
    }


METRIC_FIELDS = (
    "answer_correct",
    "grounded_correct",
    "answer_equivalent",
    "refused",
    "refused_with_evidence",
    "refusal_correct",
    "citation_recall",
    "citation_precision",
    "invalid_citations",
    "step_recall",
    "step_order",
    "context_recall",
    "first_action_correct",
    "plan_valid",
    "query_errors",
    "repeated_queries",
    "extra_rounds",
    "found_expected",
    "parametric_leak",
    "tests_passed",
    "code_correct",
    "code_entry_point",
    "pitfall_free",
)


def code_tests(record: Record) -> list[str]:
    """The tests a code record's answer is run against (``provenance.params.tests``).

    Visible and hidden tests alike; only ``assert`` statements. Empty for every
    record that is not a ``code`` trace.
    """
    if record.trace is None or record.trace.pattern != "code":
        return []
    tests = record.provenance.params.get("tests") or []
    return [t for t in tests if isinstance(t, str) and t.startswith("assert ")]


def score_code(
    record: Record,
    answer: str,
    *,
    execute: bool = False,
    timeout: float = 10.0,
    python: str | None = None,
    catalogue: Sequence[Pitfall] = (),
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Code scores of ``answer`` for a ``code`` trace record, and their details.

    Prefer fenced Python. Also accept an entire plain Python answer if
    it compiles and defines the requested top-level function. With
    ``execute``, that Python runs against every test of the record (:func:`ragdoll.code.run_tests`: this
    executes model output); an answer without code passes none. With a
    ``catalogue``, ``pitfall_free`` says whether that code makes none of its mistakes.
    Returns ``({}, {})`` for other records.
    """
    if record.trace is None or record.trace.pattern != "code":
        return {}, {}
    fields: dict[str, Any] = {}
    details: dict[str, Any] = {}
    fenced = python_code(answer)
    code = fenced if fenced is not None else answer
    # Compile without running. ast.parse alone accepts e.g. top-level return.
    try:
        tree = ast.parse(code)
        compile(tree, "<answer>", "exec")
    except (SyntaxError, ValueError, RecursionError, OverflowError):
        fields["code_entry_point"] = False
    else:
        fields["code_entry_point"] = any(
            isinstance(node, ast.FunctionDef)
            and node.name == record.provenance.params.get("entry_point")
            for node in tree.body
        )
    if fenced is None and not fields["code_entry_point"]:
        code = None
    if code:
        details["format"] = "fenced" if fenced is not None else "plain"
    tests = code_tests(record)
    if execute and tests:
        run = run_tests(code, tests, timeout=timeout, python=python) if code else None
        fields["tests_passed"] = run.share if run is not None else 0.0
        fields["code_correct"] = run is not None and run.all_passed
        details["tests"] = run.to_dict() if run is not None else {"error": "no code"}
    if catalogue and code:
        hits = detect(code, catalogue, code=True)
        fields["pitfall_free"] = not hits
        details["pitfalls"] = [h.to_dict() for h in hits]
    return fields, details


def contrast_metrics(rows: Iterable[tuple[Record, str, Score]]) -> dict[str, dict[str, Any]]:
    """Gold-context history diagnostics, separate from the ordinary task counts.

    Both reports must match exactly, including the canonical refusal after a
    withdrawal. Never join sides across projects or count partial pairs.
    """
    families = []
    pairs: dict[tuple[str, str, str], list[tuple[str, bool]]] = defaultdict(list)
    for record, answer, score in rows:
        params = record.provenance.params
        family, pair, side = (params.get(k) for k in ("family", "pair", "side"))
        if family not in ("sources", "users", "revisions") or side not in ("a", "b"):
            continue
        if not isinstance(pair, str) or not pair:
            continue
        families.append((WITH_CONTEXT, family, score))
        pairs[family, record.group, pair].append((side, answer.strip() == record.answer))

    cells = aggregate(families).get(WITH_CONTEXT, {})
    complete: dict[str, list[bool]] = defaultdict(list)
    for (family, _, _), sides in pairs.items():
        if sorted(side for side, _ in sides) == ["a", "b"]:
            exact = all(ok for _, ok in sides)
            complete[family].append(exact)
            complete["all"].append(exact)
    for group, cell in cells.items():
        values = complete[group]
        cell["n_paired_exact"] = len(values)
        cell["paired_exact"] = round(sum(values) / len(values), 4) if values else None
    return cells


#: Metrics that are yes or no for one answer, so their mean is a proportion.
RATE_FIELDS = (
    "refused_with_evidence",
    "grounded_correct",
    "answer_correct",
    "answer_equivalent",
    "refusal_correct",
    "first_action_correct",
    "plan_valid",
)


def wilson(rate: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval of a proportion ``rate`` seen on ``n`` answers."""
    centre = (rate + z * z / (2 * n)) / (1 + z * z / n)
    half = z / (1 + z * z / n) * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n))
    return round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)


def intervals(metrics: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> dict[str, Any]:
    """Per mode, the 95% interval of each :data:`RATE_FIELDS` metric over all records."""
    return {
        mode: {
            name: list(wilson(cell[name], cell[f"n_{name}"]))
            for name in RATE_FIELDS
            if cell.get(name) is not None
        }
        for mode, groups in metrics.items()
        for cell in (groups["all"],)
    }


def aggregate(rows: Iterable[tuple[str, str, Score]]) -> dict[str, dict[str, dict[str, Any]]]:
    """Mean of each metric per mode and task type (plus ``all``), skipping ``None``.

    ``rows`` are ``(mode, task_type, score)``. Booleans average to rates;
    ``invalid_citations`` averages to citations per answer. Each cell also has
    ``n`` (answers) and ``n_<metric>`` (answers the metric applied to).
    """
    buckets: dict[tuple[str, str], list[Score]] = defaultdict(list)
    for mode, task_type, score in rows:
        buckets[(mode, task_type)].append(score)
        buckets[(mode, "all")].append(score)
    result: dict[str, dict[str, dict[str, Any]]] = {}
    for (mode, task_type), scores in sorted(buckets.items()):
        cell: dict[str, Any] = {"n": len(scores)}
        for name in METRIC_FIELDS:
            values = [getattr(s, name) for s in scores if getattr(s, name) is not None]
            cell[name] = round(sum(float(v) for v in values) / len(values), 4) if values else None
            cell[f"n_{name}"] = len(values)
        result.setdefault(mode, {})[task_type] = cell
    return result
