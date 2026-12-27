# Learning from attributed evidence

RAGdoll can remember an explicit statement immediately, compare it with other
accounts, and reconstruct what was known at an earlier time. The owner chooses
which publications to trust. Model training uses fictional examples of these
decisions. User statements stay in a private local journal.

## Try it locally

After the [normal inference setup](../README.md), run

```sh
.venv/bin/python -m ragdoll.engine.chat configs/history-engine.toml
```

The example imports a [fictional field report](../examples/history-study.md).
Try these lines in one session.

```text
:learn My favorite color is green.
What is my favorite color?
:learn {"statement":"The route of Atlas is North.","context":"pilot","effective":"2024-01-03"}
What is my route of Atlas in pilot?
What is the route of Atlas in pilot?
What was the route of Atlas in pilot as of 2024-01-15?
```

The personal answer is North. The comparison prefers the high-priority field
report's East and cites both accounts. On January 15 the report did not yet
apply. Questions alone never write a claim. Use a fresh journal path for a
fresh example. A second session using the same path can see earlier writes.

Use the ID printed after saving North in place of `PREVIOUS_ID` in the next
example. The replacement and the original stay linked.

```text
:learn {"subject":"Atlas","predicate":"route","value":"West","context":"pilot","effective":"2024-04-01","action":"change","replaces":"PREVIOUS_ID"}
:recall {"subject":"Atlas","predicate":"route","context":"pilot","view":"personal","history":true}
```

## Looking up a claim in another language

With the [WordNet files and language settings](REASONING.md#wordnet-and-learned-words),
a simple attribute question can use a different language from a saved claim.
For example, set `retrieval.query_language=spa` and `retrieval.graph_language=eng`.
Save `{"subject":"Torvale","predicate":"population","value":"8231","effective":"2024-01-01"}`
with `:learn`, then ask “¿Cuál es la población de Torvale?”

The languages are needed here because a claim is read by its exact key. Only a single predicate is translated, with an aligned reviewed label or
one noun sense, one target term and one sense for that term. Keep the
subject unchanged. Writes, explicit filters and dated or personal requests
continue to use the original keys. The journal applies the same actor,
visibility, time and priority rules and returns the usual evidence report.
Lexical search alternatives never enter the journal comparison.

## Choosing evidence

A topic has a subject, a predicate and a context (default `general`). Matching
folds case and normalizes whitespace. Use the same names, units and context
for comparable claims. Values are compared literally. Distinct scopes, such
as pilot and production, never silently merge.

| View | Visible accounts |
| --- | --- |
| `personal` | Only this user's statements, including ones they shared |
| `shared` | Documents and explicitly shared statements |
| `compare` (default) | Both, with the current user's role assigned at read time |

When the question asks about *my* preference, RAGdoll uses the personal view.
A comparison ranks operator-approved `high` publications first, then
`reviewed` sources, then the current user's own account. Personal reports
express that user's position. Other users' claims and `unverified` documents
are attributed and can expose a disagreement. They cannot establish a
preferred value alone. Matching curated KG facts participate as reviewed
snapshots only for current, general comparisons. Undated facts supply no
historical evidence.

| Status | Meaning |
| --- | --- |
| `unknown` | No active evidence in scope |
| `unverified` | Only unverified or peer reports |
| `reported` | One deciding origin with no disagreement |
| `corroborated` | At least two distinct deciding origins agree and there is no dissent |
| `disputed` | The highest tier agrees and a lower tier disagrees |
| `conflict` | The highest deciding tier disagrees, so no winner is selected |

The answer retains opposing values with citations. Duplicate reports, a
majority vote and newer publication dates cannot break ties. Treat syndicated
copies as one `origin`. Distinct identifiers alone cannot prove independence.
Review the original text, study quality, applicable population, date,
corrections and conflicts of interest when setting priority. Journal
prestige alone cannot establish truth.

## Timing, changes and corrections

- `effective` is when an assertion applies, defaulting to the current UTC
  date for user input. The server stamps `recorded` when it first sees it.
- `as_of` selects effective time and `known_on` limits receipt time.
  Both default to now. Use `YYYY-MM-DD` or a UTC timestamp such as
  `2026-03-02T09:05:00Z`. An effective date starts at midnight. A date
  filter includes its whole UTC day. A late correction can change the
  historical conclusion without changing what was known at the time.
- `assert` adds an independent assertion. `change` replaces a live claim from
  its effective time forward. `correct` fixes an error at the original
  effective time. `retract` withdraws a claim. Supply the withdrawn value as
  `value` for the audit record. Revisions require `replaces` and the same
  source, visibility, role and topic. Reuse `shared: true` for a shared revision.
  Replaying an identical write returns the same ID. A second different
  revision of a retired ID fails. History is append-only, including withdrawals.
- `history: true` includes the timeline in the answer. The structured
  `evidence` response includes all eligible records, their source quotations,
  active IDs, the basis for the decision, the preferred value or null, and
  the reason. A retraction does not erase the old statement.

## Users and API

The [example config](../configs/history-engine.toml) assigns the local CLI to
`alex`. Over HTTP the owner uses the bearer token named by `serve.token_env`.
Each additional `[[learning.users]]` entry names a distinct account and token
environment variable. Set independent secrets of at least 16 characters for
`RAGDOLL_API_TOKEN` and `RAGDOLL_SAM_TOKEN` before running

```sh
.venv/bin/python -m ragdoll.engine.serve configs/history-engine.toml
```

All endpoints require authentication when learning is enabled. Keep the
service on loopback or use a TLS proxy. The caller cannot supply an actor,
priority or receipt time. For example, Sam can share a report and Alex can
request a comparison.

```sh
curl -s localhost:8765/v1/learn -H "Authorization: Bearer $RAGDOLL_SAM_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"subject":"Atlas","predicate":"route","value":"South","context":"pilot","effective":"2024-01-20","shared":true}'
curl -s localhost:8765/v1/answer -H "Authorization: Bearer $RAGDOLL_API_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"question":"Which route?","evidence":{"subject":"Atlas","predicate":"route","context":"pilot","view":"compare","as_of":"2024-05-01"}}'
```

An explicit `evidence` object controls the comparison regardless of question
wording. Without it, automatic matching supports direct forms such as
`What is X?`, `What is my favorite color?` and `What is the route of Atlas in pilot?`.
Use `:recall` or the explicit object for ambiguous names and complex wording.
Other questions use the ordinary retrieval and planner path. Those answers
do not have the same conflict guarantees. Manually entered claims accept a
single plain-text value up to 240 characters. Use `quote` for the original
wording or `statement` for the simple English forms shown above.

## Publications and documents

Configure local UTF-8 files with `[[learning.documents]]`. Each needs
`path`, `origin` and `licence`. Default priority is `unverified`. A document
cannot award itself a higher rank. Pin the approved file's `sha256` for
`reviewed` or `high`. Compute it with `shasum -a 256 FILE`. This checks the
edition, not the author's identity or the validity of the conclusions.

For a text or Markdown file, use dated sentences or explicit claim lines.

```text
2024-02-01 (pilot): The route of Atlas is East.
Claim: {"subject":"Atlas","predicate":"route","context":"winter","value":"West","effective":"2024-03-01"}
```

For an original article, leave its text intact. Add `annotations` (a JSON
file path) and `annotations_sha256` to the document config. The JSON is an
array of dated claims, each with a single-line `quote` occurring exactly
once in the publication and containing the value. For example

```json
[{"subject":"Atlas","predicate":"route","context":"pilot","value":"East","effective":"2024-02-01","quote":"The route of Atlas is East."}]
```

The source reference includes the file name, line and digest. Startup and
`:refresh` import the configured files in a transaction. A changed pin,
missing quote or malformed claim rejects the batch. To approve a new edition,
update the pins after review and reopen the service. An additional process
using the same journal can import while the server runs. Old evidence
persists even if a file is removed. Use explicit revisions to retire claims.
Ordinary `engine.documents` remain searchable excerpts and procedures.
Unstructured prose does not automatically become verified knowledge.

## Storage and limits

The example keeps SQLite under `runs/private/` with mode 0600. It contains
plaintext. Restrict filesystem access, keep stable account IDs, protect
backups, obtain consent and set a retention policy before using private
material. Never reuse an account ID for a different person. The journal
is separate from the shared graph, raw graph queries and training data.
Learning sessions log request metadata only. Avoid putting private content
in the shared KG, shared documents, command-line arguments or a token.

Each origin has a 64-entry limit per topic and visibility. This is a
small local deployment. Protect the service against excessive writes.
The complete eligible history becomes a request-local graph context.
If it exceeds the model budget, code produces the report directly.
Otherwise the model sees the same serialized format as training. Only a
response matching the complete policy report is accepted. The API reports
`matched`, `replaced` or `over_budget` in `evidence.generation`. This protects
the decision from a generated misquotation. It cannot catch dishonest
sources, incorrect annotations, hidden dependencies or a mistaken policy.
The [paired evidence experiment](FINETUNE.md#paired-evidence-experiment)
measures how often the raw model follows these rules before the check.
The [original experiment](FINETUNE.md#dated-evidence-experiment) includes
a separate live test of the fallback.
