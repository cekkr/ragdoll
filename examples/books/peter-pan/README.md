# Peter Pan, with 524 questions

A whole book as a validation test ([guide and results](../../../docs/READING.md)).

- `peter-pan.txt` is *Peter Pan* by J. M. Barrie, Project Gutenberg eBook #16, unchanged
  (SHA-256 `6b08714281fe38266a756741e4c62915cda7536c2f78cca501f7fd53f3f445ae`). It is in the
  public domain in the USA. Elsewhere, check the law of your country. The Project Gutenberg
  licence at the end of the file applies to this copy.
- `questions.jsonl` holds 524 questions with expected answers, written for ragdoll by Claude
  after reading the book, under the repository's Apache-2.0 licence. Each answer quotes its
  evidence, and the dataset build stops if a quote is not in the book.

**Evaluation only.** Never train on the book or the questions. The 500 `test` questions
measure. The 24 `validation` questions, chosen by hash within each kind, are for
choosing settings.

| Kind | Questions | Asks for |
| --- | ---: | --- |
| `fact` | 234 | one stated detail |
| `explain` | 144 | a reason, a purpose, an explanation |
| `state` | 48 | what holds at a named point of the book |
| `change` | 21 | how something differs between two points |
| `infer` | 23 | two details put together |
| `order` | 13 | which event came first |
| `none` | 41 | something the book does not say; the right answer is a refusal |

A question, one JSON object per line:

```json
{"id": "pp-001", "split": "test", "kind": "fact", "question": "…", "answer": "…",
 "keys": [["seven", "7"]], "evidence": ["words copied from the book"]}
```

`keys` lists what a right answer must contain, each with its accepted forms. They give a
rough score. The judge model's score is the one to read.
