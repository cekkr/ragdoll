What you're looking for is more advanced than conventional RAG (Retrieval-Augmented Generation). You want to train an LLM to use its parameters primarily as a **reasoning, investigation and knowledge-orchestration engine**, rather than as a knowledge repository.

The model should learn to:

- Identify what information is missing to answer a question.
- Decompose complex questions into elementary questions.
- Generate queries for an external knowledge system.
- Interpret retrieved information and identify missing relationships.
- Recursively formulate additional questions.
- Draw conclusions from retrieved evidence.
- Recognize when there is insufficient or contradictory information.

This falls within several overlapping research areas: **Agentic RAG, multi-hop question answering, iterative retrieval, question decomposition, knowledge graph reasoning and retrieval-augmented reinforcement learning.**

The most important distinction is that you need datasets containing the **knowledge acquisition process**, not just questions paired with correct answers.

## **1. Best existing datasets**

I would prioritize the following datasets according to their suitability for your particular architecture, rather than their popularity as generic RAG benchmarks.

| Dataset            | Size                               | What it teaches                        | Relevance |
| ------------------ | ---------------------------------- | -------------------------------------- | --------- |
| BREAK / QDMR       | 83,978                             | Question decomposition                 | Very high |
| KQA Pro            | \~120,000                          | Knowledge graph reasoning              | Very high |
| AgentSim MultiHop  | 1,490 SFT + 2,980 preference pairs | Iterative information acquisition      | Very high |
| MuSiQue            | \~25,000                           | Dependent multi-hop reasoning          | Very high |
| GrailQA            | 64,331                             | Semantic queries and generalization    | Very high |
| ASQ                | Multiple trace collections         | Adaptive search strategies             | Very high |
| Tool Reasoning SFT | 156,381                            | Multi-turn retrieval and tool use      | Very high |
| ProofWriter        | Multiple configurations            | Logical deductions from facts          | High      |
| QReCC              | \~81,000                           | Contextual question reformulation      | High      |
| HotpotQA           | \~113,000                          | Combining multiple information sources | High      |

### **1.1 BREAK / QDMR — Question decomposition**

[GitHub repository](https://github.com/allenai/Break?utm_source=chatgpt.com) · [Project website](https://allenai.github.io/Break/?utm_source=chatgpt.com)

Probably the best foundational dataset for teaching a model **how to ask questions**.

It contains 83,978 human-annotated questions decomposed into elementary operations, including references to previous operations. These decompositions can be represented as directed acyclic graphs.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://allenai.github.io\&sz=32)

BREAK+2



An illustrative training example:

**Input:**

> Which country has the highest population among countries bordering Germany?

**Expected decomposition:**

```
[
  {"id": 1, "query": "Countries bordering Germany"},
  {"id": 2, "query": "Population of each country in #1"},
  {"id": 3, "operation": "maximum", "input": "#2"},
  {"id": 4, "operation": "resolve_entity", "input": "#3"}
]
```

This is particularly valuable because the model learns the structure of the problem independently of its factual knowledge.

It also teaches operations such as selection, filtering, projection, aggregation, intersection, comparison and sorting.

### **1.2 KQA Pro — Knowledge graph interaction**

[Hugging Face dataset](https://huggingface.co/datasets/drt/kqa_pro?utm_source=chatgpt.com) · [GitHub repository](https://github.com/shijx12/KQAPro_Baselines?utm_source=chatgpt.com)

For your previously described architecture, where a lightweight LLM interacts with a graph-based knowledge engine, this could be the **single most useful structured dataset**.

KQA Pro provides approximately 120,000 questions with corresponding SPARQL queries and executable compositional programs using a language called KoPL.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://aclanthology.org\&sz=32)

aclanthology.org+1



An example of its approach:

**Question**

Which physicists were born in Germany and received a Nobel Prize?

SELECT

Find entities belonging to the physicist class.

FILTER A

Birth country = Germany

FILTER B

Award = Nobel Prize

INTERSECTION

Return entities satisfying both conditions.

The advantage is that you could translate its KoPL programs into your own graph engine's API calls.

Instead of teaching the LLM the identity of Nobel Prize winners, you teach it how to discover them.

### **1.3 MuSiQue — Recursive question generation**

[Official paper and dataset](https://aclanthology.org/2022.tacl-1.31/?utm_source=chatgpt.com) · [Hugging Face](https://huggingface.co/datasets/bdsaglam/musique?utm_source=chatgpt.com)

Approximately 25,000 complex questions involving two to four dependent reasoning steps.

MuSiQue was specifically designed to reduce the ability of models to bypass intermediate reasoning steps and directly predict answers.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://aclanthology.org\&sz=32)

aclanthology.org



For example:

```
Q: What is the currency of the country where
   the inventor of the World Wide Web was born?

Query 1: Who invented the World Wide Web?
Result: Tim Berners-Lee

Query 2: Where was Tim Berners-Lee born?
Result: London

Query 3: Which country contains London?
Result: United Kingdom

Query 4: What currency does the United Kingdom use?
Result: Pound sterling

Conclusion: Pound sterling
```

The example illustrates an important training objective: **the next question depends on the answer to the previous one.**

Unlike BREAK, which mainly teaches decomposition, MuSiQue can be transformed into interactive retrieval conversations.

### **1.4 AgentSim — Complete agent reasoning trajectories**

[GitHub repository](https://github.com/searchsim-org/sigir26-agentsim?utm_source=chatgpt.com) · [MultiHop dataset](https://huggingface.co/datasets/searchsim/agentsim-atc-multihop?utm_source=chatgpt.com)

A particularly relevant 2026 project.

Its multi-hop dataset includes:

- 1,490 accepted supervised fine-tuning trajectories.
- 2,980 step-level DPO preference pairs.
- Questions sourced from five multi-hop QA datasets.
- An explicit policy requiring search before answering.

It also provides an open-source framework for generating and validating new agent trajectories over your own document collection.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

SIGIR 2026 · GitHub+1



The existing dataset is relatively small, but the generation framework is potentially more valuable than the dataset itself.

### **1.5 GrailQA — Semantic abstraction and generalization**

[GitHub repository](https://github.com/dki-lab/GrailQA?utm_source=chatgpt.com) · [Project website](https://dki-lab.github.io/GrailQA/?utm_source=chatgpt.com)

64,331 questions associated with logical representations, including SPARQL and S-expressions.

Its distinguishing feature is that it explicitly addresses:

- Generalization to unfamiliar entities.
- Generalization to new combinations of relationships.
- Zero-shot generalization.&#x20;

  [image](https://www.google.com/s2/favicons?domain=https://dki-lab.github.io\&sz=32)

  dki-lab.github.io



This would be particularly useful for standardizing words used in graph associations.

For example, the model should understand that:

```
Who created X?
Who invented X?
Who was responsible for the invention of X?
```

Depending on the context and available graph schema, these might map to a common semantic relationship:

```
{
  "entity": "X",
  "relation": "invented_by",
  "target": "?"
}
```

### **1.6 ASQ — Agentic Search Queryset**

[GitHub repository and dataset](https://github.com/fpezzuti/ASQ?utm_source=chatgpt.com)

Published in November 2026, ASQ records the search behavior of retrieval-augmented AI agents, including intermediate queries, retrieved documents, query reformulations and unsuccessful searches.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://journals.plos.org\&sz=32)

PLOS+1



It is particularly interesting because it includes behavior generated by different models, including Qwen 3B, 7B and 14B configurations.

You could use these traces to teach a smaller model when to:

- Reformulate an unsuccessful question.
- Change its investigation strategy.
- Request additional evidence.
- Abandon an unproductive reasoning branch.

The unsuccessful trajectories would need to be filtered or labeled appropriately rather than directly imitated.

### **1.7 Tool Reasoning SFT — Large-scale agent trajectories**

[Hugging Face dataset](https://huggingface.co/datasets/AmanPriyanshu/tool-reasoning-sft-RESEARCH-rlvr-env-retrieval-source?utm_source=chatgpt.com)

Contains 156,381 multi-turn agentic retrieval trajectories, according to its dataset card.

The data represents models interacting with retrieval systems, opening documents and grounding final answers in relevant passages.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://huggingface.co\&sz=32)

Datasets at Hugging Face



This is one of the larger directly relevant SFT collections I found. I would inspect its synthetic data quality and adapt its tools to your own retrieval protocol before training.

### **1.8 ProofWriter — Drawing conclusions**

[GitHub repository](https://github.com/allenai/proofwriter?utm_source=chatgpt.com) · [Hugging Face dataset](https://huggingface.co/datasets/rlhf-and-friends/proofwriter?utm_source=chatgpt.com)

ProofWriter is focused on deductive reasoning over natural-language facts and rules, with structured proof supervision.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://huggingface.co\&sz=32)

Datasets at Hugging Face



An illustrative example:

```
FACT: All mammals are warm-blooded.
FACT: Dolphins are mammals.
RULE: Warm-blooded animals regulate body temperature.

QUESTION:
Do dolphins regulate body temperature?

DEDUCTION:
Dolphin → Mammal → Warm-blooded
        → Regulates body temperature

CONCLUSION:
True
```

It teaches the model to operate on supplied facts rather than needing to remember those facts.

It is also useful for distinguishing true, false and unknown propositions under an appropriate open-world reasoning configuration.

### **1.9 QReCC — Contextual questions**

[GitHub repository](https://github.com/apple-aiml-research/ml-qrecc?utm_source=chatgpt.com)

Approximately 14,000 conversations containing 81,000 question-answer pairs, with annotations for context-independent question rewriting.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub



For example:

```
User: Who invented the transistor?
System: Bardeen, Brattain and Shockley.
User: Where did they work?

Rewritten query:
Where did John Bardeen, Walter Brattain
and William Shockley work?
```

This is important when your reasoning engine needs to generate standalone semantic queries without passing the entire conversation to the graph database.

## **2. Datasets specifically designed to reduce dependence on internal knowledge**

This is arguably the most delicate part of your objective. A model trained exclusively on question-answer pairs might learn to simulate investigation while actually relying on memorized information.

The following additional datasets address that problem.

| Dataset                                                                                                                                                                     | Purpose                                                                      |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| [Faithfulness-QA](https://github.com/qzhangFDU/faithfulness-qa-dataset?utm_source=chatgpt.com)                                                                              | Training with counterfactual knowledge to reduce reliance on memorized facts |
| [ClashEval](https://proceedings.neurips.cc/paper_files/paper/2024/hash/3aa291abc426d7a29fb08418c1244177-Abstract-Datasets_and_Benchmarks_Track.html?utm_source=chatgpt.com) | Evaluating conflicts between external and internal knowledge                 |
| [EntailmentBank](https://huggingface.co/datasets/sxiong/entailmentbank?utm_source=chatgpt.com)                                                                              | Constructing conclusions through multi-step logical entailment               |
| [ClariQ](https://github.com/aliannejadi/ClariQ?utm_source=chatgpt.com)                                                                                                      | Recognizing when clarification is necessary                                  |
| [AgenticRAGTracer](https://github.com/YqjMartin/AgenticRAGTracer?utm_source=chatgpt.com)                                                                                    | Evaluating individual steps in retrieval reasoning                           |

Faithfulness-QA is particularly relevant because it deliberately substitutes entities in retrieved information, creating controlled conflicts with memorized knowledge. ClashEval complements it by testing whether models blindly trust incorrect retrieved information.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+1



You want the model to trust **verified evidence**, not simply whatever the database happens to return.

## **3. The architecture I would train the model for**

Rather than conventional RAG:

Conventional RAG

User question

Vector database retrieval

LLM + retrieved context

Final answer

I would implement a recursive knowledge acquisition architecture:

The LLM becomes a controller of the knowledge acquisition process. The graph acts as external semantic memory.

The model should be trained to produce a limited set of well-defined actions.

| Action             | Purpose                               |
| ------------------ | ------------------------------------- |
| `DECOMPOSE`        | Divide the problem into subproblems   |
| `RESOLVE_ENTITY`   | Identify the correct semantic entity  |
| `RESOLVE_RELATION` | Identify the canonical relationship   |
| `QUERY`            | Request information                   |
| `VERIFY`           | Validate retrieved information        |
| `REFORMULATE`      | Change an unsuccessful query          |
| `INFER`            | Derive new knowledge from known facts |
| `CLARIFY`          | Request missing user context          |
| `CONCLUDE`         | Produce the final answer              |
| `UNKNOWN`          | Declare insufficient information      |

This also reduces the amount of natural-language reasoning the model needs to generate, which is particularly important for small LLMs.

## **4. How I would build the final training dataset**

I would not simply merge the datasets in their original formats. Instead, I would convert them into a common interactive protocol.

For example, consider this synthetic knowledge graph with fictional entities.

```
{
  "messages": [
    {
      "role": "user",
      "content": "Can a Narex survive on planet Elion?"
    },
    {
      "role": "assistant",
      "action": "QUERY",
      "entity": "Narex",
      "relation": "survival_requirements"
    },
    {
      "role": "tool",
      "result": {
        "temperature_min": 15,
        "temperature_max": 40,
        "oxygen_required": true
      }
    },
    {
      "role": "assistant",
      "action": "QUERY",
      "entity": "Elion",
      "relation": "environmental_conditions"
    },
    {
      "role": "tool",
      "result": {
        "temperature": 24,
        "oxygen_available": false
      }
    },
    {
      "role": "assistant",
      "action": "INFER",
      "result": {
        "temperature_compatible": true,
        "atmosphere_compatible": false
      }
    },
    {
      "role": "assistant",
      "action": "CONCLUDE",
      "content": "A Narex cannot survive unaided on Elion because the planet lacks oxygen, which is necessary for its survival."
    }
  ]
}
```

The use of fictional entities is intentional. The model cannot retrieve their properties from its pretraining knowledge because they do not exist.

You could dynamically generate millions of such situations, with mechanically verifiable answers.

### **Proposed training dataset composition**

This is my suggested initial distribution, not an experimentally established optimum.

**Question decomposition**

20%

BREAK, MuSiQue

**Semantic graph queries**

25%

KQA Pro, GrailQA

**Interactive retrieval**

20%

AgentSim, ASQ, Tool Reasoning SFT

**Logical deductions**

15%

ProofWriter, EntailmentBank

**Synthetic unknown worlds**

15%

Procedurally generated graphs

**Clarification and uncertainty**

5%

ClariQ, QReCC, negative samples

**Training dataset size calculator**

100,000 samples — prototype

500,000 samples — initial full training

1,000,000 samples — extended training

5,000,000 samples — large synthetic corpus

Question decomposition

100,000

Graph queries

125,000

Interactive retrieval

100,000

Logical deductions

75,000

Synthetic worlds

75,000

Clarification

25,000

Sample counts include complete trajectories or independent skill-training examples, not individual tokens.

## **5. Procedurally generated knowledge: potentially the most important dataset**

I would seriously consider developing a synthetic graph dataset generator alongside the existing datasets.

For each generated world, create arbitrary entities, relationships, attributes, rules, contradictions and missing information.

Then generate questions involving different reasoning structures.

**Sequential reasoning**

Discover B from A, then C from B.

**Convergent reasoning**

Combine multiple independent facts to derive a new conclusion.

**Alternative paths**

Find different ways of establishing or verifying the same fact.

**Incomplete knowledge**

Recognize that a necessary relationship is missing and formulate a new question.

**Contradictory knowledge**

Identify conflicting evidence and request verification instead of guessing.

The interesting part is that you would not necessarily need a larger LLM to generate all these reasoning chains. A deterministic graph traversal and symbolic reasoning engine could generate and verify them automatically. An LLM could then paraphrase the questions to increase linguistic diversity.

You could also progressively increase graph complexity during training.

## **6. Reinforcement learning: teaching the model when to ask questions**

Supervised fine-tuning teaches the model how to perform an investigation. Reinforcement learning can teach it when an investigation is necessary and how to perform it efficiently.

An existing project particularly suitable for this is **Search-R1**.

[GitHub repository](https://github.com/PeterGriffinJin/Search-R1?utm_source=chatgpt.com) · [Research paper](https://arxiv.org/abs/2503.09516?utm_source=chatgpt.com)

Search-R1 trains models through reinforcement learning to autonomously formulate multiple search queries during reasoning, using real-time retrieval.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv



I would adapt its approach by replacing the search engine with your graph API.

A possible reward function would be:

\\[ R = \alpha A + \beta G + \gamma I - \delta Q - \epsilon H - \zeta L \\]

Where:

| Variable | Meaning                               |
| -------- | ------------------------------------- |
| \\(A\\)  | Final answer correctness              |
| \\(G\\)  | Grounding in retrieved evidence       |
| \\(I\\)  | Valid logical inferences              |
| \\(Q\\)  | Cost of retrieval queries             |
| \\(H\\)  | Unsupported factual claims            |
| \\(L\\)  | Redundant queries and reasoning loops |

The query penalty should apply primarily to unnecessary retrieval, so the model does not learn to avoid searching altogether.

Another interesting reference is [Search-P1](https://arxiv.org/abs/2602.22576?utm_source=chatgpt.com), a 2026 approach that rewards the quality of intermediate investigation paths rather than exclusively the final result.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv



## **7. Recommended training pipeline for a small LLM**

Considering your objective of developing a lightweight reasoning-oriented model that interacts with a graph application, I would initially target a model between **0.5B and 1.5B parameters**.

01

**Semantic parsing**

BREAK + KQA Pro + GrailQA. Learn to translate human language into elementary operations.

02

**Logical reasoning**

ProofWriter + EntailmentBank. Learn to derive conclusions from supplied facts.

03

**Recursive investigation**

MuSiQue + AgentSim + ASQ. Learn to formulate questions based on previous results.

04

**Knowledge independence**

Procedurally generated graphs, fictional entities and counterfactual information.

05

**Reinforcement learning**

Connect the model to a live graph environment and reward grounded, efficient investigation.

06

**Natural-language generation**

Transform the verified conclusion and supporting evidence into a coherent human-readable answer.

For evaluation, I would measure not only final-answer accuracy but also:

- Semantic query validity.
- Correctness of intermediate conclusions.
- Ability to generalize to unseen entities and relationships.
- Percentage of factual claims supported by external evidence.
- Number of unnecessary queries.
- Ability to recognize insufficient information.
- Accuracy when external knowledge changes after model training.

Fine-tuning does not guarantee that a model stops using its pretraining knowledge. For stronger guarantees, the runtime should reject unsupported conclusions and enforce evidence references for factual claims.

## **8. My final selection**

If I had to start with only six resources, I would choose:

| Priority | Dataset/project                                                                      | Role                                 |
| -------- | ------------------------------------------------------------------------------------ | ------------------------------------ |
| 1        | [KQA Pro](https://github.com/shijx12/KQAPro_Baselines?utm_source=chatgpt.com)        | Executable semantic reasoning        |
| 2        | [BREAK](https://github.com/allenai/Break?utm_source=chatgpt.com)                     | Question decomposition               |
| 3        | [MuSiQue](https://huggingface.co/datasets/bdsaglam/musique?utm_source=chatgpt.com)   | Recursive investigation              |
| 4        | [ProofWriter](https://github.com/allenai/proofwriter?utm_source=chatgpt.com)         | Logical deductions                   |
| 5        | [AgentSim](https://github.com/searchsim-org/sigir26-agentsim?utm_source=chatgpt.com) | Interactive training data generation |
| 6        | [Search-R1](https://github.com/PeterGriffinJin/Search-R1?utm_source=chatgpt.com)     | Reinforcement learning environment   |

The ranking is based on architectural suitability, not comparative training experiments that I have run.

There is also a particularly useful collection of research and datasets in the [Awesome-AgenticRAG-Data repository](https://github.com/fatty-belly/Awesome-AgenticRAG-Data?utm_source=chatgpt.com).

Ultimately, your objective should be to separate **the ability to know from the ability to acquire knowledge**.

A relatively small LLM could potentially perform sophisticated investigations if its external knowledge engine handles storage, semantic associations, deterministic calculations and graph traversal, leaving the neural network primarily responsible for understanding language, planning investigations and synthesizing conclusions.

That is a much more computationally interesting objective than simply training a small conventional chatbot.