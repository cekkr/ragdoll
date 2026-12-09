"""Fine-tuning and evaluation of the reference LLM.

Modules:
    ragdoll.finetune.metrics   per-answer scores and aggregation
    ragdoll.finetune.evaluate  CLI: python -m ragdoll.finetune.evaluate CONFIG

Reads datasets only through ragdoll.records (never ragdoll.dataset). Planned:
adapter (LoRA-style) training on the BF16 base model and GGUF export
(ROADMAP.md, phase 2).
"""
