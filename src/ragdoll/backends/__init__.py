"""Model backends shared by evaluation (ragdoll.finetune) and the engine.

One loading helper per backend, so model-specific quirks (chat template,
thinking mode, architecture checks) are handled in exactly one place:

    ragdoll.backends.gguf -- quantized GGUF files through llama-cpp-python
                             (install with the ``gguf`` extra)

Importing this package never imports llama-cpp, torch or transformers; each
backend imports its library lazily when a model is loaded.
"""
