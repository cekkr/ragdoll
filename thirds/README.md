# thirds/

Third-party checkouts (model weights, external repositories). Everything here
is ignored by git except this file and the submodules declared in `.gitmodules`.
Populate it with:

```bash
scripts/setup_env.sh --skip-venv              # cheetah submodule + Q4_K_M GGUF (~5.7 GB)
scripts/setup_env.sh --skip-venv --with-base  # plus BF16 base (~19.3 GB)
scripts/setup_env.sh --skip-venv --skip-gguf --with-pretrained  # fine-tuned GGUF (~5.7 GB)
scripts/setup_env.sh --skip-venv --update     # also fast-forward existing checkouts
```

- `cheetah/` — git submodule of https://github.com/Geckos-Ink/cheetah (graph
  database), tracking branch `main`.
- `Qwen3.5-9B-GGUF/` — clone of `unsloth/Qwen3.5-9B-GGUF`, only the selected quant downloaded.
- `Qwen3.5-9B/` — optional clone of `Qwen/Qwen3.5-9B` (BF16) for fine-tuning.
- `ragdoll/best-qwen-3.5-fine-tuned/` — optional checksum-verified RAGdoll
  inference GGUF from `rikicecchi/ragdoll`.
- `llama.cpp/` — optional shallow clone of https://github.com/ggml-org/llama.cpp
  (`scripts/setup_env.sh --with-llama-cpp`): `convert_hf_to_gguf.py` and a built
  `llama-quantize` and `llama-imatrix` for exporting fine-tuned models (`ragdoll.finetune.export`).
- `datasets/` — source datasets downloaded by hand for the importers (see `docs/DATASETS_NEXT.md`).
