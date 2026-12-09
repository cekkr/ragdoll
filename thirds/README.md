# thirds/

Third-party checkouts (model weights, external repositories). Everything here
is ignored by git except this file and the submodules declared in `.gitmodules`.
Populate it with:

```bash
scripts/setup_env.sh --skip-venv              # cheetah submodule + Q4_K_M GGUF (~5.7 GB)
scripts/setup_env.sh --skip-venv --with-base  # plus BF16 base (~19.3 GB)
scripts/setup_env.sh --skip-venv --update     # also fast-forward existing checkouts
```

- `cheetah/` — git submodule of https://github.com/Geckos-Ink/cheetah (graph
  database), tracking branch `main`.
- `Qwen3.5-9B-GGUF/` — clone of `unsloth/Qwen3.5-9B-GGUF`, only the selected quant downloaded.
- `Qwen3.5-9B/` — optional clone of `Qwen/Qwen3.5-9B` (BF16) for fine-tuning.
