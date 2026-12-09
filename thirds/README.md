# thirds/

Third-party checkouts (model weights, external repositories). Everything here
is ignored by git except this file and `*.pin` files. Populate or refresh it with:

```bash
scripts/setup_env.sh --skip-venv              # cheetah (always pulled) + Q4_K_M GGUF (~5.7 GB)
scripts/setup_env.sh --skip-venv --with-base  # plus BF16 base (~19.3 GB)
```

- `cheetah/` — clone of https://github.com/Geckos-Ink/cheetah (graph database).
  Not a git submodule: ragdoll uses SHA-256 object ids, cheetah SHA-1.
- `cheetah.pin` — tracked; the cheetah commit ragdoll was last verified against
  (`scripts/setup_env.sh --pin-cheetah` updates it).
- `Qwen3.5-9B-GGUF/` — clone of `unsloth/Qwen3.5-9B-GGUF`, only the selected quant downloaded.
- `Qwen3.5-9B/` — optional clone of `Qwen/Qwen3.5-9B` (BF16) for fine-tuning.
