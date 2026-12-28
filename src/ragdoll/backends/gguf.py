"""Local inference on a GGUF model through llama-cpp-python.

:class:`GGUFModel` is the single loading helper for GGUF files. It renders
prompts itself with the chat template embedded in the GGUF (instead of calling
``create_chat_completion``) so callers can inspect the exact prompt string and
switch the model's reasoning ("thinking") block on or off per request.

Requires the ``gguf`` extra (``scripts/setup_env.sh --extras dev,gguf``).
Verified with llama-cpp-python 0.3.38 on the reference model; see AGENTS.md.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Self

from ragdoll.backends.gpu import Placement, place
from ragdoll.config import InferenceConfig
from ragdoll.planning import GUIDED_PLAN_GRAMMAR, GUIDED_SYSTEM_PROMPT, canonical_guided_reply

#: GGUF ``general.architecture`` values this module has been verified with.
#: Loading another architecture works but logs no guarantee; extend after testing.
VERIFIED_ARCHITECTURES = frozenset({"qwen35"})

#: Markers delimiting the reasoning block in Qwen-style chat templates.
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"

Message = Mapping[str, Any]


class BackendUnavailableError(RuntimeError):
    """The backend library (llama-cpp-python) is not installed."""


class ModelLoadError(RuntimeError):
    """The model file is missing or unusable."""


@dataclass(frozen=True)
class Completion:
    """Result of one chat request."""

    #: Final answer, without the reasoning block, stripped of surrounding whitespace.
    text: str
    #: Content of the reasoning block, or ``None`` when the model emitted none.
    reasoning: str | None
    #: Generated text exactly as decoded.
    raw_text: str
    #: Prompt string sent to the model (rendered chat template).
    prompt: str
    prompt_tokens: int
    completion_tokens: int
    #: ``"stop"`` (end of turn or stop string) or ``"length"`` (hit max_tokens).
    finish_reason: str
    #: Mean and lowest natural-log probability the model gave the tokens it
    #: generated (reasoning included, plus the end-of-turn token when it stopped
    #: there): a confidence signal (:func:`token_logprob_summary`). ``None`` when
    #: the backend does not report them (stand-in models).
    mean_logprob: float | None = None
    min_logprob: float | None = None


class TokenLogprobs:
    """llama.cpp logits processor that records the log-probability of each sampled token.

    llama-cpp-python calls it once per generated token with the token ids so far
    and the logits it is about to sample from; it returns the logits unchanged,
    so decoding is not affected. Each call scores the token sampled after the
    previous call; :meth:`finish` scores the last one (it is sampled after the
    last call). Needs numpy, which llama-cpp-python depends on.
    """

    def __init__(self, prompt_tokens: int):
        import numpy

        self._np = numpy
        self._prompt_tokens = prompt_tokens
        self._previous: Any = None
        self.logprobs: list[float] = []

    def _logprob(self, scores: Any, token: int) -> float:
        np = self._np
        top = float(scores.max())
        return float(scores[token]) - top - float(np.log(np.exp(scores - top).sum()))

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        if self._previous is not None and len(input_ids) > self._prompt_tokens:
            self.logprobs.append(self._logprob(self._previous, int(input_ids[-1])))
        self._previous = self._np.array(scores, dtype=self._np.float32, copy=True)
        return scores

    def finish(self, token: int | None) -> list[float]:
        """All log-probabilities, with ``token`` (the last one sampled, if known)."""
        if token is not None and self._previous is not None:
            self.logprobs.append(self._logprob(self._previous, token))
            self._previous = None
        return self.logprobs


def token_logprob_summary(logprobs: Sequence[float]) -> tuple[float | None, float | None]:
    """``(mean, min)`` of token log-probabilities, rounded to 4 places (``None`` if empty)."""
    if not logprobs:
        return None, None
    return round(sum(logprobs) / len(logprobs), 4), round(min(logprobs), 4)


def split_reasoning(raw: str, *, thinking: bool) -> tuple[str | None, str]:
    """Split generated text into ``(reasoning, answer)``.

    With thinking enabled the prompt already ends with the opening ``<think>``
    tag, so the generation is ``reasoning </think> answer``. If the closing tag
    never appears while thinking, generation stopped inside the reasoning block:
    everything is reasoning and the answer is empty.
    """
    if THINK_CLOSE in raw:
        reasoning, _, answer = raw.partition(THINK_CLOSE)
        return reasoning.replace(THINK_OPEN, "", 1).strip(), answer.strip()
    if thinking:
        return raw.replace(THINK_OPEN, "", 1).strip(), ""
    return None, raw.strip()


def import_llama_cpp() -> ModuleType:
    """Import llama_cpp or raise :class:`BackendUnavailableError` with the fix."""
    try:
        return importlib.import_module("llama_cpp")
    except ImportError as exc:
        raise BackendUnavailableError(
            "llama-cpp-python is not installed; run "
            "`scripts/setup_env.sh --skip-model --extras dev,gguf`"
        ) from exc


class GGUFModel:
    """A GGUF model loaded with llama.cpp, used through its own chat template."""

    def __init__(
        self,
        config: InferenceConfig,
        *,
        seed: int = 0,
        verbose: bool = False,
        vocab_only: bool = False,
        adapter_path: Path | None = None,
    ):
        """Load the GGUF; ``vocab_only`` loads only tokenizer and metadata (no weights:
        ``render_prompt`` and ``tokenize`` work, ``chat`` does not)."""
        path = config.resolved_gguf_path()
        if not path.is_file():
            raise ModelLoadError(
                f"GGUF file not found: {path}. Run scripts/setup_env.sh to download the "
                "reference model, or set gguf_path / $RAGDOLL_REFERENCE_GGUF."
            )
        if adapter_path is not None and (vocab_only or not adapter_path.is_file()):
            raise ModelLoadError(f"cannot load GGUF adapter: {adapter_path}")
        llama_cpp = import_llama_cpp()
        from llama_cpp.llama_chat_format import Jinja2ChatFormatter

        self.config = config
        self.path: Path = path
        self.seed = seed

        def load(n_gpu_layers: int) -> Any:
            # With no layers on the GPU llama.cpp would still use a visible one for
            # long prompts and take about 1.5 GiB of its memory.
            cpu = {"offload_kqv": False, "op_offload": False} if n_gpu_layers == 0 else {}
            return llama_cpp.Llama(
                model_path=str(path),
                n_ctx=config.n_ctx,
                n_gpu_layers=n_gpu_layers,
                n_threads=config.n_threads,
                seed=seed,
                verbose=verbose,
                vocab_only=vocab_only,
                lora_path=str(adapter_path) if adapter_path is not None else None,
                **cpu,
            )

        #: Where the model runs and why.
        self.placement = Placement(
            "cpu" if vocab_only or config.n_gpu_layers == 0 else "gpu",
            f"n_gpu_layers = {config.n_gpu_layers}",
        )
        if config.gpu_when_free and not vocab_only:
            size = path.stat().st_size + (adapter_path.stat().st_size if adapter_path else 0)
            self.placement = place(config, size)
            if self.placement.device == "gpu" and not llama_cpp.llama_supports_gpu_offload():
                self.placement = Placement("cpu", "llama.cpp was built without GPU support")
        try:
            self._llm = load(0 if self.placement.device == "cpu" else config.n_gpu_layers)
        except ValueError as exc:  # llama-cpp-python: the model or context was not created
            if not config.gpu_when_free or self.placement.device == "cpu":
                raise
            # Something else took the memory between the check and the load.
            self.placement = Placement("cpu", f"loading on the GPU failed: {exc}")
            self._llm = load(0)
        if config.gpu_when_free and not vocab_only:
            print(f"model on the {self.placement.device}: {self.placement.reason}", flush=True)
        template = self.metadata.get("tokenizer.chat_template")
        if not template:
            self.close()
            raise ModelLoadError(f"{path} has no embedded chat template")
        eos_id = self._llm.token_eos()
        self.eos_id = eos_id
        self.eos_token = self._llm._model.token_get_text(eos_id) if eos_id != -1 else ""
        bos_id = self._llm.token_bos()
        bos_token = self._llm._model.token_get_text(bos_id) if bos_id != -1 else ""
        self._formatter = Jinja2ChatFormatter(
            template=template, eos_token=self.eos_token, bos_token=bos_token
        )

    @property
    def metadata(self) -> dict[str, str]:
        """GGUF key/value metadata (scalars only; llama.cpp drops arrays)."""
        return dict(self._llm.metadata)

    @property
    def architecture(self) -> str:
        return self.metadata.get("general.architecture", "")

    @property
    def context_length(self) -> int:
        """Context window the model was loaded with (``InferenceConfig.n_ctx``)."""
        return self._llm.n_ctx()

    def count_tokens(self, text: str) -> int:
        """Number of tokens in ``text``, special tokens parsed as in prompts."""
        return len(self._tokenize(text))

    def tokenize(self, text: str) -> list[int]:
        """Token ids of ``text`` exactly as ``chat`` feeds prompts (special tokens parsed, no BOS)."""
        return self._tokenize(text)

    def detokenize(self, ids: Sequence[int]) -> str:
        """Text of token ids, special tokens written out (the inverse of :meth:`tokenize`)."""
        return self._llm.detokenize(list(ids), special=True).decode("utf-8", errors="replace")

    @property
    def chat_template(self) -> str:
        """The chat template embedded in the GGUF."""
        return self.metadata.get("tokenizer.chat_template", "")

    @property
    def vocab_size(self) -> int:
        return self._llm.n_vocab()

    def render_prompt(
        self, messages: Sequence[Message], *, enable_thinking: bool | None = None
    ) -> str:
        """Render ``messages`` with the GGUF chat template, ending with the assistant turn.

        ``enable_thinking`` defaults to ``InferenceConfig.enable_thinking``.
        """
        if enable_thinking is None:
            enable_thinking = self.config.enable_thinking
        response = self._formatter(messages=list(messages), enable_thinking=enable_thinking)
        return response.prompt

    def chat(
        self,
        messages: Sequence[Message],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        enable_thinking: bool | None = None,
        grammar: str | None = None,
    ) -> Completion:
        """Generate one assistant turn for ``messages``.

        Unset arguments fall back to the :class:`InferenceConfig` values. With
        temperature 0 decoding is greedy, hence deterministic for a given model
        file, prompt and llama.cpp build. The completion carries the mean and
        lowest token log-probability (:class:`TokenLogprobs`). ``grammar`` (GBNF
        text) restricts the reply to a format; it turns thinking off, because the
        reasoning block is not part of the grammar.
        """
        if enable_thinking is None:
            enable_thinking = self.config.enable_thinking
        temperature = self.config.temperature if temperature is None else temperature
        fast = False
        if messages and messages[0] == {"role": "system", "content": GUIDED_SYSTEM_PROMPT}:
            # Guided planning targets are JSON with thinking off. Answer generation
            # and the original planning protocol retain their configured behavior.
            fast = self.config.fast_guided and temperature == 0 and grammar is None
            grammar = GUIDED_PLAN_GRAMMAR
        if grammar is not None:
            enable_thinking = False
        prompt = self.render_prompt(messages, enable_thinking=enable_thinking)
        tokens = self._tokenize(prompt)
        if len(tokens) >= self.context_length:
            raise ValueError(
                f"prompt has {len(tokens)} tokens, context window is {self.context_length}"
            )
        # A greedy model often chooses a legal token at every position. In that case
        # there is no need to filter the entire vocabulary at every decoding step.
        for constraint in (None, grammar) if fast else (grammar,):
            recorder = TokenLogprobs(len(tokens))
            result = self._llm.create_completion(
                prompt=tokens,
                logits_processor=[recorder],
                grammar=None
                if constraint is None
                else import_llama_cpp().LlamaGrammar.from_string(constraint, verbose=False),
                max_tokens=max_tokens if max_tokens is not None else self.config.max_tokens,
                temperature=temperature,
                repeat_penalty=1.0,
                stop=[self.eos_token] if self.eos_token else [],
                seed=self.seed,
            )
            choice = result["choices"][0]
            if (
                not fast
                or constraint is not None
                or (choice["finish_reason"] == "stop" and canonical_guided_reply(choice["text"]))
            ):
                break
        raw = choice["text"]
        reasoning, answer = split_reasoning(raw, thinking=enable_thinking)
        # Stopped at the end of turn: that token was sampled after the last call.
        stopped = (choice["finish_reason"] or "stop") == "stop"
        mean, lowest = token_logprob_summary(
            recorder.finish(self.eos_id if stopped and self.eos_id >= 0 else None)
        )
        return Completion(
            text=answer,
            reasoning=reasoning,
            raw_text=raw,
            prompt=prompt,
            prompt_tokens=result["usage"]["prompt_tokens"],
            completion_tokens=result["usage"]["completion_tokens"],
            finish_reason=choice["finish_reason"] or "stop",
            mean_logprob=mean,
            min_logprob=lowest,
        )

    def close(self) -> None:
        """Free the model and its context (also done on garbage collection)."""
        llm, self._llm = getattr(self, "_llm", None), None
        if llm is not None:
            llm.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _tokenize(self, text: str) -> list[int]:
        return self._llm.tokenize(text.encode("utf-8"), add_bos=False, special=True)
