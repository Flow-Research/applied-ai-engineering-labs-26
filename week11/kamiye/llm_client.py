"""
Pluggable HuggingFace LLM client with automatic T4 / L4 GPU optimization.

Defaults to `google/gemma-4-E4B-it` (instruction-tuned) and also supports
standard causal LMs such as `Qwen/Qwen2.5-3B-Instruct` for side-by-side audits.

Hardware adaptation (`quantize="auto"`):
- L4 / A100 / >= 20 GB VRAM + bf16 support -> native `torch.bfloat16`
- T4 / < 20 GB VRAM -> 4-bit NF4 (`BitsAndBytesConfig`, fp16 compute on T4)
- CPU -> `torch.float32`
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence


DEFAULT_MODEL_ID = "google/gemma-4-E4B-it"

THOUGHT_BLOCK_PATTERN = re.compile(
    r"<\|channel\>thought\s*(.*?)<channel\|>",
    flags=re.DOTALL,
)


@dataclass
class GenerationResult:
    """Structured return value from every LLM call for full trace & cost logging."""

    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    thinking: Optional[str] = None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


def detect_hardware_profile() -> Dict[str, Any]:
    """Inspect local CUDA availability, VRAM, and recommended loading mode."""
    try:
        import torch
    except ImportError:
        return {
            "device": "cpu",
            "gpu_name": None,
            "vram_gb": 0.0,
            "bf16_supported": False,
            "recommended_mode": "cpu-fp32",
        }

    if not torch.cuda.is_available():
        return {
            "device": "cpu",
            "gpu_name": None,
            "vram_gb": 0.0,
            "bf16_supported": False,
            "recommended_mode": "cpu-fp32",
        }

    props = torch.cuda.get_device_properties(0)
    vram_gb = round(props.total_memory / (1024 ** 3), 2)
    bf16_supported = bool(torch.cuda.is_bf16_supported())

    if vram_gb >= 20.0:
        recommended_mode = "bf16" if bf16_supported else "fp16"
    else:
        recommended_mode = "4bit-nf4"

    return {
        "device": "cuda",
        "gpu_name": props.name,
        "vram_gb": vram_gb,
        "bf16_supported": bf16_supported,
        "recommended_mode": recommended_mode,
    }


def strip_gemma4_thinking(raw_text: str) -> tuple[str, Optional[str]]:
    """
    Separate Gemma 4's `<|channel>thought ... <channel|>` block from final content.

    Per Gemma 4 best practices, historical thinking blocks should not pollute
    subsequent user turns or JSON parsing.
    """
    match = THOUGHT_BLOCK_PATTERN.search(raw_text)
    if not match:
        return raw_text.strip(), None

    thinking = match.group(1).strip() or None
    cleaned = THOUGHT_BLOCK_PATTERN.sub("", raw_text).strip()
    return cleaned, thinking


class BaseLLMClient:
    """Minimal interface implemented by both HFModelClient and MockLLMClient."""

    model_id: str = "base"

    def generate(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 384,
        temperature: float = 0.0,
    ) -> GenerationResult:
        raise NotImplementedError


class HFModelClient(BaseLLMClient):
    """
    HuggingFace inference wrapper tuned for Colab T4 (4-bit) and L4 (BF16).

    Handles both:
    - Gemma 4 multimodal models (`google/gemma-4-E4B-it`, `google/gemma-4-E2B-it`)
      via `AutoProcessor` + `AutoModelForMultimodalLM`
    - Standard causal LMs (`Qwen/Qwen2.5-3B-Instruct`, etc.)
      via `AutoTokenizer` + `AutoModelForCausalLM`
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        quantize: str = "auto",
        enable_thinking: bool = False,
        hf_token: Optional[str] = None,
    ):
        if quantize not in {"auto", "4bit", "none"}:
            raise ValueError("quantize must be one of: 'auto', '4bit', 'none'")

        import torch

        self.model_id = model_id
        self.enable_thinking = enable_thinking
        self.is_gemma4 = "gemma-4" in model_id.lower()
        self.hardware = detect_hardware_profile()

        use_4bit = False
        if quantize == "4bit":
            use_4bit = True
        elif quantize == "auto" and self.hardware["recommended_mode"] == "4bit-nf4":
            # Only quantize models large enough to risk OOM on <20 GB GPUs (e.g., Gemma 4 E4B 8B total)
            if self.is_gemma4 or "7b" in model_id.lower() or "8b" in model_id.lower() or "9b" in model_id.lower():
                use_4bit = True

        self.load_mode = "4bit-nf4" if use_4bit else self.hardware["recommended_mode"]
        print(
            f"[HFModelClient] Loading {model_id} | GPU={self.hardware['gpu_name']} "
            f"({self.hardware['vram_gb']} GB) | mode={self.load_mode} | "
            f"enable_thinking={self.enable_thinking}"
        )

        model_kwargs: Dict[str, Any] = {}
        if hf_token:
            model_kwargs["token"] = hf_token

        if use_4bit:
            try:
                from transformers import BitsAndBytesConfig
            except ImportError as exc:
                raise ImportError(
                    "4-bit mode requires bitsandbytes. Install with: "
                    "pip install -U bitsandbytes accelerate transformers"
                ) from exc

            compute_dtype = (
                torch.bfloat16 if self.hardware["bf16_supported"] else torch.float16
            )
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
            model_kwargs["device_map"] = "auto"
        elif self.hardware["device"] == "cuda":
            dtype = torch.bfloat16 if self.hardware["bf16_supported"] else torch.float16
            model_kwargs["dtype"] = dtype
            model_kwargs["device_map"] = "auto"
        else:
            model_kwargs["dtype"] = torch.float32

        if self.is_gemma4:
            try:
                from transformers import AutoModelForMultimodalLM, AutoProcessor
            except ImportError as exc:
                raise ImportError(
                    "Gemma 4 requires a recent transformers release with AutoModelForMultimodalLM. "
                    "Upgrade with: pip install -U transformers accelerate"
                ) from exc

            proc_kwargs = {"token": hf_token} if hf_token else {}
            self.processor = AutoProcessor.from_pretrained(model_id, **proc_kwargs)
            self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
            self.model = AutoModelForMultimodalLM.from_pretrained(model_id, **model_kwargs)
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tok_kwargs = {"token": hf_token} if hf_token else {}
            self.processor = None
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, **tok_kwargs)
            # Older transformers versions use `torch_dtype` rather than `dtype` for some causal models
            if "dtype" in model_kwargs:
                model_kwargs["torch_dtype"] = model_kwargs.pop("dtype")
            self.model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)

        self.model.eval()

    def generate(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 384,
        temperature: float = 0.0,
    ) -> GenerationResult:
        import torch

        start = time.perf_counter()

        if self.is_gemma4:
            template_kwargs: Dict[str, Any] = {
                "tokenize": True,
                "return_dict": True,
                "return_tensors": "pt",
                "add_generation_prompt": True,
                "enable_thinking": self.enable_thinking,
            }
            inputs = self.processor.apply_chat_template(messages, **template_kwargs)
            inputs = {
                k: v.to(self.model.device) if hasattr(v, "to") else v
                for k, v in inputs.items()
            }
        else:
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = self.tokenizer(prompt, return_tensors="pt")
            if torch.cuda.is_available():
                inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        input_len = int(inputs["input_ids"].shape[-1])

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0.0,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.95
            if self.is_gemma4:
                gen_kwargs["top_k"] = 64

        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)

        generated_ids = outputs[0][input_len:]
        output_len = int(generated_ids.shape[-1])

        if self.is_gemma4:
            raw = self.processor.decode(generated_ids, skip_special_tokens=False)
            # Remove standard end-of-turn / eos tokens while preserving channel tags for stripping
            for special in ("<turn|>", "<eos>", "<end_of_turn>", "<|endoftext|>"):
                raw = raw.replace(special, "")
            text, thinking = strip_gemma4_thinking(raw)
        else:
            text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
            thinking = None

        latency_s = round(time.perf_counter() - start, 4)

        return GenerationResult(
            text=text,
            input_tokens=input_len,
            output_tokens=output_len,
            latency_s=latency_s,
            thinking=thinking,
        )


class MockLLMClient(BaseLLMClient):
    """Deterministic zero-GPU mock client for local unit and smoke testing."""

    def __init__(
        self,
        responses: Optional[Sequence[str]] = None,
        handler: Optional[Callable[[List[Dict[str, str]]], str]] = None,
        model_id: str = "mock-llm",
    ):
        self.model_id = model_id
        self._responses = list(responses or [])
        self._handler = handler
        self.calls: List[List[Dict[str, str]]] = []

    def generate(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 384,
        temperature: float = 0.0,
    ) -> GenerationResult:
        self.calls.append(list(messages))
        if self._handler is not None:
            text = self._handler(messages)
        elif self._responses:
            text = self._responses.pop(0)
        else:
            text = '{"type": "final", "answer": "NO MOCK RESPONSE"}'

        input_tokens = sum(len(m.get("content", "").split()) for m in messages)
        output_tokens = max(1, len(text.split()))
        return GenerationResult(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_s=0.001,
        )
