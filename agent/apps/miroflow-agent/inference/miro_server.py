
import os
import time
import uuid
import threading

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DynamicCache,
)

MODEL_ID = "miromind-ai/MiroThinker-v1.0-8B"
SERVED_MODEL = "mirothinker-8b"

PREFIX_CACHE_VERIFY = os.getenv("MIRO_PREFIX_CACHE_VERIFY", "0") == "1"
PREFIX_CACHE_DEFAULT = os.getenv("MIRO_PREFIX_CACHE", "0") == "1"
PREFIX_CACHE_MAX_TOKENS = max(0, int(os.getenv("MIRO_PREFIX_CACHE_MAX_TOKENS", "4096")))
_prefix_cache = None
_prefix_ids = []


def _drop_cache():
    global _prefix_cache, _prefix_ids
    _prefix_cache, _prefix_ids = None, []


def _reuse_prefix(ids):
    global _prefix_cache, _prefix_ids
    match = 0
    if _prefix_cache is not None and _prefix_cache.get_seq_length() == len(_prefix_ids):
        for old, new in zip(_prefix_ids, ids[:-1]):
            if old != new:
                break
            match += 1
    if match:
        _prefix_cache.crop(match)
        _prefix_ids = _prefix_ids[:match]
    else:
        _drop_cache()
        _prefix_cache = DynamicCache()
    return _prefix_cache, match


app = FastAPI()
generation_lock = threading.Lock()

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

print("Loading MiroThinker-8B...")

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=quant_config,
    device_map={"": 0},
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
)
model.eval()

print("MiroThinker loaded successfully!")


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = SERVED_MODEL
    messages: list[Message]
    max_tokens: int = Field(default=256, ge=1, le=2048)
    temperature: float = 0.0
    top_p: float = 1.0
    # Greedy unless the client asks to sample (MIRO_FINALIZATION_MODE=robust
    # sends this on final-answer retries); temperature and top_p apply only then.
    do_sample: bool = False
    # Opt-in direct decoding experiment; matches historical template when True.
    enable_thinking: bool = True
    stream: bool = False
    tools: list[dict] | None = None
    prefix_cache: bool | None = None


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": SERVED_MODEL,
                "object": "model",
                "owned_by": "local",
            }
        ],
    }


@app.post("/v1/chat/completions")
def chat_completion(request: ChatRequest):
    use_cache = PREFIX_CACHE_DEFAULT if request.prefix_cache is None else request.prefix_cache
    with generation_lock:
        if not use_cache:
            _drop_cache()
        try:
            if request.model != SERVED_MODEL:
                raise HTTPException(400, "Unknown model")
            if request.stream:
                raise HTTPException(400, "Streaming not supported")
            if request.tools:
                raise HTTPException(400, "Tool calls not yet supported")
            messages = [m.model_dump() for m in request.messages]
            return _complete_locked(request, messages, use_cache)
        except torch.cuda.OutOfMemoryError:
            _drop_cache()
            torch.cuda.empty_cache()
            raise HTTPException(503, "GPU out of memory")
        except Exception:
            _drop_cache()
            raise


def _complete_locked(request, messages, use_cache):
    global _prefix_cache, _prefix_ids
    cached_tokens = 0
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=request.enable_thinking,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = {
        key: value.to("cuda")
        for key, value in inputs.items()
    }

    prompt_tokens = inputs["input_ids"].shape[-1]

    sampling = {"do_sample": False}
    if request.do_sample and request.temperature > 0:
        sampling = {
            "do_sample": True,
            "temperature": request.temperature,
            "top_p": request.top_p,
        }
        print(f"[sampling] temperature={request.temperature} top_p={request.top_p}")

    with torch.inference_mode():
        eligible = (
            use_cache and PREFIX_CACHE_MAX_TOKENS > 0
            and set(inputs) <= {"input_ids", "attention_mask"}
            and inputs["input_ids"].shape[0] == 1
            and prompt_tokens > 0
            and ("attention_mask" not in inputs or bool(inputs["attention_mask"].all()))
        )
        extra = {}
        if eligible:
            ids = inputs["input_ids"][0].tolist()
            cache, cached_tokens = _reuse_prefix(ids)
            # Transformers 4.53.3 computes cache positions from the full prompt
            # and slices the actual forward input in prepare_inputs_for_generation.
            extra = {"past_key_values": cache, "use_cache": True,
                     "return_dict_in_generate": True}
        else:
            _drop_cache()
        observed = []
        def verify_forward(module, args, kwargs):
            if observed:
                return
            actual = kwargs["input_ids"].shape[-1]
            positions = kwargs["cache_position"]
            expected = prompt_tokens - cached_tokens
            assert actual == expected, (actual, expected)
            assert positions.tolist() == list(range(cached_tokens, prompt_tokens))
            mask = kwargs.get("attention_mask")
            assert mask is not None and mask.shape[-1] == prompt_tokens
            observed.append(actual)
        hook = model.register_forward_pre_hook(verify_forward, with_kwargs=True) if PREFIX_CACHE_VERIFY and eligible else None
        try:
            output = model.generate(
                **inputs,
                max_new_tokens=request.max_tokens,
                pad_token_id=tokenizer.eos_token_id,
                **sampling,
                **extra,
            )
            if hook is not None:
                assert observed, "No model forward observed"
                print(f"[prefix-verify] prompt={prompt_tokens} cached={cached_tokens} forward={observed[0]}", flush=True)
        finally:
            if hook is not None:
                hook.remove()
        if eligible:
            returned = output.past_key_values
            output = output.sequences
            if isinstance(returned, DynamicCache) and returned.get_seq_length() >= prompt_tokens:
                keep = min(prompt_tokens, PREFIX_CACHE_MAX_TOKENS)
                returned.crop(keep)
                # Cropping produces views; release oversized backing storage.
                for tensors in (returned.key_cache, returned.value_cache):
                    for i, tensor in enumerate(tensors):
                        if tensor.untyped_storage().nbytes() > tensor.numel() * tensor.element_size():
                            tensors[i] = tensor.clone()
                _prefix_cache, _prefix_ids = returned, ids[:keep]
                if PREFIX_CACHE_VERIFY:
                    tensors = returned.key_cache + returned.value_cache
                    assert all(t.shape[-2] == keep for t in tensors)
                    logical = sum(t.numel() * t.element_size() for t in tensors)
                    storage = sum(t.untyped_storage().nbytes() for t in tensors)
                    assert logical == storage
                    print(f"[prefix-memory] retained={keep} logical_bytes={logical} storage_bytes={storage}", flush=True)
            else:
                _drop_cache()

    tokens = output[0][prompt_tokens:]
    response_text = tokenizer.decode(
        tokens, skip_special_tokens=True
    )

    completion_tokens = len(tokens)
    finish_reason = (
        "stop"
        if len(tokens) and tokens[-1].item() == tokenizer.eos_token_id
        else "length"
    )

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": SERVED_MODEL,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": response_text,
            },
            "finish_reason": finish_reason,
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            **({"prompt_tokens_details": {"cached_tokens": cached_tokens}} if use_cache else {}),
        },
    }


# Local experimental endpoint; disabled unless verification is explicitly enabled.
@app.post("/debug/prefix-numerics")
def prefix_numerics():
    if not PREFIX_CACHE_VERIFY:
        raise HTTPException(404, "Diagnostics disabled")
    base = [{"role": "system", "content": "Answer accurately and concisely."},
            {"role": "user", "content": "What is the capital of France?"}]
    extended = base + [{"role": "assistant", "content": "Paris."},
                       {"role": "user", "content": "What country is Berlin the capital of?"}]
    def encode(messages):
        return tokenizer.apply_chat_template(messages, tokenize=True,
            add_generation_prompt=True, enable_thinking=True,
            return_dict=True, return_tensors="pt")["input_ids"].to("cuda")
    def prefill(ids):
        return model(input_ids=ids, attention_mask=torch.ones_like(ids),
                     past_key_values=DynamicCache(), use_cache=True).past_key_values
    def stats(a, b):
        a, b = a.float(), b.float()
        d = a - b
        return {"max_abs": d.abs().max().item(), "mean_abs": d.abs().mean().item(),
                "relative_l2": (d.norm() / a.norm().clamp_min(1e-12)).item()}
    with generation_lock, torch.inference_mode():
        _drop_cache()
        try:
            short, long = encode(base), encode(extended)
            n = short.shape[-1] - 1
            assert torch.equal(short[:, :n], long[:, :n])
            a, b = prefill(short), prefill(long)
            layers = []
            for i, (ak, av, bk, bv) in enumerate(zip(a.key_cache, a.value_cache, b.key_cache, b.value_cache)):
                layers.append({"layer": i, "key": stats(ak[..., :n, :], bk[..., :n, :]),
                               "value": stats(av[..., :n, :], bv[..., :n, :])})
            saved = [t[..., :n, :].clone() for t in b.key_cache + b.value_cache]
            a.crop(n)
            b.crop(n)
            crop_exact = all(torch.equal(x, y) for x, y in zip(saved, b.key_cache + b.value_cache))
            def logits(cache):
                return model(input_ids=short[:, -1:], attention_mask=torch.ones_like(short),
                             past_key_values=cache, cache_position=torch.arange(n, n+1, device=short.device),
                             use_cache=True).logits[:, -1, :]
            x, y = logits(a), logits(b)
            return {"prefix_tokens": n, "layers": layers, "crop_exact": crop_exact,
                    "next_logits": stats(x, y), "argmax_equal": bool(torch.equal(x.argmax(-1), y.argmax(-1)))}
        finally:
            _drop_cache()
