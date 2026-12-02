"""Gemma-3-4B-it extraction of the behaviour memories (one call per 3-item window).

The window prompt and the parsing of the answer are in bt4rec.behavior.how_v2 (default) or
bt4rec.behavior.how_ctx (use_how("ctx", dataset): Books, Video_Games, CDs); this module loads the model, batches
the windows, checkpoints every batch to a cache file and reads caches back.
"""
import json
import os
from collections import Counter
from pathlib import Path

from tqdm.auto import tqdm

from bt4rec.behavior import how_ctx as _how_ctx
from bt4rec.behavior import how_v2 as _how_v2
from bt4rec.behavior import records as _records
from bt4rec.behavior.parsing import enforce_structural_consistency
from bt4rec.behavior.records import SCHEMA_TRAIN
from bt4rec.behavior.windows import Window, cache_key

BASE_PROMPT_VERSION = "dual_view_discriminative_behavior_v2_taxonomy"
PROMPT_VERSION = BASE_PROMPT_VERSION + "_how_v2"
# The same prompt under the name it had while the experiments ran; such caches are read as HOW v2.
ACCEPTED_VERSIONS = (PROMPT_VERSION, BASE_PROMPT_VERSION + "_threads_v1")
HOW = _how_v2  # module with configure / build_prompt / record_fields


def use_how(kind: str, dataset: str = "Books") -> None:
    """Select the behaviour memory: "v2" (HOW v2) or "ctx" (HOW ctx of bt4rec.behavior.how_ctx; "books" is
    the old name). The HOW ctx prompt (and its version) depends on the dataset's domain."""
    global HOW, PROMPT_VERSION, ACCEPTED_VERSIONS
    if kind in ("ctx", "books"):
        HOW, PROMPT_VERSION = _how_ctx, BASE_PROMPT_VERSION + _how_ctx.version_suffix(dataset)
        ACCEPTED_VERSIONS = (PROMPT_VERSION,)
    elif kind == "v2":
        HOW, PROMPT_VERSION = _how_v2, BASE_PROMPT_VERSION + "_how_v2"
        ACCEPTED_VERSIONS = (PROMPT_VERSION, BASE_PROMPT_VERSION + "_threads_v1")
    else:
        raise ValueError(f"Unknown behaviour memory {kind!r} (v2 | ctx)")


class BatchedGemmaExtractor:
    """Lazy Unsloth loader. --plan-only works without torch/unsloth/CUDA."""
    def __init__(self, model_name: str, max_seq_length: int,
                 load_in_4bit: bool, dtype: str) -> None:
        import torch
        from unsloth import FastModel
        from unsloth.chat_templates import get_chat_template

        if not torch.cuda.is_available():
            raise RuntimeError("Gemma precompute requires CUDA; use --plan-only for CPU audit")
        self.torch = torch
        self.max_seq_length = max_seq_length
        t_dtype = {"auto": None, "bf16": torch.bfloat16, "fp16": torch.float16}[dtype]
        kwargs = {"model_name": model_name, "max_seq_length": max_seq_length,
                  "load_in_4bit": load_in_4bit, "full_finetuning": False}
        if t_dtype is not None:
            kwargs["dtype"] = t_dtype
        self.model, self.tokenizer = FastModel.from_pretrained(**kwargs)
        self.tokenizer = get_chat_template(self.tokenizer, chat_template="gemma3")
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        try:
            FastModel.for_inference(self.model)
        except Exception:
            pass
        self.model.eval()
        self.device = next(self.model.parameters()).device

    def _format_prompt(self, prompt: str) -> str:
        messages = [
            {"role": "system", "content":
             "You are a behavioral memory modeling system for recommender systems. "
             "Create both a recommendation-oriented semantic view and a "
             "domain-agnostic trajectory view. Return only valid JSON."},
            {"role": "user", "content": prompt},
        ]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        if text.startswith("<bos>"):
            text = text[len("<bos>"):]
        return text

    def generate_batch(self, prompts: list[str], max_new_tokens: int,
                       temperature: float, top_p: float, top_k: int,
                       do_sample: bool) -> tuple[list[str], dict]:
        rendered = [self._format_prompt(p) for p in prompts]
        encoded = self.tokenizer(
            rendered, return_tensors="pt", padding=True, truncation=True,
            max_length=self.max_seq_length).to(self.device)
        input_width = int(encoded["input_ids"].shape[1])
        kwargs = {"max_new_tokens": max_new_tokens, "use_cache": True,
                  "do_sample": do_sample,
                  "pad_token_id": self.tokenizer.pad_token_id,
                  "eos_token_id": self.tokenizer.eos_token_id}
        if do_sample:
            kwargs.update({"temperature": temperature, "top_p": top_p, "top_k": top_k})
        with self.torch.inference_mode():
            outputs = self.model.generate(**encoded, **kwargs)
        responses = self.tokenizer.batch_decode(
            outputs[:, input_width:], skip_special_tokens=True)
        return responses, {"batch_size": len(prompts)}


def read_cache(path: str | None, expected_config: dict | None = None,
               allow_config_mismatch: bool = False) -> tuple[dict[str, dict], Counter]:
    cached: dict[str, dict] = {}
    counts = Counter()
    if path is None:
        return cached, counts
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                counts["bad_json"] += 1
                continue
            if rec.get("schema_version") != SCHEMA_TRAIN or rec.get("behavior_prompt_version") not in ACCEPTED_VERSIONS:
                counts["incompatible_schema_or_prompt"] += 1
                continue
            if not rec.get("recommendation_behavior") or not rec.get("trajectory_signature"):
                counts["missing_behavior"] += 1
                continue
            config = rec.get("generation_config")
            if config is not None and config.get("prompt_version") in ACCEPTED_VERSIONS:
                config = {**config, "prompt_version": PROMPT_VERSION}
            if config is not None and expected_config is not None and config != expected_config:
                counts["generation_config_mismatch"] += 1
                if not allow_config_mismatch:
                    continue
            key = cache_key(rec["user_id"], rec.get("interaction_sequence", []))
            cached[key] = rec
            counts["valid_records"] += 1
    return cached, counts


def infer_missing(tasks: dict[str, Window], cache: dict[str, dict], args, cache_output: Path) -> dict:
    """Globally batch uncached windows; show tqdm progress and checkpoint each batch."""
    if not tasks:
        print("[INFER] All required windows found in cache; no Gemma calls needed.", flush=True)
        return {"new_windows": 0, "calls": 0, "parse_failures": 0}
    extractor = BatchedGemmaExtractor(
        model_name=args.model_name, max_seq_length=args.max_seq_length,
        load_in_4bit=args.load_in_4bit, dtype=args.dtype,
    )
    keys = list(tasks)
    failures = 0
    calls = 0
    cache_output.parent.mkdir(parents=True, exist_ok=True)
    with tqdm(total=len(keys), desc="Gemma inference", unit="window",
              dynamic_ncols=True, mininterval=0.5, leave=True) as pbar:
        for offset in range(0, len(keys), args.llm_batch_size):
            batch_keys = keys[offset:offset + args.llm_batch_size]
            # window prompt with the preceding train history as reference
            parts = {k: HOW.build_prompt(tasks[k]) for k in batch_keys}
            responses, _ = extractor.generate_batch(
                prompts=[parts[k][0] for k in batch_keys], max_new_tokens=args.max_new_tokens,
                temperature=1.0, top_p=0.95, top_k=64, do_sample=False,
            )
            if len(responses) != len(batch_keys):
                raise RuntimeError(
                    f"Gemma returned {len(responses)} responses for {len(batch_keys)} windows"
                )
            calls += 1
            for key, response in zip(batch_keys, responses):
                w = tasks[key]
                f = HOW.record_fields(w, response, parts[key][1], parts[key][2])
                failures += not f["parse_ok"]
                _, _, _, adj, ev = enforce_structural_consistency(f["mechanism"], f["scope"], f["direction"], w.items)
                cache[key] = {"schema_version": SCHEMA_TRAIN, "behavior_prompt_version": PROMPT_VERSION,
                              "user_id": w.user_id, "interaction_sequence": w.items,
                              "generation_config": generation_config(args), **f,
                              "consistency_adjustments": adj, "structural_evidence": ev,
                              "pattern_description": f["recommendation_behavior"],
                              "keywords": f["semantic_focus"], "raw_response": response}
            # Durable per-batch cache: interruption does not repeat completed batches.
            with cache_output.open("a", encoding="utf-8") as fo:
                for key in batch_keys:
                    fo.write(json.dumps(cache[key], ensure_ascii=False) + "\n")
                fo.flush()
                os.fsync(fo.fileno())
            pbar.update(len(batch_keys))
            pbar.set_postfix(batch=f"{calls}/{(len(keys) + args.llm_batch_size - 1) // args.llm_batch_size}",
                             parse_fail=failures, refresh=False)
    return {"new_windows": len(keys), "calls": calls, "parse_failures": failures}


def generation_config(args) -> dict:
    return _records.generation_config(args, PROMPT_VERSION)


NAME = "gemma"
DEFAULTS = {"model_name": "unsloth/gemma-3-4b-it-unsloth-bnb-4bit", "max_seq_length": 3072,
            "max_new_tokens": 1024, "llm_batch_size": 8, "max_attempts": 1}
