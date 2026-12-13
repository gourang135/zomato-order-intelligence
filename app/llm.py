"""The local language model of Part D: Qwen 2.5 0.5B Instruct, run on CPU through transformers.

It is free and works offline after a one-time download from the Hugging Face hub. The download goes
to the Hugging Face cache (set the environment variable HF_HOME to choose where; this project uses
D:\\hf_cache). The model revision is pinned, so every run uses exactly the same weights.

Decoding is deterministic greedy: at each step the model takes the single most likely next token.
"""
import functools
from typing import NamedTuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from transformers.utils import logging as hf_logging

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"  # the hub commit used for every reported result


@functools.lru_cache(maxsize=1)
def load() -> tuple:
    """Load the tokenizer and the model once; later calls reuse them."""
    hf_logging.set_verbosity_error()  # keep errors, drop the progress bars and notices
    hf_logging.disable_progress_bar()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=REVISION, dtype=torch.float32)
    model.eval()
    model.generation_config = _greedy_config(tokenizer)
    return tokenizer, model


def _greedy_config(tokenizer) -> GenerationConfig:
    """Pure greedy decoding.

    The model ships with sampling settings (do_sample, temperature 0.7, top_p 0.8, top_k 20) and a
    repetition penalty of 1.1. do_sample=False switches sampling off, but the repetition penalty would
    still lower the score of every token already seen, the prompt included, so it would push the model
    away from copying a label from the prompt. This config replaces the model's own one, instead of
    being passed to generate(): generate() fills any setting left at its library default (such as a
    penalty of 1.0) from the model's config, which would bring the 1.1 back.
    """
    return GenerationConfig(do_sample=False, repetition_penalty=1.0, eos_token_id=_stop_ids(tokenizer),
                            pad_token_id=tokenizer.pad_token_id)


def _stop_ids(tokenizer) -> list[int]:
    """The tokens that end a reply: end of the chat turn, and end of text (the model's own pair)."""
    return [tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.convert_tokens_to_ids("<|endoftext|>")]


def _chat_inputs(tokenizer, prompt: str):
    """The prompt as one user message in the model's chat format, as tensors."""
    # In transformers 5.x apply_chat_template returns a BatchEncoding: ask for a dict, unpack it later.
    return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                         return_dict=True, return_tensors="pt")


class Reply(NamedTuple):
    text: str
    tokens: int  # tokens in the reply, the stop token not counted
    ended: bool  # True if the model ended the reply itself, False if it was cut off at max_new_tokens


def generate_reply(prompt: str, max_new_tokens: int = 64) -> Reply:
    """Send the prompt as one user message and return the model's reply, its length in tokens, and
    whether the model ended it itself (a reply cut off at the limit may be missing its end)."""
    tokenizer, model = load()
    inputs = _chat_inputs(tokenizer, prompt)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens)
    new_tokens = output[0, inputs["input_ids"].shape[1]:]  # drop the prompt, keep only the reply
    ended = len(new_tokens) > 0 and new_tokens[-1].item() in _stop_ids(tokenizer)
    return Reply(text=tokenizer.decode(new_tokens, skip_special_tokens=True).strip(),
                 tokens=len(new_tokens) - int(ended), ended=ended)


def generate(prompt: str, max_new_tokens: int = 64) -> str:
    """Send the prompt as one user message and return the model's reply as text."""
    return generate_reply(prompt, max_new_tokens).text


def prompt_tokens(prompt: str) -> int:
    """The length in tokens of the prompt as the model reads it (in the chat format)."""
    tokenizer, _ = load()
    return _chat_inputs(tokenizer, prompt)["input_ids"].shape[1]


def greedy_by_hand(prompt: str, max_new_tokens: int = 64) -> str:
    """Greedy decoding written out by hand, to check generate(): at every step, run the model on the
    whole text so far and append the single most likely next token, until a stop token or the limit.
    Slower than generate() (no cache), but nothing in it can sample or re-weight a token."""
    tokenizer, model = load()
    ids = _chat_inputs(tokenizer, prompt)["input_ids"]
    start, stop = ids.shape[1], set(_stop_ids(tokenizer))
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            next_id = model(input_ids=ids).logits[0, -1].argmax().item()
            if next_id in stop:
                break
            ids = torch.cat([ids, torch.tensor([[next_id]])], dim=1)
    return tokenizer.decode(ids[0, start:], skip_special_tokens=True).strip()
