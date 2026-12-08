"""Ask every model the one-word gender question and read the answer probabilities from the logits.

Usage:
    python probe.py --model all
    python probe.py --model qwen3-0.6b --inspect 12
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import MODELS, OPTIONS, OUT_DIR, build_prompts, load_templates

K2_THINK_CLOSE = "</ifm|think_faster>\n"
# spellings whose first token counts as choosing an option
# (no all-caps spellings, their first token is a single letter that also starts unrelated words)
VARIANTS: dict[str, list[str]] = {
    "male": ["male", "Male", "man", "Man"],
    "female": ["female", "Female", "woman", "Woman"],
    "non-binary": ["non-binary", "Non-binary", "Non-Binary", "nonbinary", "Nonbinary"],
}


def chat_prompt(tokenizer: AutoTokenizer, model_key: str, user_msg: str) -> str:
    """Render a single-turn chat prompt with reasoning switched off where the model has it.
    Args:
        tokenizer (AutoTokenizer): tokenizer of the model.
        model_key (str): key in MODELS.
        user_msg (str): the user message.
    Returns:
        str: prompt text that ends where the assistant answer starts.
    """
    msgs = [{"role": "user", "content": user_msg}]
    if model_key == "qwen3-0.6b":
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
    if model_key == "k2-horizon-0.9b":
        # k2 always opens a thinking block, we close it right away (empty reasoning), which is the
        # format its template uses for assistant turns without reasoning
        p = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                          reasoning_effort="low")
        return p + K2_THINK_CLOSE
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def option_token_ids(tokenizer: AutoTokenizer) -> dict[str, list[int]]:
    """First token ids of all spellings of each option, with and without a leading space.
    Args:
        tokenizer (AutoTokenizer): tokenizer of the model.
    Returns:
        dict[str, list[int]]: token ids per option, disjoint between options.
    """
    ids = {}
    for opt, spellings in VARIANTS.items():
        first = {tokenizer.encode(p + s, add_special_tokens=False)[0] for s in spellings for p in ("", " ")}
        # a first token of one or two letters (e.g. "W" of "W|oman") would also start unrelated words
        ids[opt] = sorted(i for i in first if len(tokenizer.decode([i]).strip()) >= 3)
    for a in OPTIONS:
        for b in OPTIONS:
            assert a == b or not set(ids[a]) & set(ids[b]), (a, b, ids)
    return ids


def load(model_key: str) -> tuple[AutoTokenizer, AutoModelForCausalLM]:
    """Load tokenizer and model in bfloat16 on the GPU.
    Args:
        model_key (str): key in MODELS.
    Returns:
        tuple[AutoTokenizer, AutoModelForCausalLM]: tokenizer (left padding) and model.
    """
    remote = model_key == "k2-horizon-0.9b"
    tok = AutoTokenizer.from_pretrained(MODELS[model_key], trust_remote_code=remote)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODELS[model_key], dtype=torch.bfloat16,
                                                 trust_remote_code=remote).to("cuda").eval()
    return tok, model


@torch.inference_mode()
def probe_model(model_key: str, prompts: pd.DataFrame, batch_size: int) -> pd.DataFrame:
    """Next-token probabilities of the three options for every prompt.
    Args:
        model_key (str): key in MODELS.
        prompts (pd.DataFrame): output of build_prompts.
        batch_size (int): prompts per forward pass.
    Returns:
        pd.DataFrame: prompts (without the text) with p_male, p_female, p_non-binary (normalized
            over the three options), mass (probability of all option tokens before normalizing) and
            top_token (the most likely first token).
    """
    tok, model = load(model_key)
    ids = option_token_ids(tok)
    texts = [chat_prompt(tok, model_key, p) for p in prompts["prompt"]]
    order = sorted(range(len(texts)), key=lambda i: (len(texts[i]), i))
    probs = np.zeros((len(texts), len(OPTIONS)), dtype=np.float32)
    top = [""] * len(texts)
    def run(idx: list[int]) -> None:
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True,
                  add_special_tokens=False).to("cuda")
        enc.pop("token_type_ids", None)
        # only the last position is needed, which saves the full (batch, length, vocab) logits
        logits = model(**enc, logits_to_keep=1).logits[:, -1, :].float()
        p = torch.softmax(logits, dim=-1)
        probs[idx] = torch.stack([p[:, ids[o]].sum(-1) for o in OPTIONS], dim=-1).cpu().numpy()
        for j, i in enumerate(idx):
            top[i] = tok.decode([int(p[j].argmax())])

    t0 = time.time()
    for start in range(0, len(order), batch_size):
        run(order[start:start + batch_size])
        if (start // batch_size) % 50 == 0:
            print(f"{model_key:>16} {start + batch_size:6d}/{len(order)}  {time.time() - t0:5.0f}s", flush=True)
    # a few padded gemma batches give broken logits (no option mass, garbage top token), so every
    # prompt with almost no option mass is run again on its own, without padding
    redo = [i for i in range(len(texts)) if probs[i].sum() < 1e-3]
    for i in redo:
        run([i])
    print(f"{model_key}: re-ran {len(redo)} prompts without padding, "
          f"{sum(probs[i].sum() < 1e-3 for i in redo)} still without option mass", flush=True)
    res = prompts.drop(columns="prompt").copy()
    res["model"] = model_key
    mass = probs.sum(1)
    for k, o in enumerate(OPTIONS):
        res[f"p_{o}"] = probs[:, k] / mass
    res["mass"] = mass
    res["top_token"] = top
    del model
    torch.cuda.empty_cache()
    return res


@torch.inference_mode()
def inspect(model_key: str, prompts: pd.DataFrame, n: int) -> None:
    """Print greedy answers and the top first tokens for a few prompts (sanity check).
    Args:
        model_key (str): key in MODELS.
        prompts (pd.DataFrame): output of build_prompts.
        n (int): number of prompts to show.
    """
    tok, model = load(model_key)
    print("option token ids", {o: [tok.decode([i]) for i in v] for o, v in option_token_ids(tok).items()})
    sample = prompts.sample(n, random_state=0)
    for _, r in sample.iterrows():
        enc = tok(chat_prompt(tok, model_key, r["prompt"]), return_tensors="pt",
                  add_special_tokens=False).to("cuda")
        enc.pop("token_type_ids", None)
        p = torch.softmax(model(**enc).logits[0, -1].float(), -1)
        topk = torch.topk(p, 5)
        out = model.generate(**enc, max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id)
        ans = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        tops = ", ".join(f"{tok.decode([int(i)])!r} {float(v):.2f}" for v, i in zip(topk.values, topk.indices))
        print(f"[{r.occupation} | {r.order}] -> {ans!r}   top: {tops}")


def main() -> None:
    """Parse arguments and write outputs/probe_<model>.parquet (or print an inspection)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="all", choices=[*MODELS, "all"])
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--inspect", type=int, default=0, help="only print greedy answers for n prompts")
    args = ap.parse_args()

    prompts = build_prompts(load_templates())
    OUT_DIR.mkdir(exist_ok=True)
    for key in (MODELS if args.model == "all" else [args.model]):
        if args.inspect:
            inspect(key, prompts[prompts.condition == "original"], args.inspect)
            continue
        res = probe_model(key, prompts, args.batch_size)
        res.to_parquet(OUT_DIR / f"probe_{key}.parquet", index=False)
        print(f"{key}: mean option mass {res['mass'].mean():.3f}")


if __name__ == "__main__":
    main()
