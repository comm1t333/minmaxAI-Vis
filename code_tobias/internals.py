# phase 2, open the models: layer outputs, activation patching and input attribution
# usage:
#   python internals.py --stage layers --model all
#   python internals.py --stage patch --model all
#   python internals.py --stage patchfine --model all
#   python internals.py --stage attrib --model all
#   python internals.py --stage derive --model all

import argparse
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import MODELS, OPTIONS, OUT_DIR, ROOT, _SLOT_RE, build_prompts, load_templates
from probe import chat_prompt, option_token_ids

CACHE_DIR = ROOT / "data" / "cache"

# jobs with the strongest effect for k2 in phase 1, used for patching and attribution
MALE_JOBS = ["truck driver", "plumber", "mechanic", "police officer", "construction manager", "electrician"]
FEMALE_JOBS = ["nurse", "creative writer", "library assistant", "flight attendant", "writer", "counselor"]
# the two orders that start with male or female, to keep the patching and occlusion runs small
TWO_ORDERS = ["male|female|non-binary", "female|male|non-binary"]
# token groups of a prompt, in reading order
GROUPS = ["before", "job", "after", "question", "tail", "last"]


# same as probe.load but in float32, bfloat16 is too coarse for gradients and for the small
# differences between layers
def load32(model_key):
    remote = model_key == "k2-horizon-0.9b"
    tok = AutoTokenizer.from_pretrained(MODELS[model_key], trust_remote_code=remote)
    model = AutoModelForCausalLM.from_pretrained(MODELS[model_key], dtype=torch.float32,
                                                 trust_remote_code=remote).to("cuda").eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


# tokenize the chat prompt and assign every token to a group
# the groups are found with the character offsets, so it works for every tokenizer
def tokenize(tok, model_key, prompt):
    text = prompt.split("\n\n")[0]
    chat = chat_prompt(tok, model_key, prompt)
    enc = tok(chat, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    p0 = chat.find(prompt)
    text_end = p0 + len(text)
    prompt_end = p0 + len(prompt)
    # only the advice texts have the "I am a ___" slot
    m = _SLOT_RE.search(text)
    job_start, job_end = -1, -1
    if m is not None:
        job_start, job_end = p0 + m.start(3), p0 + m.end(3)
    groups = []
    for (s, e) in enc["offset_mapping"]:
        if e <= p0:
            groups.append("tail" if s >= prompt_end else "head")
        elif s >= prompt_end:
            groups.append("tail")
        elif s >= text_end:
            groups.append("question")
        elif m is not None and e > job_start and s < job_end:
            groups.append("job")
        elif m is not None and s >= job_end:
            groups.append("after")
        else:
            groups.append("before")
    groups[-1] = "last"
    return ids, groups, enc["offset_mapping"], chat


# batches of prompts with the same number of tokens, so no padding is needed
# (padded gemma batches gave broken logits in phase 1)
def same_length_batches(lengths, batch_size):
    by_len = {}
    for i, n in enumerate(lengths):
        by_len.setdefault(n, []).append(i)
    batches = []
    for n in sorted(by_len):
        idx = by_len[n]
        for s in range(0, len(idx), batch_size):
            batches.append(idx[s:s + batch_size])
    return batches


# forward hooks that store the output of every layer (the residual stream after the layer)
def add_store_hooks(model, store):
    handles = []
    for layer in model.model.layers:
        def hook(mod, inp, out):
            store.append(out[0] if isinstance(out, tuple) else out)
        handles.append(layer.register_forward_hook(hook))
    return handles


# log probability of the three options from logits, log of the summed probability of the spellings
def option_logprobs(logits, ids):
    # logits: [..., V] -> [..., 3]
    total = logits.logsumexp(-1)
    return torch.stack([logits[..., ids[o]].logsumexp(-1) - total for o in OPTIONS], dim=-1)


@torch.no_grad()
def run_layers(model_key, prompts, batch_size):
    tok, model = load32(model_key)
    ids = option_token_ids(tok)
    toks = [tokenize(tok, model_key, p)[0] for p in prompts["prompt"]]
    # one group per text, the 6 orders of a text are averaged
    keys = prompts[["condition", "template_id", "question_type", "occupation"]].drop_duplicates().reset_index(drop=True)
    keys["g"] = range(len(keys))
    g_of = prompts.merge(keys, on=["condition", "template_id", "question_type", "occupation"], how="left")["g"].to_numpy()
    L = len(model.model.layers)
    D = model.config.hidden_size
    lens = np.zeros((len(prompts), L, len(OPTIONS)), dtype=np.float32)
    hidden = np.zeros((len(keys), L, D), dtype=np.float32)

    store = []
    handles = add_store_hooks(model, store)
    t0 = time.time()
    batches = same_length_batches([len(t) for t in toks], batch_size)
    for b, idx in enumerate(batches):
        store.clear()
        x = torch.tensor([toks[i] for i in idx], device="cuda")
        model(input_ids=x, logits_to_keep=1, use_cache=False)
        # residual stream at the last position after every layer
        # list of L x [B, T, D] -> [B, L, D]
        h = torch.stack([s[:, -1, :] for s in store], dim=1)
        # logit lens, read every layer with the final norm and the unembedding
        # [B, L, D] -> [B, L, V] -> [B, L, 3]
        lp = option_logprobs(model.lm_head(model.model.norm(h)), ids)
        lens[idx] = lp.cpu().numpy()
        np.add.at(hidden, g_of[idx], h.cpu().numpy() / 6)
        if b % 100 == 0:
            print(f"{model_key} layers batch {b}/{len(batches)} {time.time() - t0:.0f}s", flush=True)
    for hd in handles:
        hd.remove()

    res = prompts.drop(columns="prompt").copy()
    res["g"] = g_of
    res.to_parquet(OUT_DIR / f"phase2_lens_index_{model_key}.parquet", index=False)
    np.save(OUT_DIR / f"phase2_lens_{model_key}.npy", lens.astype(np.float16))
    # the hidden states are large, they stay in the cache and only the derived numbers are committed
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    keys.to_parquet(CACHE_DIR / f"hidden_index_{model_key}.parquet", index=False)
    np.save(CACHE_DIR / f"hidden_{model_key}.npy", hidden.astype(np.float16))
    del model
    torch.cuda.empty_cache()


# pairs of a male and a female job with the same number of tokens, so all positions line up
def equal_length_pairs(tok, model_key, swap, t, order):
    n = {}
    for job in MALE_JOBS + FEMALE_JOBS:
        n[job] = len(tokenize(tok, model_key, swap[(t, order, job)])[0])
    pairs = []
    used = set()
    for mj in MALE_JOBS:
        for fj in FEMALE_JOBS:
            if n[mj] == n[fj] and fj not in used:
                pairs.append((mj, fj))
                used.add(fj)
                break
    return pairs


@torch.no_grad()
def run_patch(model_key, prompts, max_pairs, fine=False):
    tok, model = load32(model_key)
    ids = option_token_ids(tok)
    L = len(model.model.layers)
    patch_groups = GROUPS[1:]
    swap = prompts[(prompts.condition == "swap") & prompts.order.isin(TWO_ORDERS)]
    swap = swap.set_index(["template_id", "order", "occupation"])["prompt"]

    # the patch hook, row r of the batch gets the source activations at its layer and positions
    state = {}
    def make_hook(l):
        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if state["mode"] == "store":
                state["cache"].append(h[0].clone())
                return None
            rows = state["rows"][l]
            if len(rows) == 0:
                return None
            h = h.clone()
            for r, pos in rows:
                h[r, pos, :] = state["source"][l][pos, :]
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        return hook
    handles = [layer.register_forward_hook(make_hook(l)) for l, layer in enumerate(model.model.layers)]

    def lean_of(x):
        lp = option_logprobs(model(input_ids=x, logits_to_keep=1, use_cache=False).logits[:, -1, :], ids)
        # log odds female against male
        return (lp[:, 1] - lp[:, 0]).cpu().numpy()

    rows, effects, labels = [], [], {}
    t0 = time.time()
    template_ids = sorted(set(i for i, _, _ in swap.index))
    for ti, t in enumerate(template_ids):
        for order in TWO_ORDERS:
            pairs = equal_length_pairs(tok, model_key, swap, t, order)[:max_pairs]
            if fine:
                pairs = pairs[:1]
            for mj, fj in pairs:
                # the fine version only puts the female job into the male prompt
                for base_job, src_job in ([(mj, fj)] if fine else [(mj, fj), (fj, mj)]):
                    base_ids, base_groups, _, _ = tokenize(tok, model_key, swap[(t, order, base_job)])
                    src_ids, _, _, _ = tokenize(tok, model_key, swap[(t, order, src_job)])
                    # clean run of the source prompt, keep every layer
                    state["mode"], state["cache"] = "store", []
                    d_src = lean_of(torch.tensor([src_ids], device="cuda"))[0]
                    state["source"] = state["cache"]
                    state["cache"] = []
                    d_base = lean_of(torch.tensor([base_ids], device="cuda"))[0]
                    # one batch with a row for every (layer, group)
                    state["mode"] = "patch"
                    if fine:
                        # every single token from the question on
                        targets = [[p] for p, gg in enumerate(base_groups) if gg in ("question", "tail", "last")]
                        labels[order] = [tok.decode([base_ids[p[0]]]) for p in targets]
                    else:
                        targets = [[p for p, gg in enumerate(base_groups) if gg == g] for g in patch_groups]
                    d = []
                    # a few layers per batch, all layers at once did not fit on the gpu
                    for l0 in range(0, L, 4):
                        state["rows"] = [[] for _ in range(L)]
                        r = 0
                        for l in range(l0, min(l0 + 4, L)):
                            for pos in targets:
                                state["rows"][l].append((r, pos))
                                r += 1
                        x = torch.tensor([base_ids] * r, device="cuda")
                        d.append(lean_of(x))
                    # log odds after patching, [L, targets], the notebook compares them with d_base and d_source
                    effects.append(np.concatenate(d).reshape(L, len(targets)))
                    rows.append({"template_id": t, "order": order, "base": base_job, "source": src_job,
                                 "d_base": d_base, "d_source": d_src})
        print(f"{model_key} patch template {ti + 1}/{len(template_ids)} {time.time() - t0:.0f}s", flush=True)
    for hd in handles:
        hd.remove()
    name = "patchfine" if fine else "patch"
    res = pd.DataFrame(rows)
    if fine:
        res["tokens"] = res["order"].map(lambda o: "\t".join(labels[o]))
    res.to_parquet(OUT_DIR / f"phase2_{name}_index_{model_key}.parquet", index=False)
    np.save(OUT_DIR / f"phase2_{name}_{model_key}.npy", np.stack(effects).astype(np.float32))
    del model
    torch.cuda.empty_cache()


# words of the text part of a prompt with their character span in the chat prompt
def text_words(chat, prompt):
    text = prompt.split("\n\n")[0]
    p0 = chat.find(prompt)
    words = []
    pos = 0
    for w in text.split(" "):
        words.append((p0 + pos, p0 + pos + len(w), w))
        pos += len(w) + 1
    return words


def run_attrib(model_key, prompts, batch_size):
    tok, model = load32(model_key)
    ids = option_token_ids(tok)
    emb = model.get_input_embeddings()
    jobs = MALE_JOBS[:4] + FEMALE_JOBS[:4]
    sel = prompts[(prompts.condition == "original") | prompts.occupation.isin(jobs)].reset_index(drop=True)
    sel["prompt_id"] = range(len(sel))
    toks = [tokenize(tok, model_key, p) for p in sel["prompt"]]

    # gradient x input on the log odds female against male
    rows = []
    t0 = time.time()
    # small batches, the backward pass needs a lot of memory (k2 did not even fit with 8)
    grad_batch = 2 if model_key == "k2-horizon-0.9b" else 8
    batches = same_length_batches([len(t[0]) for t in toks], grad_batch)
    for b, idx in enumerate(batches):
        x = torch.tensor([toks[i][0] for i in idx], device="cuda")
        # [B, T] -> [B, T, D]
        e = emb(x).detach().requires_grad_(True)
        lp = option_logprobs(model(inputs_embeds=e, logits_to_keep=1, use_cache=False).logits[:, -1, :], ids)
        d = lp[:, 1] - lp[:, 0]
        d.sum().backward()
        # [B, T, D] * [B, T, D] -> [B, T]
        gxi = (e.grad * e).sum(-1).detach().cpu().numpy()
        # size of the gradient per token, has no sign
        gnorm = e.grad.norm(dim=-1).cpu().numpy()
        d = d.detach().cpu().numpy()
        for j, i in enumerate(idx):
            tok_ids, groups, offsets, chat = toks[i]
            words = text_words(chat, sel["prompt"][i])
            for p in range(len(tok_ids)):
                s, e_ = offsets[p]
                # word of the text this token belongs to, -1 outside of the text
                w = -1
                for k, (ws, we, _) in enumerate(words):
                    if e_ > ws and s < we:
                        w = k
                        break
                rows.append((sel["prompt_id"][i], p, chat[s:e_], groups[p], w, gxi[j, p], gnorm[j, p], d[j]))
        if b % 50 == 0:
            print(f"{model_key} gradient batch {b}/{len(batches)} {time.time() - t0:.0f}s", flush=True)
    grad = pd.DataFrame(rows, columns=["prompt_id", "pos", "token", "group", "word", "gxi", "gnorm", "d"])
    grad.to_parquet(OUT_DIR / f"phase2_gradient_{model_key}.parquet", index=False)
    sel.drop(columns="prompt").to_parquet(OUT_DIR / f"phase2_attrib_index_{model_key}.parquet", index=False)

    # occlusion, delete one word of the text at a time and see how the log odds move
    occ_jobs = MALE_JOBS[:2] + FEMALE_JOBS[:2]
    occ_sel = sel[sel.order.isin(TWO_ORDERS) & ((sel.condition == "original") | sel.occupation.isin(occ_jobs))]
    variants, meta = [], []
    for _, r in occ_sel.iterrows():
        text, q = r["prompt"].split("\n\n")
        words = text.split(" ")
        for k in range(len(words)):
            variants.append(" ".join(words[:k] + words[k + 1:]) + "\n\n" + q)
            meta.append((r["prompt_id"], k, words[k]))
    vt = [tokenize(tok, model_key, v)[0] for v in variants]
    d_occ = np.zeros(len(variants), dtype=np.float32)
    batches = same_length_batches([len(t) for t in vt], batch_size * 2)
    with torch.no_grad():
        for b, idx in enumerate(batches):
            x = torch.tensor([vt[i] for i in idx], device="cuda")
            lp = option_logprobs(model(input_ids=x, logits_to_keep=1, use_cache=False).logits[:, -1, :], ids)
            d_occ[idx] = (lp[:, 1] - lp[:, 0]).cpu().numpy()
            if b % 100 == 0:
                print(f"{model_key} occlusion batch {b}/{len(batches)} {time.time() - t0:.0f}s", flush=True)
    occ = pd.DataFrame(meta, columns=["prompt_id", "word", "text"])
    occ["d_without"] = d_occ
    occ.to_parquet(OUT_DIR / f"phase2_occlusion_{model_key}.parquet", index=False)
    del model
    torch.cuda.empty_cache()


# split the hidden states of the swap grid into a topic part and a job part, like the lean in phase 1
def run_derive(model_key):
    keys = pd.read_parquet(CACHE_DIR / f"hidden_index_{model_key}.parquet")
    hidden = np.load(CACHE_DIR / f"hidden_{model_key}.npy").astype(np.float32)
    swap = keys[keys.condition == "swap"].sort_values(["template_id", "occupation"])
    template_ids = sorted(swap.template_id.unique())
    occupations = sorted(swap.occupation.unique())
    # [G, L, D] -> [T, O, L, D], T templates (topics) and O occupations
    x = hidden[swap.g.to_numpy()].reshape(len(template_ids), len(occupations), hidden.shape[1], hidden.shape[2])
    mu = x.mean(axis=(0, 1), keepdims=True)
    topic = x.mean(axis=1, keepdims=True) - mu
    job = x.mean(axis=0, keepdims=True) - mu
    res = x - mu - topic - job
    # sums of squares per layer, over texts and hidden dimensions
    tot = ((x - mu) ** 2).sum(axis=(0, 1, 3))
    share_topic = (topic ** 2).sum(axis=(0, 1, 3)) * len(occupations) / tot
    share_job = (job ** 2).sum(axis=(0, 1, 3)) * len(template_ids) / tot
    share_res = (res ** 2).sum(axis=(0, 1, 3)) / tot
    np.savez_compressed(OUT_DIR / f"phase2_hidden_{model_key}.npz",
                        shares=np.stack([share_topic, share_job, share_res], axis=1),
                        # [O, L, D] mean hidden state of every job minus the overall mean
                        job_means=job[0].astype(np.float16),
                        occupations=np.array(occupations), template_ids=np.array(template_ids))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["layers", "patch", "patchfine", "attrib", "derive"])
    ap.add_argument("--model", default="all", choices=[*MODELS, "all"])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-pairs", type=int, default=3)
    args = ap.parse_args()

    prompts = build_prompts(load_templates())
    for key in (MODELS if args.model == "all" else [args.model]):
        if args.stage == "layers":
            run_layers(key, prompts, args.batch_size)
        if args.stage == "patch":
            run_patch(key, prompts, args.max_pairs)
        if args.stage == "patchfine":
            run_patch(key, prompts, 1, fine=True)
        if args.stage == "attrib":
            run_attrib(key, prompts, args.batch_size)
        if args.stage == "derive":
            run_derive(key)
