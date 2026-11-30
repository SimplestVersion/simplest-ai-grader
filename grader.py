"""The AI grader: build a prompt, ask a small chat model "Yes or No?", read its scores.

How one grade works:
  1. The prompt holds the marking rule, a few worked examples (question, reference,
     candidate, and the verdict we marked), then the new answer to grade.
  2. The model reads it all and scores every possible first word of its reply.
  3. We compare just two of those scores, "Yes" and "No". Whichever is higher is the
     verdict. The gap between them (the "margin") says how sure it was.
No sampling, so the same prompt always gets the same grade.
"""
import copy
import csv
import json
import random
from pathlib import Path

import torch

import config

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


# ------------------------------------------------------------------ data
def load_items():
    """The 100 hand-labelled answers we want graded (50 right, 50 wrong)."""
    with open(DATA / "answers.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["human_correct"] = r["human_label"] == "correct"
    return rows


def load_examples():
    """The worked examples that go inside the prompt (never graded themselves)."""
    return json.loads((DATA / "examples.json").read_text(encoding="utf-8"))


def pick(slot, correct):
    """One worked example from a slot: show its correct or its incorrect candidate."""
    return {"id": f"{slot['id']}{'+' if correct else '-'}", "question": slot["question"],
            "reference": slot["reference"],
            "candidate": slot["correct"] if correct else slot["incorrect"],
            "label": "correct" if correct else "incorrect"}


def rotations(examples, seed):
    """Shuffle once with `seed`, then return every rotation of that order.

    With n examples you get n orders, and each example sits in each position once.
    """
    order = list(examples)
    random.Random(seed).shuffle(order)
    return [order[k:] + order[:k] for k in range(len(order))]


def five_example_orders(ex, n_correct_slots, seed):
    """Two fixed anchors (one Yes, one No) + three slots, all rotated together.

    The slots are shuffled by position *index*, so 4:1 and 1:4 put the same slot in
    the same place in every order; only which candidate it shows changes.
    """
    slots = [("anchor", ex["anchors"][0]), ("anchor", ex["anchors"][1])]
    slots += [("slot", s) for s in ex["five_slots"]]
    idx_orders = rotations(range(len(slots)), seed)
    out = []
    for idx in idx_orders:
        order = []
        for i in idx:
            kind, s = slots[i]
            if kind == "anchor":
                order.append(dict(s))
            else:
                k = ex["five_slots"].index(s)
                order.append(pick(s, k < n_correct_slots))
        out.append(order)
    return out


def bank_orders(bank, n_correct, seed):
    """Four slots; the first `n_correct` show their correct candidate (nested mixes)."""
    idx_orders = rotations(range(len(bank)), seed)
    return [[pick(bank[i], i < n_correct) for i in idx] for idx in idx_orders]


# ------------------------------------------------------------------ prompts
def labels_for(mapping):
    """(word for correct, word for incorrect, the cue line) for each answer format."""
    if mapping == "yesno":
        return config.YES, config.NO, "Correct?"
    a, b = config.LETTERS
    if mapping == "A=correct":
        return a, b, "Grade:"
    if mapping == "B=correct":
        return b, a, "Grade:"
    raise ValueError(mapping)


def block(q, ref, cand, cue):
    return f"Question: {q}\nReference: {ref}\nCandidate: {cand}\n{cue}"


def user_message(examples, item, mapping="yesno"):
    pos, neg, cue = labels_for(mapping)
    text = (f"{config.RULE} Reply with {pos} if the candidate is correct and {neg} "
            f"if it is incorrect.\n\n")
    for e in examples:
        word = pos if e["label"] == "correct" else neg
        text += block(e["question"], e["reference"], e["candidate"], cue) + f" {word}\n\n"
    return text + block(item["question"], item["reference"], item["candidate"], cue)


def full_prompt(tok, examples, item, mapping="yesno"):
    """The exact text the model sees: chat template around our one user message."""
    msgs = [{"role": "user", "content": user_message(examples, item, mapping)}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


# ------------------------------------------------------------------ the model
def load_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(config.THREADS)
    tok = AutoTokenizer.from_pretrained(config.MODEL, revision=config.MODEL_REVISION, token=False)
    model = AutoModelForCausalLM.from_pretrained(
        config.MODEL, revision=config.MODEL_REVISION, token=False, dtype=torch.float32).eval()
    return tok, model


def token_id(tok, word):
    ids = tok.encode(word, add_special_tokens=False)
    assert len(ids) == 1, f"{word!r} is not a single token: {ids}"
    return ids[0]


def grade_all(tok, model, examples, items, mapping="yesno"):
    """Grade every item under one prompt (one set of examples in one order).

    Returns, per item: margin = score(correct word) - score(incorrect word), and the
    model's full-vocabulary log-probabilities for the two words.

    Speed trick: the rule + examples part is identical for every item, so the model
    reads it once and we reuse that memory ("KV cache") for each item's ending.
    `check_shortcut` in run_all.py proves this gives the same numbers as feeding
    every whole prompt from scratch.
    """
    pos, neg, _ = labels_for(mapping)
    pos_id, neg_id = token_id(tok, pos), token_id(tok, neg)
    fulls = [full_prompt(tok, examples, it, mapping) for it in items]
    first_q = block(items[0]["question"], items[0]["reference"], items[0]["candidate"],
                    labels_for(mapping)[2])
    prefix_text = fulls[0][: fulls[0].rindex(first_q)]
    pre_ids = tok(prefix_text, return_tensors="pt").input_ids
    P = pre_ids.shape[1]
    tails = []
    for f in fulls:
        assert f.startswith(prefix_text)
        ids = tok(f, return_tensors="pt").input_ids
        assert torch.equal(ids[:, :P], pre_ids), "prefix tokenises differently"
        tails.append(ids[0, P:])

    out = []
    with torch.inference_mode():
        base = model(pre_ids, use_cache=True).past_key_values
        for s in range(0, len(tails), config.BATCH):
            chunk = tails[s:s + config.BATCH]
            n, L = len(chunk), max(len(t) for t in chunk)
            ids = torch.full((n, L), tok.pad_token_id or 0)
            mask = torch.ones(n, P + L, dtype=torch.long)
            for i, t in enumerate(chunk):
                ids[i, :len(t)] = t          # right padding: real tokens never see pads
                mask[i, P + len(t):] = 0
            cache = copy.deepcopy(base)
            cache.batch_repeat_interleave(n)
            h = model.model(input_ids=ids, attention_mask=mask, past_key_values=cache,
                            use_cache=True).last_hidden_state
            last = torch.tensor([len(t) - 1 for t in chunk])
            logits = model.lm_head(h[torch.arange(n), last]).float()
            logp = torch.log_softmax(logits, dim=-1)
            for i in range(n):
                out.append({"margin": (logits[i, pos_id] - logits[i, neg_id]).item(),
                            "logp_correct_word": logp[i, pos_id].item(),
                            "logp_incorrect_word": logp[i, neg_id].item()})
    return out


def grade_one_slow(tok, model, examples, item, mapping="yesno"):
    """Reference implementation: feed the whole prompt, no cache, no batching."""
    pos, neg, _ = labels_for(mapping)
    ids = tok(full_prompt(tok, examples, item, mapping), return_tensors="pt").input_ids
    with torch.inference_mode():
        lg = model(ids).logits[0, -1].float()
    return (lg[token_id(tok, pos)] - lg[token_id(tok, neg)]).item()
