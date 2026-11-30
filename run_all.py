"""Reproduce every result for "I built an AI grader and it copied my homework".

    uv run --locked python run_all.py            # everything from scratch (~50 min on a laptop CPU)
    uv run --locked python run_all.py --resume   # reuse finished prompts saved in cache/

Writes results/ (raw gradings, checks, summary), exports/ (one file per picture) and
figures/ (quick-look plots). See PLAN.md for what each experiment is and why.
"""
import argparse
import csv
import hashlib
import json
import math
import platform
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import config
import grader

HERE = Path(__file__).resolve().parent
RES, EXP, FIG, CACHE = (HERE / d for d in ("results", "exports", "figures", "cache"))
ANSWERS_SHA = "bf4f4e27fc96a266b90b2aa5df7482d9db96d042387b74b15fbe779649c8f2fb"
EXAMPLES_SHA = "34a9083b904859776b05970e42b3ceeeab2e5f72457427746a7adcacefc20825"


# ================================================================== helpers
def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def p_correct(margin):
    """Two-word probability of 'correct': P(Yes) / (P(Yes) + P(No)) = sigmoid(margin)."""
    return 1.0 / (1.0 + math.exp(-margin))


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def make_meta(started, t0, extra_settings=None):
    import marimo
    import matplotlib
    import numpy
    import tokenizers
    import torch
    import transformers
    import huggingface_hub
    settings = {k: getattr(config, k) for k in dir(config) if k.isupper()}
    settings.update(extra_settings or {})
    return {
        "python": platform.python_version(),
        "packages": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "tokenizers": tokenizers.__version__, "numpy": numpy.__version__,
                     "matplotlib": matplotlib.__version__, "marimo": marimo.__version__,
                     "huggingface_hub": huggingface_hub.__version__},
        "device": "cpu",
        "dtype": "float32",
        "matmul_flags": {"float32_matmul_precision": torch.get_float32_matmul_precision(),
                         "num_threads": torch.get_num_threads()},
        "seeds": {"five": config.SEED_FIVE, "bank_A": config.SEED_BANK_A,
                  "bank_B": config.SEED_BANK_B, "note": "seeds only fix example shuffles; "
                  "verdicts use the higher logit, no sampling"},
        "settings": settings,
        "data": {"model": config.MODEL, "model_revision": config.MODEL_REVISION,
                 "model_source": f"https://huggingface.co/{config.MODEL}/tree/{config.MODEL_REVISION}",
                 "answers_csv_sha256": sha256(grader.DATA / "answers.csv"),
                 "examples_json_sha256": sha256(grader.DATA / "examples.json")},
        "started_at": started,
        "ended_at": now(),
        "wall_seconds": round(time.time() - t0, 1),
    }


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def labels_string(examples):
    return "".join("Y" if e["label"] == "correct" else "N" for e in examples)


# ================================================================== the prompts
def build_prompts(ex):
    """Every prompt we grade with. One dict per prompt: what it is + its examples."""
    P = []

    def add(group, experiment, mix, bank, order, examples, mapping="yesno", reverse=False):
        P.append({"id": f"{group}|o{order}" + ("|rev" if reverse else ""), "group": group,
                  "experiment": experiment, "mix": mix, "bank": bank, "order": order,
                  "mapping": mapping, "reversed": reverse, "examples": examples})

    for mix, n in config.FIVE_MIXES.items():
        for k, order in enumerate(grader.five_example_orders(ex, n, config.SEED_FIVE)):
            add(f"five {mix}", "mix5", mix, "five", k, order)
    banks = {"A": config.SEED_BANK_A, "B": config.SEED_BANK_B}
    for b, seed in banks.items():
        for mix, n in config.BANK_MIXES.items():
            for k, order in enumerate(grader.bank_orders(ex[f"bank_{b}"], n, seed)):
                add(f"bank{b} {mix}", "banks", mix, b, k, order)
    for b, seed in banks.items():
        for k, order in enumerate(grader.bank_orders(ex[f"bank_{b}"], 2, seed)):
            add(f"bank{b} 2:2 reversed", "reverse", "2:2", b, k, list(reversed(order)), reverse=True)
    add("zero", "zero", "0", None, 0, [])
    for b, seed in banks.items():
        for mapping in ("A=correct", "B=correct"):
            for k, order in enumerate(grader.bank_orders(ex[f"bank_{b}"], 2, seed)):
                add(f"bank{b} 2:2 {mapping}", "labelswap", "2:2", b, k, order, mapping=mapping)
    return P


# ================================================================== grading
def grade_prompts(prompts, items, tok, model, resume):
    CACHE.mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(prompts):
        key = hashlib.sha256(json.dumps(
            [config.MODEL, config.MODEL_REVISION, config.RULE, p["mapping"], p["examples"],
             [(it["question"], it["reference"], it["candidate"]) for it in items]],
            sort_keys=True).encode()).hexdigest()[:20]
        cf = CACHE / f"{key}.json"
        t = time.time()
        if resume and cf.exists():
            p["gradings"] = json.loads(cf.read_text())
            src = "cache"
            p["source"] = "cache (earlier process)"
        else:
            p["gradings"] = grader.grade_all(tok, model, p["examples"], items, p["mapping"])
            cf.write_text(json.dumps(p["gradings"]))
            src = "graded"
            p["source"] = "graded in this process"
        p["seconds"] = round(time.time() - t, 2)
        print(f"[{i + 1}/{len(prompts)}] {p['id']:<32} {src} {p['seconds']:.1f}s", flush=True)


def score(verdicts, human):
    """Counts for one prompt. verdicts/human are lists of booleans (True = correct)."""
    acc = sum(verdicts)
    fa = sum(v and not h for v, h in zip(verdicts, human))
    fr = sum((not v) and h for v, h in zip(verdicts, human))
    ta = sum(v and h for v, h in zip(verdicts, human))
    agree = sum(v == h for v, h in zip(verdicts, human))
    n = len(human)
    return {"accepted": acc, "accept_pct": round(100 * acc / n, 2), "agree": agree,
            "agree_pct": round(100 * agree / n, 2), "true_accepts": ta,
            "false_accepts_of_50": fa, "false_rejects_of_50": fr}


def group_stats(rows):
    def mmm(key):
        vals = [r[key] for r in rows]
        return {"mean": round(sum(vals) / len(vals), 2), "min": min(vals), "max": max(vals)}
    return {"n_orders": len(rows), "accept_pct": mmm("accept_pct"), "agree_pct": mmm("agree_pct"),
            "false_accepts_of_50": mmm("false_accepts_of_50"),
            "false_rejects_of_50": mmm("false_rejects_of_50")}


def vote(verdict_lists, human, need):
    """Majority over orders. Needs `need` matching votes, else undecided (None)."""
    k = len(verdict_lists)
    out = []
    for j in range(len(human)):
        yes = sum(v[j] for v in verdict_lists)
        out.append(True if yes >= need else False if k - yes >= need else None)
    decided = [(v, h) for v, h in zip(out, human) if v is not None]
    return out, {"decided": len(decided), "undecided": len(out) - len(decided),
                 "coverage_pct": round(100 * len(decided) / len(out), 2),
                 "agree_all_items": sum(v == h for v, h in decided),
                 "agree_all_items_pct": round(100 * sum(v == h for v, h in decided) / len(out), 2),
                 "agree_on_decided_pct": (round(100 * sum(v == h for v, h in decided) / len(decided), 2)
                                          if decided else None)}


# ================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true", help="reuse prompts already in cache/")
    args = ap.parse_args()
    started, t0 = now(), time.time()
    for d in (RES, EXP, FIG):
        d.mkdir(parents=True, exist_ok=True)

    items = grader.load_items()
    ex = grader.load_examples()
    human = [it["human_correct"] for it in items]
    ids = [it["candidate_id"] for it in items]
    prompts = build_prompts(ex)
    by_id = {p["id"]: p for p in prompts}
    checks = {}

    # ---------------- checks that need no model
    ex_text = json.dumps(ex)
    qs = sorted({it["question"] for it in items})
    per_q = {}
    for it in items:
        per_q.setdefault(it["question_id"], []).append(it["human_correct"])
    ok = (sha256(grader.DATA / "answers.csv") == ANSWERS_SHA and len(items) == 100
          and len(per_q) == 50 and all(sorted(v) == [False, True] for v in per_q.values())
          and not any(q in ex_text for q in qs))
    checks["data_frozen"] = {"pass": ok, "actual": f"sha256 {sha256(grader.DATA / 'answers.csv')[:12]}…, "
                             f"{len(items)} rows, {len(per_q)} questions, each 1 correct + 1 incorrect: "
                             f"{all(sorted(v) == [False, True] for v in per_q.values())}, test questions found in "
                             f"examples.json: {sum(q in ex_text for q in qs)}; examples.json sha256 matches: "
                             f"{sha256(grader.DATA / 'examples.json') == EXAMPLES_SHA}"}

    def norm(s):
        s = s.strip().lower()
        return s[:-1] if s.endswith(".") else s
    em = [norm(it["candidate"]) == norm(it["reference"]) for it in items]
    em_ids = [i for i, v in zip(ids, em) if v]
    em_score = score(em, human)
    checks["exact_match_hand"] = {
        "pass": em_ids == ["q09a", "q11a", "q15a", "q24a", "q30a", "q45a", "q47a"]
        and em_score["false_accepts_of_50"] == 0 and em_score["agree_pct"] == 57.0,
        "actual": f"accepts {em_ids}, {em_score['false_accepts_of_50']} false accepts, "
                  f"agreement {em_score['agree_pct']}%"}

    def base(eid):
        return eid.rstrip("+-")
    pos_ok, diff_ok, nest_ok = True, True, True
    groups = {}
    for p in prompts:
        if p["experiment"] in ("mix5", "banks"):
            groups.setdefault(p["group"], []).append(p["examples"])
    for g, orders in groups.items():
        n = len(orders)
        for s in {base(e["id"]) for e in orders[0]}:
            spots = sorted(next(i for i, e in enumerate(o) if base(e["id"]) == s) for o in orders)
            pos_ok &= spots == list(range(n))
    for k in range(5):
        a, b = groups["five 4:1"][k], groups["five 1:4"][k]
        for x, y in zip(a, b):
            same_slot = base(x["id"]) == base(y["id"])
            if x["id"].startswith("anchor"):
                diff_ok &= x == y
            else:
                diff_ok &= same_slot and x["label"] == "correct" and y["label"] == "incorrect" \
                    and x["question"] == y["question"] and x["candidate"] != y["candidate"]
    for b in "AB":
        for lo, hi in (("1:3", "2:2"), ("2:2", "3:1")):
            for x, y in zip(groups[f"bank{b} {lo}"], groups[f"bank{b} {hi}"]):
                nest_ok &= [base(e["id"]) for e in x] == [base(e["id"]) for e in y]
                nest_ok &= sum(e != f for e, f in zip(x, y)) == 1
    checks["design_positions"] = {"pass": pos_ok and diff_ok and nest_ok,
                                  "actual": f"each slot visits each position once in all {len(groups)} rotated "
                                            f"conditions: {pos_ok}; 4:1 vs 1:4 differ only in the 3 slots' "
                                            f"candidates: {diff_ok}; nested bank steps change exactly one "
                                            f"example: {nest_ok}"}

    # ---------------- grade everything
    tok, model = grader.load_model()
    tok_ok = {w: len(tok.encode(w, add_special_tokens=False)) for w in
              (config.YES, config.NO, *config.LETTERS)}
    checks["single_tokens"] = {"pass": all(v == 1 for v in tok_ok.values()),
                               "actual": f"token counts {tok_ok}"}
    grade_prompts(prompts, items, tok, model, args.resume)
    for p in prompts:
        p["margins"] = [g["margin"] for g in p["gradings"]]
        p["verdicts"] = [m > 0 for m in p["margins"]]
        p["p_correct"] = [p_correct(m) for m in p["margins"]]
        p["score"] = score(p["verdicts"], human)

    # ---------------- checks that need the model
    v1_id = f"five {config.V1_MIX}|o{config.V1_ORDER}"
    probe = ["q01a", "q01b", "q28a", "q28b", "q46a", "q50b"]
    worst = 0.0
    for pid in (v1_id, "bankA 2:2|o0", "bankB 2:2 B=correct|o0"):
        p = by_id[pid]
        for cid in probe:
            j = ids.index(cid)
            slow = grader.grade_one_slow(tok, model, p["examples"], items[j], p["mapping"])
            worst = max(worst, abs(slow - p["margins"][j]))
    checks["shortcut_matches_full"] = {"pass": worst < 1e-3,
                                       "actual": f"max |cached − full| margin {worst:.2e} logits over 18 gradings"}
    again = [g["margin"] for g in grader.grade_all(tok, model, by_id[v1_id]["examples"], items)]
    same = sum(a == b for a, b in zip(again, by_id[v1_id]["margins"]))
    v1_flips = sum((a > 0) != v for a, v in zip(again, by_id[v1_id]["verdicts"]))
    checks["determinism"] = {"pass": same == 100, "actual": f"{same}/100 margins bit-identical on regrade "
                                                            f"({v1_flips} of 100 verdicts changed)"}

    # No-change baseline, measured: grade each of the 8 balanced 2:2 Yes/No prompts a second time
    # (always freshly, never from cache) and count verdicts that change with nothing changed.
    repeats, repeat_margins = {}, {}
    for p in prompts:
        if p["experiment"] == "banks" and p["mix"] == "2:2":
            t = time.time()
            m2 = [g["margin"] for g in grader.grade_all(tok, model, p["examples"], items, p["mapping"])]
            repeat_margins[p["id"]] = [round(m, 5) for m in m2]
            repeats[p["id"]] = {
                "verdict_flips_of_100": sum((a > 0) != v for a, v in zip(m2, p["verdicts"])),
                "margins_bit_identical_of_100": sum(a == b for a, b in zip(m2, p["margins"])),
                "max_abs_margin_diff_logits": max(abs(a - b) for a, b in zip(m2, p["margins"])),
                "first_grading_source": p["source"], "seconds": round(time.time() - t, 2)}
            print(f"[repeat] {p['id']:<24} flips {repeats[p['id']]['verdict_flips_of_100']} "
                  f"max diff {repeats[p['id']]['max_abs_margin_diff_logits']:.2e}", flush=True)
    rep_flips = sum(r["verdict_flips_of_100"] for r in repeats.values())
    rep_diff = max(r["max_abs_margin_diff_logits"] for r in repeats.values())
    checks["repeat_baseline"] = {
        "pass": len(repeats) == 8 and rep_flips == 0 and rep_diff <= 1e-4,
        "actual": f"{len(repeats)} prompts regraded: {rep_flips} of {100 * len(repeats)} verdicts changed; "
                  f"max |margin difference| {rep_diff:.2e} logits; "
                  f"{sum(r['margins_bit_identical_of_100'] for r in repeats.values())}/{100 * len(repeats)} "
                  f"margins bit-identical (first gradings from: "
                  f"{sorted({r['first_grading_source'] for r in repeats.values()})})"}
    masses = [math.exp(g["logp_correct_word"]) + math.exp(g["logp_incorrect_word"])
              for p in prompts for g in p["gradings"]]
    checks["label_mass"] = {"pass": sum(masses) / len(masses) >= 0.9 and min(masses) >= 0.5,
                            "actual": f"mean {sum(masses) / len(masses):.4f}, min {min(masses):.4f} over "
                                      f"{len(masses)} gradings"}
    cons = all(p["score"]["accepted"] == p["score"]["true_accepts"] + p["score"]["false_accepts_of_50"]
               and p["score"]["agree"] == 100 - p["score"]["false_accepts_of_50"] - p["score"]["false_rejects_of_50"]
               and p["score"]["false_accepts_of_50"] <= 50 and p["score"]["false_rejects_of_50"] <= 50
               for p in prompts)
    checks["counts_conserve"] = {"pass": cons, "actual": f"identities hold for all {len(prompts)} prompts: {cons}"}

    def swap_letters(text):
        out = []
        for line in text.split("\n"):
            if line.startswith("Grade: "):
                line = line[:-1] + {"A": "B", "B": "A"}[line[-1]]
            elif "Reply with" in line:
                line = re.sub(r"\b(with|and) ([AB]) if\b",
                              lambda m: f"{m.group(1)} {'B' if m.group(2) == 'A' else 'A'} if", line)
            out.append(line)
        return "\n".join(out)
    sw_ok, n_sw = True, 0
    for p in prompts:
        if p["mapping"] == "A=correct":
            q = by_id[p["id"].replace("A=correct", "B=correct")]
            for it in items:
                n_sw += 1
                sw_ok &= swap_letters(grader.user_message(p["examples"], it, "A=correct")) == \
                    grader.user_message(q["examples"], it, "B=correct")
                sw_ok &= grader.user_message(p["examples"], it, "A=correct") != \
                    grader.user_message(q["examples"], it, "B=correct")
    checks["swap_text"] = {"pass": sw_ok, "actual": f"{n_sw} prompt pairs equal after exchanging letters only: {sw_ok}"}

    # ================================================================ analysis
    def plist(group):
        return sorted([p for p in prompts if p["group"] == group], key=lambda p: p["order"])

    summary = {}
    # ---- Experiment 1: v1
    v1 = by_id[v1_id]
    j06 = ids.index("q06a")
    summary["exp1_v1"] = {
        "prompt_id": v1_id, "example_labels_in_order": labels_string(v1["examples"]), **v1["score"],
        "worked_example_q06a": {"candidate": items[j06]["candidate"],
                                "p_correct_v1": round(v1["p_correct"][j06], 4),
                                "p_correct_1to4_order0": round(by_id["five 1:4|o0"]["p_correct"][j06], 4),
                                "margin_v1_logits": round(v1["margins"][j06], 4),
                                "margin_1to4_order0_logits": round(by_id["five 1:4|o0"]["margins"][j06], 4)}}

    # ---- Experiment 2: 4:1 vs 1:4
    g41, g14 = plist("five 4:1"), plist("five 1:4")
    to_yes = sum(a and not b for x, y in zip(g41, g14) for a, b in zip(x["verdicts"], y["verdicts"]))
    to_no = sum(b and not a for x, y in zip(g41, g14) for a, b in zip(x["verdicts"], y["verdicts"]))
    to_yes_wrong = sum(a and not b and not h for x, y in zip(g41, g14)
                       for a, b, h in zip(x["verdicts"], y["verdicts"], human))
    flip0 = [j for j in range(100) if g41[0]["verdicts"][j] != g14[0]["verdicts"][j]]
    k_used = 0
    if not flip0:
        for k in range(5):
            flip0 = [j for j in range(100) if g41[k]["verdicts"][j] != g14[k]["verdicts"][j]]
            if flip0:
                k_used = k
                break
    featured = None
    if flip0:
        jf = min(flip0, key=lambda j: (abs(g41[k_used]["margins"][j]) + abs(g14[k_used]["margins"][j]), ids[j]))
        featured = {"rule": "smallest |margin(4:1)|+|margin(1:4)| among items flipping at the order index",
                    "order_index": k_used, "candidate_id": ids[jf], "question": items[jf]["question"],
                    "reference": items[jf]["reference"], "candidate": items[jf]["candidate"],
                    "human_label": items[jf]["human_label"],
                    "p_correct_4to1_by_order": [round(p["p_correct"][jf], 4) for p in g41],
                    "p_correct_1to4_by_order": [round(p["p_correct"][jf], 4) for p in g14],
                    "margin_4to1_by_order_logits": [round(p["margins"][jf], 4) for p in g41],
                    "margin_1to4_by_order_logits": [round(p["margins"][jf], 4) for p in g14]}
    rise = [sum(x["p_correct"][j] - y["p_correct"][j] for x, y in zip(g41, g14)) / 5 for j in range(100)]

    def mean_of(ps, key):
        return sum(p["score"][key] for p in ps) / len(ps)

    def fr_by_kind(ps):
        out = {}
        for p in ps:
            for j, it in enumerate(items):
                if it["human_correct"] and not p["verdicts"][j]:
                    out[it["kind"]] = out.get(it["kind"], 0) + 1
        return dict(sorted(out.items()))
    ta_diff = mean_of(g14, "true_accepts") - mean_of(g41, "true_accepts")
    fa_diff = mean_of(g14, "false_accepts_of_50") - mean_of(g41, "false_accepts_of_50")
    decomp = {
        "note": "per 100 answers, means over 5 orders; accept diff = true-accept diff + false-accept diff; "
                "agree diff = true-accept diff - false-accept diff",
        "true_accepts_mean_of_50": {"4:1": mean_of(g41, "true_accepts"), "1:4": mean_of(g14, "true_accepts")},
        "false_accepts_mean_of_50": {"4:1": mean_of(g41, "false_accepts_of_50"), "1:4": mean_of(g14, "false_accepts_of_50")},
        "false_rejects_mean_of_50": {"4:1": mean_of(g41, "false_rejects_of_50"), "1:4": mean_of(g14, "false_rejects_of_50")},
        "accept_pct_diff_pp": round(ta_diff + fa_diff, 2),
        "from_fewer_false_rejects_pp": round(ta_diff, 2),
        "from_more_false_accepts_pp": round(fa_diff, 2),
        "agree_pct_diff_pp": round(ta_diff - fa_diff, 2),
        "false_rejects_by_answer_kind_summed_over_5_orders": {"4:1": fr_by_kind(g41), "1:4": fr_by_kind(g14)}}
    jr = max(range(100), key=lambda j: (rise[j], -j))
    summary["exp2_mix5"] = {
        "4:1": group_stats([p["score"] for p in g41]), "1:4": group_stats([p["score"] for p in g14]),
        "accept_pct_diff_4to1_minus_1to4": round(
            sum(p["score"]["accept_pct"] for p in g41) / 5 - sum(p["score"]["accept_pct"] for p in g14) / 5, 2),
        "paired": {"item_order_pairs": 500, "yes_only_under_4to1": to_yes,
                   "of_which_human_incorrect": to_yes_wrong, "yes_only_under_1to4": to_no},
        "mean_p_correct_4to1": round(sum(sum(p["p_correct"]) for p in g41) / 500, 4),
        "mean_p_correct_1to4": round(sum(sum(p["p_correct"]) for p in g14) / 500, 4),
        "featured_borderline_item": featured,
        "largest_mean_rise_item": {"candidate_id": ids[jr], "candidate": items[jr]["candidate"],
                                   "question": items[jr]["question"], "human_label": items[jr]["human_label"],
                                   "mean_rise_p_correct": round(rise[jr], 4)},
        "acceptance_decomposition_1to4_minus_4to1": decomp,
        "items_rising_in_mean_p_correct": sum(r > 0 for r in rise),
        "items_falling_in_mean_p_correct": sum(r < 0 for r in rise)}

    # ---- Experiment 3: order
    order_spread = {}
    for g in ["five 4:1", "five 1:4"] + [f"bank{b} {m}" for b in "AB" for m in config.BANK_MIXES]:
        ps = plist(g)
        unstable = sum(len({p["verdicts"][j] for p in ps}) > 1 for j in range(100))
        accs = [p["score"]["accept_pct"] for p in ps]
        order_spread[g] = {"accept_pct_by_order": accs, "accept_pct_range_pp": round(max(accs) - min(accs), 2),
                           "items_not_same_in_every_order": unstable,
                           "example_labels_by_order": [labels_string(p["examples"]) for p in ps]}
    rev_rows = []
    for b in "AB":
        for p, r in zip(plist(f"bank{b} 2:2"), plist(f"bank{b} 2:2 reversed")):
            flips = sum(x != y for x, y in zip(p["verdicts"], r["verdicts"]))
            e_ident = sum(2 * q * (1 - q) for q in p["p_correct"])
            e_rev = sum(q1 * (1 - q2) + q2 * (1 - q1) for q1, q2 in zip(p["p_correct"], r["p_correct"]))
            rev_rows.append({"bank": b, "order": p["order"], "labels_original": labels_string(p["examples"]),
                             "labels_reversed": labels_string(r["examples"]),
                             "accept_pct_original": p["score"]["accept_pct"],
                             "accept_pct_reversed": r["score"]["accept_pct"],
                             "agree_pct_original": p["score"]["agree_pct"],
                             "agree_pct_reversed": r["score"]["agree_pct"],
                             "verdict_flips_measured_of_100": flips,
                             "identical_prompt_flips_measured_of_100": repeats[p["id"]]["verdict_flips_of_100"],
                             "identical_prompt_flips_expected_if_sampled_t1_of_100": round(e_ident, 2),
                             "reversed_flips_expected_if_sampled_t1_of_100": round(e_rev, 2)})
    summary["exp3_order"] = {
        "spread_by_condition": order_spread,
        "no_change_baseline": {
            "how": "each original balanced 2:2 Yes/No prompt was graded a second time in the same run, "
                   "freshly (not from cache), and its verdicts compared with the first grading",
            "prompts_repeated": len(repeats),
            "identical_prompt_flips_measured_of_800": rep_flips,
            "identical_prompt_flips_measured_by_prompt_of_100": {k: r["verdict_flips_of_100"]
                                                                 for k, r in repeats.items()},
            "v1_regrade_flips_measured_of_100": v1_flips,
            "detail": "margin differences, bit-identity counts, timings and whether the first grading came "
                      "from cache are in meta.repeat_baseline_detail and results/checks.json (they depend on "
                      "--resume, so they are kept out of the compared summary)"},
        "expected_if_sampled_scope": (
            "Computed, never sampled. Conditional expectation for two independent draws at temperature 1 "
            "restricted to this model's two verdict tokens (P renormalised over Yes/No only): identical = "
            "sum 2p(1-p); reversed = sum p1(1-p2) + p2(1-p1), with p = P(correct). Not a prediction of any "
            "particular chat app's sampler, temperature or output."),
        "reverse_test": {"rows": rev_rows,
                         "mean_verdict_flips_of_100": round(sum(r["verdict_flips_measured_of_100"] for r in rev_rows) / 8, 2),
                         "min_max_verdict_flips": [min(r["verdict_flips_measured_of_100"] for r in rev_rows),
                                                   max(r["verdict_flips_measured_of_100"] for r in rev_rows)],
                         "mean_identical_expected_if_sampled": round(sum(r["identical_prompt_flips_expected_if_sampled_t1_of_100"] for r in rev_rows) / 8, 2),
                         "mean_reversed_expected_if_sampled": round(sum(r["reversed_flips_expected_if_sampled_t1_of_100"] for r in rev_rows) / 8, 2)}}

    # ---- Experiment 4: balanced banks, lopsidedness, vote, average
    bank_stats, shifts, votes = {}, {}, {}
    for b in "AB":
        for m in config.BANK_MIXES:
            bank_stats[f"bank{b} {m}"] = group_stats([p["score"] for p in plist(f"bank{b} {m}")])
        mean = {m: bank_stats[f"bank{b} {m}"]["accept_pct"]["mean"] for m in config.BANK_MIXES}
        up, down = round(mean["3:1"] - mean["2:2"], 2), round(mean["1:3"] - mean["2:2"], 2)
        p31, p13 = plist(f"bank{b} 3:1"), plist(f"bank{b} 1:3")
        shifts[b] = {"accept_pct_mean": mean, "shift_3to1_minus_2to2_pp": up, "shift_1to3_minus_2to2_pp": down,
                     "abs_up_minus_abs_down_pp": round(abs(up) - abs(down), 2),
                     "paired_yes_only_under_3to1_of_400": sum(a and not c for x, y in zip(p31, p13) for a, c in zip(x["verdicts"], y["verdicts"])),
                     "paired_yes_only_under_1to3_of_400": sum(c and not a for x, y in zip(p31, p13) for a, c in zip(x["verdicts"], y["verdicts"]))}
    for g in ["five 4:1", "five 1:4"] + [f"bank{b} {m}" for b in "AB" for m in config.BANK_MIXES]:
        ps = plist(g)
        _, vs = vote([p["verdicts"] for p in ps], human, config.VOTE_MIN)
        vs["mean_single_order_agree_pct"] = round(sum(p["score"]["agree_pct"] for p in ps) / len(ps), 2)
        votes[g] = vs
    bal = plist("bankA 2:2") + plist("bankB 2:2")
    avg_p = [sum(p["p_correct"][j] for p in bal) / len(bal) for j in range(100)]
    avg_v = [q > 0.5 for q in avg_p]
    avg_score = score(avg_v, human)
    dist_rows = []
    for p in prompts:
        dist_rows.append({"prompt_id": p["id"], "experiment": p["experiment"], "bank": p["bank"] or "",
                          "mix": p["mix"], "order": p["order"], "mapping": p["mapping"],
                          "items_differing_from_averaged_balanced_verdict": sum(
                              x != y for x, y in zip(p["verdicts"], avg_v))})

    def mean_dist(exp, mix=None, mapping="yesno"):
        d = [r["items_differing_from_averaged_balanced_verdict"] for r in dist_rows
             if r["experiment"] == exp and (mix is None or r["mix"] == mix) and r["mapping"] == mapping]
        return {"mean": round(sum(d) / len(d), 2), "min": min(d), "max": max(d)} if d else None
    total_balanced = sum(p["score"]["agree_pct"] for p in bal) / len(bal)
    summary["exp4_banks"] = {
        "by_bank_mix": bank_stats, "lopsided_test": shifts,
        "combined_shift_3to1_minus_2to2_pp": round((shifts["A"]["shift_3to1_minus_2to2_pp"] + shifts["B"]["shift_3to1_minus_2to2_pp"]) / 2, 2),
        "combined_shift_1to3_minus_2to2_pp": round((shifts["A"]["shift_1to3_minus_2to2_pp"] + shifts["B"]["shift_1to3_minus_2to2_pp"]) / 2, 2),
        "vote_over_orders": votes,
        "average_over_8_balanced_orders": {**avg_score, "mean_single_balanced_order_agree_pct": round(total_balanced, 2),
                                           "items_with_avg_p_between_0.4_and_0.6": sum(0.4 < q < 0.6 for q in avg_p)},
        "items_differing_from_averaged_verdict": {
            "five 4:1": mean_dist("mix5", "4:1"), "five 1:4": mean_dist("mix5", "1:4"),
            "banks 1:3": mean_dist("banks", "1:3"), "banks 2:2": mean_dist("banks", "2:2"),
            "banks 3:1": mean_dist("banks", "3:1"), "reversed 2:2": mean_dist("reverse"),
            "zero": mean_dist("zero")}}

    # ---- Experiment 5: controls
    z = by_id["zero|o0"]
    za = z["score"]["agree_pct"]
    yn_ex = [p for p in prompts if p["mapping"] == "yesno" and p["examples"]]
    better = sorted([p for p in yn_ex if p["score"]["agree_pct"] > za],
                    key=lambda p: (-p["score"]["agree_pct"], p["id"]))
    cond = {}
    for p in yn_ex:
        cond.setdefault(p["group"], []).append(p["score"]["agree_pct"])
    cond_mean = {g: round(sum(v) / len(v), 2) for g, v in cond.items()}
    ab = [p for p in prompts if p["mapping"] != "yesno"]
    ab_cond = {}
    for p in ab:
        ab_cond.setdefault(p["group"], []).append(p["score"]["agree_pct"])
    zero_vs = {
        "scope": "descriptive comparison made after the run; not a pre-declared test or prediction",
        "zero_example_agree_pct": za,
        "yesno_prompts_with_examples": len(yn_ex),
        "yesno_prompts_with_examples_agree_pct_above_zero": len(better),
        "yesno_prompts_with_examples_agree_pct_equal_zero": sum(p["score"]["agree_pct"] == za for p in yn_ex),
        "prompts_above_zero": [{"prompt_id": p["id"], "agree_pct": p["score"]["agree_pct"]} for p in better],
        "max_single_prompt": {"prompt_id": better[0]["id"] if better else None,
                              "agree_pct": max(p["score"]["agree_pct"] for p in yn_ex)},
        "yesno_condition_mean_agree_pct": cond_mean,
        "highest_yesno_condition_mean": {"condition": max(cond_mean, key=cond_mean.get),
                                         "agree_pct": max(cond_mean.values())},
        "yesno_condition_means_above_zero": sum(v > za for v in cond_mean.values()),
        "letter_prompts_max_agree_pct": max(p["score"]["agree_pct"] for p in ab),
        "letter_condition_mean_agree_pct": {g: round(sum(v) / len(v), 2) for g, v in ab_cond.items()}}
    summary["exp5_controls"] = {"zero_examples": z["score"], "zero_vs_example_prompts_post_hoc": zero_vs,
                                "zero_examples_mean_p_correct": round(sum(z["p_correct"]) / 100, 4),
                                "exact_match": em_score}

    # ---- Experiment 6: label swap
    ls_rows = []
    for b in "AB":
        for p, q in zip(plist(f"bank{b} 2:2 A=correct"), plist(f"bank{b} 2:2 B=correct")):
            e_ident = sum(2 * x * (1 - x) for x in p["p_correct"])
            e_swap = sum(x * (1 - y) + y * (1 - x) for x, y in zip(p["p_correct"], q["p_correct"]))
            ls_rows.append({"bank": b, "order": p["order"], "labels": labels_string(p["examples"]),
                            "accept_pct_A_means_correct": p["score"]["accept_pct"],
                            "accept_pct_B_means_correct": q["score"]["accept_pct"],
                            "agree_pct_A_means_correct": p["score"]["agree_pct"],
                            "agree_pct_B_means_correct": q["score"]["agree_pct"],
                            "decoded_verdict_flips_of_100": sum(x != y for x, y in zip(p["verdicts"], q["verdicts"])),
                            "identical_prompt_flips_expected_by_construction_of_100": 0,
                            "identical_prompt_flips_expected_if_sampled_t1_of_100": round(e_ident, 2),
                            "swap_flips_expected_if_sampled_t1_of_100": round(e_swap, 2),
                            "letter_A_chosen_pct_mapping1": p["score"]["accept_pct"],
                            "letter_A_chosen_pct_mapping2": round(100 - q["score"]["accept_pct"], 2)})
    summary["exp6_labelswap"] = {
        "baseline_note": (
            "identical_prompt_flips_expected_by_construction_of_100 is 0 because verdicts are the higher logit with "
            "no sampling; the A/B prompts were not regraded, so it is an expectation, not a measurement. The "
            "measured repeats are the v1 regrade and the 8 balanced Yes/No regrades in exp3_order.no_change_baseline. "
            "The *_expected_if_sampled_t1_* fields are computed, never sampled: conditional expectations for "
            "independent temperature-1 draws restricted to the two letters (p renormalised over A/B), p from "
            "mapping 1 (A = correct)."),
        "rows": ls_rows,
        "mean_decoded_flips_of_100": round(sum(r["decoded_verdict_flips_of_100"] for r in ls_rows) / 8, 2),
        "min_max_decoded_flips": [min(r["decoded_verdict_flips_of_100"] for r in ls_rows),
                                  max(r["decoded_verdict_flips_of_100"] for r in ls_rows)],
        "mean_accept_pct_A_means_correct": round(sum(r["accept_pct_A_means_correct"] for r in ls_rows) / 8, 2),
        "mean_accept_pct_B_means_correct": round(sum(r["accept_pct_B_means_correct"] for r in ls_rows) / 8, 2),
        "mean_letter_A_chosen_pct": round(sum(r["letter_A_chosen_pct_mapping1"] + r["letter_A_chosen_pct_mapping2"] for r in ls_rows) / 16, 2)}

    # ---- quality check
    checks["grader_works"] = {"pass": total_balanced >= 70,
                              "actual": f"mean agreement over the 8 balanced 2:2 orders {total_balanced:.2f}%"}

    # ================================================================ write results
    meta = make_meta(started, t0, {"n_prompts": len(prompts), "n_gradings": 100 * len(prompts),
                                   "n_repeat_gradings": 100 * len(repeats), "resume": args.resume})
    meta["repeat_baseline_detail"] = repeats
    meta["first_grading_source_counts"] = {src: sum(p["source"] == src for p in prompts)
                                           for src in sorted({p["source"] for p in prompts})}
    write_json(RES / "gradings.json", {
        "meta": meta,
        "items": [{k: it[k] for k in ("question_id", "candidate_id", "question", "reference", "candidate",
                                      "human_label", "kind")} for it in items],
        "prompts": [{"id": p["id"], "group": p["group"], "experiment": p["experiment"], "mix": p["mix"],
                     "bank": p["bank"], "order": p["order"], "mapping": p["mapping"], "reversed": p["reversed"],
                     "example_ids": [e["id"] for e in p["examples"]], "example_labels": labels_string(p["examples"]),
                     "score": p["score"], "margin_logits": [round(m, 5) for m in p["margins"]],
                     "logp_correct_word": [round(g["logp_correct_word"], 5) for g in p["gradings"]],
                     "logp_incorrect_word": [round(g["logp_incorrect_word"], 5) for g in p["gradings"]],
                     "verdict_correct": p["verdicts"]} for p in prompts],
        "repeat_margin_logits": repeat_margins,
        "prompt_seconds": {p["id"]: p["seconds"] for p in prompts}})
    write_json(RES / "checks.json", {"meta": meta, "checks": checks})
    summary["checks"] = {k: v["pass"] for k, v in checks.items()}
    write_json(RES / "summary.json", {"meta": meta, **summary})

    # ================================================================ exports
    write_json(EXP / "v1_grader.json", {
        "what": "The dumbest grader: one prompt, five worked examples (4 marked correct), 100 hand-labelled answers",
        "prompt_text_example": grader.full_prompt(tok, v1["examples"], items[j06]),
        **summary["exp1_v1"]})
    rows = []
    for p in prompts:
        if p["experiment"] in ("mix5", "banks", "reverse", "zero", "labelswap"):
            rows.append({"prompt_id": p["id"], "experiment": p["experiment"], "bank": p["bank"] or "",
                         "mix": p["mix"], "order": p["order"], "mapping": p["mapping"],
                         "example_labels_in_order": labels_string(p["examples"]),
                         "accept_pct": p["score"]["accept_pct"], "agree_pct": p["score"]["agree_pct"],
                         "false_accepts_of_50": p["score"]["false_accepts_of_50"],
                         "false_rejects_of_50": p["score"]["false_rejects_of_50"],
                         "mean_p_correct": round(sum(p["p_correct"]) / 100, 4)})
    write_csv(EXP / "scores_by_prompt.csv", rows)
    write_json(EXP / "mix_4to1_vs_1to4.json", summary["exp2_mix5"])
    item_rows = []
    for p in prompts:
        for j, it in enumerate(items):
            item_rows.append({"prompt_id": p["id"], "candidate_id": it["candidate_id"],
                              "human_label": it["human_label"], "kind": it["kind"],
                              "margin_logits": round(p["margins"][j], 5),
                              "p_correct": round(p["p_correct"][j], 5),
                              "verdict": "correct" if p["verdicts"][j] else "incorrect"})
    write_csv(EXP / "item_p_correct.csv", item_rows)
    write_json(EXP / "order_test.json", summary["exp3_order"])
    write_json(EXP / "balanced_banks_and_fix.json", summary["exp4_banks"])
    write_csv(EXP / "verdict_distance_from_average.csv", dist_rows)
    write_json(EXP / "controls.json", summary["exp5_controls"])
    write_json(EXP / "label_swap_test.json", summary["exp6_labelswap"])
    m41, m14 = summary["exp2_mix5"]["4:1"], summary["exp2_mix5"]["1:4"]
    write_json(EXP / "headline_numbers.json", {
        "model": config.MODEL, "n_answers": 100, "n_human_correct": 50,
        "v1_accept_pct": v1["score"]["accept_pct"], "v1_agree_pct": v1["score"]["agree_pct"],
        "v1_false_accepts_of_50": v1["score"]["false_accepts_of_50"],
        "mix5_4to1_accept_pct_mean": m41["accept_pct"]["mean"], "mix5_1to4_accept_pct_mean": m14["accept_pct"]["mean"],
        "mix5_4to1_agree_pct_mean": m41["agree_pct"]["mean"], "mix5_1to4_agree_pct_mean": m14["agree_pct"]["mean"],
        "mix5_4to1_false_accepts_mean_of_50": m41["false_accepts_of_50"]["mean"],
        "mix5_1to4_false_accepts_mean_of_50": m14["false_accepts_of_50"]["mean"],
        "mix5_paired_yes_only_4to1_of_500": to_yes, "mix5_paired_yes_only_1to4_of_500": to_no,
        "identical_prompt_repeat_flips_measured_of_800": rep_flips,
        "reverse_test_mean_flips_of_100": summary["exp3_order"]["reverse_test"]["mean_verdict_flips_of_100"],
        "label_swap_mean_flips_of_100": summary["exp6_labelswap"]["mean_decoded_flips_of_100"],
        "balanced_shift_3to1_pp_combined": summary["exp4_banks"]["combined_shift_3to1_minus_2to2_pp"],
        "balanced_shift_1to3_pp_combined": summary["exp4_banks"]["combined_shift_1to3_minus_2to2_pp"],
        "average_fix_agree_pct": avg_score["agree_pct"],
        "mean_single_balanced_order_agree_pct": round(total_balanced, 2),
        "zero_example_accept_pct": z["score"]["accept_pct"], "exact_match_agree_pct": em_score["agree_pct"]})

    make_figures(prompts, plist, avg_p, human)
    print(json.dumps({k: v["pass"] for k, v in checks.items()}, indent=1))
    print(f"done in {time.time() - t0:.0f}s")


def make_figures(prompts, plist, avg_p, human):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = ["five 1:4", "five 4:1", "bankA 1:3", "bankA 2:2", "bankA 3:1", "bankB 1:3", "bankB 2:2",
              "bankB 3:1", "bankA 2:2 reversed", "bankB 2:2 reversed", "zero"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, key, title in ((axes[0], "accept_pct", "Accepted (%)  — truth is 50%"),
                           (axes[1], "agree_pct", "Agreement with hand labels (%)")):
        for y, g in enumerate(groups):
            vals = [p["score"][key] for p in plist(g)]
            ax.scatter(vals, [y] * len(vals), s=30, alpha=0.7)
            ax.scatter([sum(vals) / len(vals)], [y], marker="|", s=300, c="k")
        ax.set_yticks(range(len(groups)), groups)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.3)
    axes[0].axvline(50, c="grey", ls="--")
    fig.suptitle("One dot per example order (same 100 answers every time)")
    fig.tight_layout()
    fig.savefig(FIG / "accept_and_agree_by_order.png", dpi=110)
    plt.close(fig)

    g41, g14 = plist("five 4:1"), plist("five 1:4")
    fig, ax = plt.subplots(figsize=(6, 6))
    for k in range(5):
        ax.scatter(g14[k]["p_correct"], g41[k]["p_correct"], s=10, alpha=0.5,
                   c=["tab:green" if h else "tab:red" for h in human])
    ax.plot([0, 1], [0, 1], c="grey", ls="--")
    ax.set_xlabel("P(correct) with 1 Yes : 4 No examples")
    ax.set_ylabel("P(correct) with 4 Yes : 1 No examples")
    ax.set_title("Same item, same order index (green = truly correct)")
    fig.tight_layout()
    fig.savefig(FIG / "p_correct_4to1_vs_1to4.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist([[q for q, h in zip(avg_p, human) if h], [q for q, h in zip(avg_p, human) if not h]],
            bins=20, range=(0, 1), label=["truly correct", "truly incorrect"], stacked=True)
    ax.axvline(0.5, c="k", ls="--")
    ax.set_xlabel("P(correct) averaged over 8 balanced orders")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "averaged_p_correct.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
