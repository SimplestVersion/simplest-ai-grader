import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import csv
    import json
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt

    import config
    import grader

    HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path(".").resolve()
    have_results = (HERE / "results" / "summary.json").exists()
    return HERE, config, csv, grader, have_results, json, mo, plt


@app.cell
def _(mo):
    mo.md(
        """
        # I built an AI grader and it copied my homework

        An **LLM-as-judge** is a language model asked to mark someone else's answer. You give it a
        question, the right answer (the *reference*), the answer to mark (the *candidate*), and a rule.
        It replies "Yes, correct" or "No, incorrect".

        People often add a few **worked examples** to the prompt: answers that are already marked, so the
        model can see what you mean. This notebook asks one question: *do those examples change the
        grades?* We keep the 100 answers fixed and change only the examples.

        This notebook opens the saved results. Use `run_all.py` to repeat the experiment.
        """
    )
    return


@app.cell
def _(have_results, mo):
    mo.stop(not have_results, mo.md("**No results yet.** Run `uv run --locked python run_all.py` first."))
    return


@app.cell
def _(HERE, json):
    S = json.loads((HERE / "results" / "summary.json").read_text())
    G = json.loads((HERE / "results" / "gradings.json").read_text())
    items = G["items"]
    prompts = {p["id"]: p for p in G["prompts"]}
    return G, S, items, prompts


@app.cell
def _(mo):
    mo.md(
        """
        ## 1. The answers we marked by hand

        We wrote 50 short questions. Each has one right candidate and one wrong candidate, so there are
        100 answers and exactly half are correct. Some right answers are word-for-word ("Canberra"),
        most are paraphrases ("How hot or cold something is" for *temperature*). Most wrong answers
        are **near misses**: plausible but wrong ("Buzz Aldrin" for the first person on the Moon).
        We marked every one before running the grader. That hand marking is the ground truth.
        """
    )
    return


@app.cell
def _(items, mo):
    mo.ui.table(items, page_size=10)
    return


@app.cell
def _(mo):
    mo.md(
        """
        ## 2. How the grader decides

        The model is Qwen2.5-1.5B-Instruct, small enough to run on a laptop CPU. We don't let it write a
        reply. We look at how much it "wants" to start its reply with **Yes** versus **No**: two scores,
        and the higher one wins. The gap between them, squashed into a probability, is what we call
        **P(correct)**. A P(correct) of 0.51 means "Yes, barely".

        Here is the exact prompt of our first, dumbest grader, marking one answer. Look at the worked
        examples: four of the five say **Yes**.
        """
    )
    return


@app.cell
def _(HERE, json, mo):
    v1 = json.loads((HERE / "exports" / "v1_grader.json").read_text())
    mo.md(f"```text\n{v1['prompt_text_example']}\n```")
    return (v1,)


@app.cell
def _(mo, v1):
    w = v1["worked_example_q06a"]
    mo.md(
        f"""
        On this answer ("{w['candidate']}"), the dumbest grader gives P(correct) = **{w['p_correct_v1']:.3f}**.
        The same grader with examples that mostly say **No** gives **{w['p_correct_1to4_order0']:.3f}**.

        Over all 100 answers, the dumbest grader accepted **{v1['accept_pct']}%** (the true share is 50%)
        and agreed with our hand labels on **{v1['agree_pct']}%**. It passed
        **{v1['false_accepts_of_50']} of the 50 wrong answers** and failed
        **{v1['false_rejects_of_50']} of the 50 right ones**.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        """
        ## 3. Does it copy its homework?

        Now the main test. Five worked examples: two that never change (one Yes, one No) and three
        "slots". Each slot has a genuinely right and a genuinely wrong candidate, so we never lie to
        the grader. **4:1** shows the right candidates (four Yes, one No) and **1:4** shows the wrong ones
        (one Yes, four No). Every slot stays in the same position. We grade the same 100 answers with
        five different orders of each set.
        """
    )
    return


@app.cell
def _(S, mo):
    _m = S["exp2_mix5"]
    _rows = []
    for _mix in ("4:1", "1:4"):
        _g = _m[_mix]
        _rows.append({"examples (Yes:No)": _mix,
                     "accepted % (mean, range)": f"{_g['accept_pct']['mean']} ({_g['accept_pct']['min']}–{_g['accept_pct']['max']})",
                     "agreement % (mean, range)": f"{_g['agree_pct']['mean']} ({_g['agree_pct']['min']}–{_g['agree_pct']['max']})",
                     "wrong answers passed /50": _g["false_accepts_of_50"]["mean"],
                     "right answers failed /50": _g["false_rejects_of_50"]["mean"]})
    _pr = _m["paired"]
    mo.vstack([mo.ui.table(_rows, selection=None),
               mo.md(f"Same answer, same order position: **{_pr['yes_only_under_4to1']}** of 500 pairs said Yes only "
                     f"with the Yes-heavy examples ({_pr['of_which_human_incorrect']} of them were truly wrong answers), "
                     f"and **{_pr['yes_only_under_1to4']}** said Yes only with the No-heavy examples.")])
    return


@app.cell
def _(S, mo):
    f = S["exp2_mix5"]["featured_borderline_item"]
    mo.md("No answer flipped between the two mixes." if f is None else f"""
        **A borderline answer** (picked by a rule fixed before the run: the flipping answer closest to the line).
        *{f['question']}* Reference: *{f['reference']}*. Candidate: **{f['candidate']}** (we marked it {f['human_label']}).

        P(correct) in each of the five orders with Yes-heavy examples: {f['p_correct_4to1_by_order']}

        With No-heavy examples: {f['p_correct_1to4_by_order']}
        """)
    return


@app.cell
def _(mo):
    mo.md(
        """
        ## 4. The test anyone can run: shuffle the examples

        You don't need to change *which* examples you use. Just reorder them. Each dot below is one
        order of the same examples grading the same 100 answers. If the grader marked only the answer,
        every dot in a row would sit in the same place.
        """
    )
    return


@app.cell
def _(HERE, csv, plt):
    _rows_ = list(csv.DictReader(open(HERE / "exports" / "scores_by_prompt.csv")))
    _labels = []
    _fig, _ax = plt.subplots(figsize=(8, 5))
    _keys = [("mix5", "five", "1:4", "yesno"), ("mix5", "five", "4:1", "yesno")] + \
           [("banks", _b, _m, "yesno") for _b in "AB" for _m in ("1:3", "2:2", "3:1")] + \
           [("reverse", _b, "2:2", "yesno") for _b in "AB"] + [("zero", "", "0", "yesno")]
    for _y, (_e, _b, _m, _mp) in enumerate(_keys):
        _vals = [float(r["accept_pct"]) for r in _rows_ if r["experiment"] == _e and r["bank"] == _b
                and r["mix"] == _m and r["mapping"] == _mp]
        _ax.scatter(_vals, [_y] * len(_vals), alpha=0.7)
        _labels.append(f"{_e} {_b} {_m}".replace("mix5 five", "five-example").strip())
    _ax.axvline(50, ls="--", c="grey")
    _ax.set_yticks(range(len(_keys)), _labels)
    _ax.set_xlabel("answers accepted (%) — truly correct: 50%")
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(S, mo):
    r = S["exp3_order"]["reverse_test"]
    mo.md(
        f"""
        **Reverse test.** We took each of the 8 balanced orders (two Yes, two No examples) and simply
        reversed them. On average **{r['mean_verdict_flips_of_100']}** of 100 verdicts changed
        (range {r['min_max_verdict_flips'][0]}–{r['min_max_verdict_flips'][1]}).

        The baseline: what changes when *nothing* changes? We graded each of those 8 original prompts a
        second time. **{S['exp3_order']['no_change_baseline']['identical_prompt_flips_measured_of_800']}** of
        800 verdicts changed (measured). That's because our grader never samples; it takes the higher of
        the two scores.

        A grader that *sampled* between the two words at temperature 1 would not be so steady. From the
        probabilities we measured, we can compute how often two independent draws would disagree:
        about **{r['mean_identical_expected_if_sampled']}** of 100 on average. This is computed, never
        sampled, and it only counts the two verdict words.
        """
    )
    return


@app.cell
def _(S, mo):
    ls = S["exp6_labelswap"]
    mo.md(
        f"""
        **Label-swap test.** Same balanced examples, but the grader answers with letters. In one version
        A means correct; in the other B means correct, everywhere in the prompt. After translating both
        back, **{ls['mean_decoded_flips_of_100']}** of 100 verdicts differ on average
        (range {ls['min_max_decoded_flips'][0]}–{ls['min_max_decoded_flips'][1]}). Accepted:
        {ls['mean_accept_pct_A_means_correct']}% when A meant correct, {ls['mean_accept_pct_B_means_correct']}% when B did.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        """
        ## 5. The fix, and what it does and doesn't buy

        Two balanced banks of four examples each. In each bank we make three versions that differ by one
        example at a time (1:3, 2:2, 3:1 Yes:No) and grade with all four orders of each.

        Then two fixes. **Vote**: grade with all four balanced orders and keep a verdict only if at least
        three of the four agree. **Average**: average P(correct) over all eight balanced orders and
        cut at 0.5.
        """
    )
    return


@app.cell
def _(S, mo):
    _b = S["exp4_banks"]
    _lo = _b["lopsided_test"]
    _a = _b["average_over_8_balanced_orders"]
    _vt = _b["vote_over_orders"]
    mo.md(
        f"""
        | | bank A | bank B |
        |---|---|---|
        | accepted, 1:3 / 2:2 / 3:1 (%) | {_lo['A']['accept_pct_mean']['1:3']} / {_lo['A']['accept_pct_mean']['2:2']} / {_lo['A']['accept_pct_mean']['3:1']} | {_lo['B']['accept_pct_mean']['1:3']} / {_lo['B']['accept_pct_mean']['2:2']} / {_lo['B']['accept_pct_mean']['3:1']} |
        | 3:1 minus 2:2 (points) | {_lo['A']['shift_3to1_minus_2to2_pp']} | {_lo['B']['shift_3to1_minus_2to2_pp']} |
        | 1:3 minus 2:2 (points) | {_lo['A']['shift_1to3_minus_2to2_pp']} | {_lo['B']['shift_1to3_minus_2to2_pp']} |
        | vote over 4 orders: decided / agreement on all 100 | {_vt['bankA 2:2']['decided']} / {_vt['bankA 2:2']['agree_all_items_pct']}% | {_vt['bankB 2:2']['decided']} / {_vt['bankB 2:2']['agree_all_items_pct']}% |
        | one order on its own: mean agreement | {_vt['bankA 2:2']['mean_single_order_agree_pct']}% | {_vt['bankB 2:2']['mean_single_order_agree_pct']}% |

        Averaging over all eight balanced orders: agreement **{_a['agree_pct']}%**, against
        **{_a['mean_single_balanced_order_agree_pct']}%** for a single balanced order on average.
        Averaging removes the luck of which order you picked. Compare the two numbers to see whether it also
        made the grader *right* more often.
        """
    )
    return


@app.cell
def _(S, mo):
    c = S["exp5_controls"]
    mo.md(
        f"""
        ## 6. Two baselines

        - **No examples at all:** accepted {c['zero_examples']['accept_pct']}%, agreement {c['zero_examples']['agree_pct']}%.
          Looking back after the run (not a planned test):
          {c['zero_vs_example_prompts_post_hoc']['yesno_prompts_with_examples_agree_pct_above_zero']} of the
          {c['zero_vs_example_prompts_post_hoc']['yesno_prompts_with_examples']} single Yes/No prompts with
          examples scored higher than that, and {c['zero_vs_example_prompts_post_hoc']['yesno_condition_means_above_zero']}
          of the {len(c['zero_vs_example_prompts_post_hoc']['yesno_condition_mean_agree_pct'])} example conditions did *on average*.
        - **Exact word match** (no AI, just "is it the same text?"): accepted {c['exact_match']['accept_pct']}%,
          agreement {c['exact_match']['agree_pct']}%. It never passes a wrong answer, and it fails every paraphrase.

        ## Try it yourself

        Change `config.py` (another model, other seeds, other mixes) or edit `data/examples.json`, then rerun
        `run_all.py`. The cell below grades one answer of your own with any examples you like.
        """
    )
    return


@app.cell
def _(mo):
    q = mo.ui.text(value="What is the capital of Canada?", label="question", full_width=True)
    ref = mo.ui.text(value="Ottawa", label="reference", full_width=True)
    cand = mo.ui.text(value="Toronto", label="candidate", full_width=True)
    mix = mo.ui.dropdown(["4:1", "1:4", "none"], value="4:1", label="worked examples (Yes:No)")
    go = mo.ui.run_button(label="Grade it (loads the model, ~40 s the first time)")
    mo.vstack([q, ref, cand, mix, go])
    return cand, go, mix, q, ref


@app.cell
def _(cand, config, go, grader, mix, mo, q, ref):
    mo.stop(not go.value)
    import math
    _tok, _model = grader.load_model()
    _ex = grader.load_examples()
    _examples = [] if mix.value == "none" else grader.five_example_orders(_ex, config.FIVE_MIXES[mix.value], config.SEED_FIVE)[0]
    _item = {"question": q.value, "reference": ref.value, "candidate": cand.value}
    _m = grader.grade_one_slow(_tok, _model, _examples, _item)
    mo.md(f"P(correct) = **{1 / (1 + math.exp(-_m)):.3f}** → verdict **{'correct' if _m > 0 else 'incorrect'}**")
    return


if __name__ == "__main__":
    app.run()
