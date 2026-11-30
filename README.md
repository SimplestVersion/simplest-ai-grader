# I built an AI grader and it copied my homework

Companion to the [Simplest Version episode](https://www.youtube.com/watch?v=u43KkvQZd0Y). Give a small language model a reference answer and a candidate answer, then read the logits for the two verdict labels. Change the worked examples, their order or the label mapping and see which verdicts move.

## Run it

With [uv](https://docs.astral.sh/uv/) and Python 3.12:

```sh
uv run --locked marimo run notebook.py
uv run --locked python -B test_companion.py
```

The notebook and tests use the saved scores. Model weights are only needed if you click **Grade it** or repeat the experiment. On a writable copy, run `uv run --locked python run_all.py` to download the pinned Qwen model (about 3 GB) and repeat the CPU experiment. Allow several GiB of RAM and disk and expect tens of minutes. Linux CPU is the tested platform. The runner rewrites `results/` and `exports/` and creates `figures/` and `cache/`; `--resume` can reuse a local interrupted run. Start without `--resume` after changing runtime settings.

## What the results mean

- `data/answers.csv` contains 50 independently written questions with two hand-labeled answers each. Worked examples are separate, in `data/examples.json`. The tests replay scores against those labels using saved verdicts; they do not repeat inference.
- In this set, the five-example starting prompt agreed with the labels on 90 of 100 answers. Averaging the two-label scores across eight balanced prompt orders agreed on 92 of 100. That comparison is specific to this model, prompt and test set. Averaging does not guarantee a better grader.
- The displayed “P(correct)” is probability after renormalizing over just the two verdict tokens, not a calibrated probability that the answer is correct. Acceptance rate and agreement with the hand labels are different measurements. This is not a grader for consequential decisions.

## License and upstream source

The original companion code and documentation are [MIT](LICENSE). The included question and worked-example fixtures were written for this experiment and are also provided under MIT. Saved logits and measurements do not include or relicense any weights or upstream code. The downloadable [Qwen2.5-1.5B-Instruct model](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) is a Qwen release under Apache-2.0, pinned in `config.py`. Installed dependencies retain their own licenses.
