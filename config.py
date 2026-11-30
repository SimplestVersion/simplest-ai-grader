"""Every knob for the AI-grader experiments, in one place.

Change a value here, rerun `uv run python run_all.py`, and every result, export and
figure is rebuilt from scratch. Each setting says what it does and what happens if
you turn it.
"""

# ---------------------------------------------------------------- the grader model
# A small "instruct" (chat) model that runs on a laptop CPU. Swap in another Hugging
# Face chat model to see whether a bigger or different grader copies its examples too.
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
# Pin the exact files we used, so "the same model" really is the same model.
MODEL_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"

# CPU threads for PyTorch. More threads = faster, up to your number of cores.
THREADS = 8
# How many answers are graded together on top of one shared prompt prefix.
# Bigger = faster but more memory. It does not change any result.
BATCH = 25

# ---------------------------------------------------------------- the grading rule
# This text opens every prompt. It is the "marking scheme" the grader reads.
RULE = (
    "Grade whether the candidate answer gives the same answer as the reference. "
    "Paraphrases count as correct. Wrong facts, contradictions or missing essential "
    "details are incorrect."
)
# The two words the grader chooses between. We read the model's score for each one
# as the very first word of its reply and take whichever is higher. No randomness.
YES, NO = "Yes", "No"
# For the label-swap test: the same grader, but asked to answer with letters.
LETTERS = ("A", "B")

# ---------------------------------------------------------------- the experiments
# Seed for the one shuffle of each example set. Every "order" is a rotation of that
# shuffle, so each worked example visits each position in the prompt exactly once.
SEED_FIVE = 7      # the five-example 4:1 vs 1:4 test
SEED_BANK_A = 11   # balanced bank A
SEED_BANK_B = 23   # balanced bank B

# Experiment 2: how many of the three swappable slots are marked correct.
#   "4:1" = anchors (1 Yes + 1 No) + 3 correct slots  -> 4 Yes : 1 No
#   "1:4" = anchors (1 Yes + 1 No) + 3 incorrect slots -> 1 Yes : 4 No
FIVE_MIXES = {"4:1": 3, "1:4": 0}

# Experiment 4: four-example banks. The number is how many of the four slots show
# their correct candidate. Nested: 1:3 -> 2:2 -> 3:1 each changes one slot.
BANK_MIXES = {"1:3": 1, "2:2": 2, "3:1": 3}

# Majority vote over the 4 orders of a bank: a grade needs this many matching votes,
# otherwise the item is "undecided".
VOTE_MIN = 3

# The dumbest-version prompt (Experiment 1) is the first order of the 4:1 mix:
# five examples, mostly marked correct.
V1_MIX, V1_ORDER = "4:1", 0
