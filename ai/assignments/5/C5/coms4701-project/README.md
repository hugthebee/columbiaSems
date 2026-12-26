# COMS 4701 Coding 5: Starter Package

Build a customer service agent for a simulated online store. The handout
(`C5.pdf`) has the full instructions. This page is a quick reference.

**You need no API key and no packages.** A scripted model plays the part of
the language model, so every test gives the same result every time.

## Start

You need Python 3.10 or newer. Run every command from this folder.

```bash
python3 -m tests.run_tests
```

At the start every test fails with "is not written yet" and the score is
0 / 100. That is expected.

## What you write

| File | Part | What |
|---|---|---|
| `agent/tools.py` | A (20 points) | Seven tools. One more is given as an example. |
| `agent/loop.py` | B (45 points) | Seven message functions, then `run_greedy` and `run_react`. |
| `agent/loop.py` | C (15 points) | `call_tool`: run one tool safely. |
| `agent/measure.py` | D (20 points) | An eval: fifteen short functions over real recorded runs. |

Write code only where you see `raise NotImplementedError`. Suggested order:
Part A, then the message functions, then `call_tool`, then `run_greedy`,
then `run_react`. Part D stands alone, so do it whenever you like.

When Part D passes, run `python3 -m agent.measure` to see the eval report
your functions produce for the real runs in `data/runs.json`.

## Run the tests

```bash
python3 -m tests.run_tests            # every test, and your score
python3 -m tests.run_tests A          # only Part A (or B, C, D)
python3 -m tests.run_tests cancel     # only tests with "cancel" in the name
python3 -m tests.run_tests -v         # also list the tests that passed
```

A failed test says what it expected and what it got. To see exactly what a
test does, find its name in `tests/checks.py`.

## Look inside a run

```bash
python3 -m tests.show                        # list the runs you can look at
python3 -m tests.show react_asks_then_acts   # show one, step by step
python3 -m tests.show react_asks_then_acts --raw   # exact requests and responses
```

This prints the whole run: what the customer and the model said, every tool
try, what your loop sent back, your trace, and the changes to the store. It
works on a failing test too, so use it to debug.

## The other files (do not edit)

| File | What it is |
|---|---|
| `agent/prompt.py` | The system prompt. Not graded; you may edit it (see below). |
| `tests/checks.py` | The checks. Worth reading. |
| `tests/cases_public.json` | The customers and orders the public tests use. |
| `tests/measure_public.json` | The expected answers for Part D. |
| `data/runs.json` | 420 recorded runs of an agent with a real model (Part D). |
| `tests/show.py`, `tests/compare.py` | The run viewer, and a comparison of two saved live runs. |
| `harness/retail_env.py` | The store: its database, its rules, the goal checker. |
| `harness/fake_model.py` | The scripted model. Its errors tell you what your loop sent wrong. |
| `harness/scripted_user.py` | The scripted customer. |
| `harness/faults.py` | Makes tool calls fail on purpose. |
| `harness/trace_schema.py` | Checks a trace's format. Defines `MAX_STEPS`. |

## Submit

Submit `agent/tools.py`, `agent/loop.py` and `agent/measure.py` to
Gradescope. The autograder runs these same tests, and the same tests again
on customers, orders and recorded runs you do not have. Do not hard-code
ids or answers.

## Optional: a real model

Not graded. With your own Anthropic API key you can swap the scripted model
for a real one (about 1 cent per run):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install anthropic
echo "ANTHROPIC_API_KEY=your-own-key" > .env
python run_live.py --task dev_01
python run_live.py --all --policy greedy
```

Then edit `agent/prompt.py` and try to beat the baseline in Section IX of
the handout. Use `--trials 3 --save` and `python -m tests.compare` to check
with your own eval whether your prompt really is better. Never commit or submit `.env`.
