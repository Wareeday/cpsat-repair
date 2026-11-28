# Formalize, then repair

**Can a language model write a constraint model, and does a checker's counterexample help it fix that model when it is wrong?**

An LLM reads a plain-English problem statement and writes an [OR-Tools CP-SAT](https://developers.google.com/optimization/cp/cp_solver) model. The solver solves it. A separate checker, which does not import OR-Tools, verifies the answer. If the answer is wrong, the checker's counterexample goes back to the model, which gets at most three attempts to repair its program. The same model also writes plain-Python search code for the same problems, as a baseline.

> A technical report with the full analysis is available in 'report'.

## Headline results

Model: `openai/gpt-oss-120b` (Groq free tier). 8 problem families, 5 size levels, 80 instances; 3 programs per family and condition, each run on all 10 instances of its family (240 runs per condition).

| Condition | Correct (valid and optimal) | Valid answer |
|---|---|---|
| Direct Python search | 180/240 = **75.0%** [69.2, 80.1] | 87.9% |
| CP-SAT model, one shot | 238/240 = **99.2%** [97.0, 99.8] | 100% |
| CP-SAT model + counterexample repair | 240/240 = **100%** [98.4, 100] | 100% |

* CP-SAT beats direct Python by 24.2 percentage points (cluster-bootstrap 95% CI 12.9 to 37.1). It is higher for 15 of the 24 (family, sample) program pairs, equal for 9, and lower for none.
* The gap grows with instance size: 87.5% vs 100% at the smallest level, 45.8% vs 95.8% at the largest. It is concentrated in scheduling (job shop: Python 46.7%, shift scheduling: 13.3%).
* **Repair is inconclusive.** It was triggered only twice (the same bin-packing instance, two programs), fixed both in one round, and both repaired programs also solved an unseen sibling instance. Two events on one instance cannot show that repair works in general: the one-shot model was already at 99.2% (ceiling effect). Both failures were solver-efficiency problems (the 20 s limit expired before optimality was proven), not logical modelling errors.
* 20 Python runs (two `shift_scheduling` programs) are `no_code`, probably replies cut off by the 4096-token limit. See [Limitations](#limitations). Excluding them the Python rate is 81.8% and the conclusion does not change.

Everything above is recomputed from `results/*/runs.jsonl` by `scripts/analyze_runs.py` and `cpsr.report`.

## How it works

```mermaid
flowchart LR
    A[Problem statement and schema] --> B[LLM writes solve function]
    B --> C[Sandboxed run on hidden instance]
    C --> D{Independent checker}
    D -- ok --> E[Correct]
    D -- counterexample --> F[Send counterexample to LLM, max 3 rounds]
    F --> B
```

| Condition | What the model writes | Feedback |
|---|---|---|
| `python` | plain-Python search code (standard library only) | none |
| `cpsat` | a CP-SAT model | none |
| `cpsat_repair` | a CP-SAT model | up to 3 counterexample rounds |

`cpsat` and `cpsat_repair` start from the same first program, so the effect of repair is a paired comparison. The model never sees the test instances: it gets the statement, the input/output format and one tiny example, and must write a general `solve(instance)` function.

### Problem families

| Family | Type | Sizes (smallest to largest) |
|---|---|---|
| `nqueens_blocked` | satisfaction | n = 8, 12, 16, 24, 32, with 2n blocked squares |
| `latin_completion` | satisfaction | n = 5, 8, 10, 14, 20, 42% of cells given |
| `graph_coloring` | minimise colours | 10 to 60 vertices |
| `knapsack_conflicts` | maximise value | 10, 20, 40, 100, 200 items, with conflicting pairs |
| `bin_packing` | minimise bins | 8, 12, 20, 30, 45 items |
| `tsp` | minimise tour length | 6, 8, 11, 15, 20 cities |
| `job_shop` | minimise makespan | 3x3, 4x4, 5x5, 7x6, 10x8 (jobs x machines) |
| `shift_scheduling` | minimise violated day-off requests | 4 employees x 7 days up to 20 x 21 |

For optimisation families an answer is only **correct** if it is valid *and* optimal. Satisfaction instances have a planted solution, so each is solvable. Optima come from a hand-written CP-SAT reference model solved to proven optimality; unit tests cross-check them against brute force on tiny instances.

Every run ends as `ok`, `suboptimal`, `invalid`, `format_error`, `runtime_error`, `timeout` or `no_code`.

## Quick start

```bash
git clone https://github.com/Wareeday/cpsat-repair.git
cd cpsat-repair
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                  # about 3 minutes
```

Test the pipeline without any model (scripted programs, **not** a measurement of any LLM):

```bash
python -m cpsr.run --backend mock --mock-mode flaky --max-size 2 --out results/mock_test
```

### Run with a model

Any provider that speaks the OpenAI chat format works (Groq, Mistral, OpenRouter, ...). Check key, URL and model name first:

```bash
export OPENAI_API_KEY=...            # PowerShell: $env:OPENAI_API_KEY="..."
python -m cpsr.ping --backend openai --base-url https://api.groq.com/openai/v1 --list-models
python -m cpsr.run  --backend openai --base-url https://api.groq.com/openai/v1 \
    --model openai/gpt-oss-120b --sleep 2 --out results/my_run
python -m cpsr.report --results results/my_run
python scripts/analyze_runs.py results/my_run
```

Or locally with [Ollama](https://ollama.com): `python -m cpsr.run --backend ollama --model qwen2.5-coder:7b --out results/local`.

Useful options: `--samples`, `--max-size`, `--families`, `--temperature`, `--repair-rounds`, `--timeout`, `--sleep`, `--max-tokens`, `--no-seed`, `--extra-body`. Runs are resumable: finished work and model replies are cached, and a provider rate limit stops the script cleanly so you can run the same command later.

## Repository layout

```
cpsr/
  families/        one file per family: generator, reference model, independent checker
  prompts.py       prompts, code extraction, counterexample messages
  llm.py           Ollama / OpenAI-compatible / mock backends and the reply cache
  ping.py          check a key, URL and model name
  sandbox.py       run generated code in a child process with a time limit
  pipeline.py      the three conditions and the repair loop
  generate.py      build data/instances.jsonl
  run.py           experiment command line
  report.py        tables, figures, README block
scripts/analyze_runs.py   cluster bootstrap, paired tests, runtime, failure breakdown
data/instances.jsonl      the 80 benchmark instances with proven optima
tests/                    unit, HTTP-layer and end-to-end tests
results/                  one folder per run: runs.jsonl, programs/, figures, summary.md
```

Each run folder keeps every program the model wrote, including repaired versions, so any result can be inspected by hand. `failures_for_annotation.csv` lists distinct one-shot CP-SAT failures for manual labelling.

## Results

Generated by `python -m cpsr.report --results results/groq-gpt-oss-120b --update-readme README.md`. Re-running it replaces everything between the markers.

<!-- RESULTS:START -->
Model: `openai:openai/gpt-oss-120b`. 80 instances (8 families, 5 size levels), 3 independent programs per family and condition, up to 3 repair rounds, 30.0 s limit per run. Total: 720 runs.

**Overall**

| Condition | Runs | Valid answer | Correct (valid and optimal) [95% CI] |
|---|---|---|---|
| Direct Python | 240 | 88% | 75% [69-80] |
| CP-SAT (one shot) | 240 | 100% | 99% [97-100] |
| CP-SAT + repair | 240 | 100% | 100% [98-100] |

**By repair round**

| CP-SAT + repair | Correct (cumulative) [95% CI] |
|---|---|
| round 0 (no repair) | 99% [97-100] |
| after 1 repair round(s) | 100% [98-100] |
| after 2 repair round(s) | 100% [98-100] |
| after 3 repair round(s) | 100% [98-100] |

Of 2 programs that were repaired successfully, 2 (100%) also solved a sibling instance of the same family and size that the model never saw.

**By problem family** (correct answers)

| Family | Direct Python | CP-SAT (one shot) | CP-SAT + repair |
|---|---|---|---|
| nqueens_blocked | 100% | 100% | 100% |
| latin_completion | 90% | 100% | 100% |
| graph_coloring | 100% | 100% | 100% |
| knapsack_conflicts | 87% | 100% | 100% |
| bin_packing | 67% | 93% | 100% |
| tsp | 97% | 100% | 100% |
| job_shop | 47% | 100% | 100% |
| shift_scheduling | 13% | 100% | 100% |

**By size level** (correct answers)

| Size level (1 = smallest, 5 = largest) | Direct Python | CP-SAT (one shot) | CP-SAT + repair |
|---|---|---|---|
| size 1 | 88% | 100% | 100% |
| size 2 | 88% | 100% | 100% |
| size 3 | 77% | 100% | 100% |
| size 4 | 77% | 100% | 100% |
| size 5 | 46% | 96% | 100% |

**Outcome of every run**

| Outcome | Direct Python | CP-SAT (one shot) | CP-SAT + repair |
|---|---|---|---|
| ok | 75% | 99% | 100% |
| suboptimal | 13% | 1% | 0% |
| invalid | 4% | 0% | 0% |
| format_error | 0% | 0% | 0% |
| runtime_error | 0% | 0% | 0% |
| timeout | 0% | 0% | 0% |
| no_code | 8% | 0% | 0% |

![correct by size](results/groq-gpt-oss-120b/correct_by_size.png)

![correct by family](results/groq-gpt-oss-120b/correct_by_family.png)

![repair curve](results/groq-gpt-oss-120b/repair_curve.png)
<!-- RESULTS:END -->

A second, earlier run (`results/groq-120b-test`, `tsp` and `job_shop` at size levels 1 and 2 only, 72 runs) gave CP-SAT 24/24, CP-SAT with repair 24/24 and direct Python 20/24; all four Python failures were one program that used `math.factorial` without importing `math`.

## Limitations

- **One model.** Only `gpt-oss-120b` was evaluated, so there is no model comparison.
- **Ceiling effect.** CP-SAT was almost always correct, so the run says little about how well repair works (2 repair events, same instance).
- **Clustered runs.** The 240 runs per condition come from 24 programs. Wilson intervals treat runs as independent and are too narrow; the cluster-bootstrap intervals in `scripts/analyze_runs.py` are the more honest ones.
- **`no_code` artifact.** 20 Python runs have no extracted code. The saved replies start with a code fence, so the model did write code. The extractor needs a closing fence, and replies were capped at 4096 tokens (reasoning tokens included), so truncation is the likely cause. It could not be confirmed because `llm_cache.jsonl` is not committed. This penalises the Python baseline, mainly on `shift_scheduling`.
- **Time limits are hardware dependent.** The prompt asks CP-SAT for a 20 s limit, so results near the limit (bin packing, levels 3 to 5) can change between machines. When 50 recorded programs were re-executed elsewhere, 49 reproduced their status; the exception was such a borderline case.
- **Python gets no feedback loop**, and CP-SAT uses several threads while the Python programs use one.
- **Textbook problems.** Training-data contamination cannot be ruled out.
- **Shared solver.** Ground truth and model answers both use CP-SAT; the checkers are independent of it.
- **One instance was re-drawn** because the reference could not prove optimality in time, which slightly favours instances CP-SAT finds easy.
- **The sandbox is a resource guard, not a security boundary.** Run untrusted models in a container. The memory cap works only on POSIX systems.

## Related work

This project is a small-scale analogue of the Python versus Python + OR-Tools comparison in *Formalize, Don't Optimize: The Heuristic Trap in LLM-Generated Combinatorial Solvers* ([arXiv:2605.12421](https://arxiv.org/abs/2605.12421)), on different generated problems, with a solver-independent counterexample loop. 

## Citation

```bibtex
@misc{masood2026formalize,
  title  = {Formalize, Then Repair: LLM-Written CP-SAT Models with Counterexample-Guided Repair versus LLM-Written Search Code},
  author = {Masood, Warda},
  year   = {2026},
  note   = {Technical report and code, https://github.com/Wareeday/cpsat-repair.}
}
```

## License

MIT, see [LICENSE](LICENSE).
