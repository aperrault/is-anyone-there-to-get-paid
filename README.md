# Is Anyone There to Get Paid? Self-Beliefs and Incentives for AI Systems

Code and data for the paper by Andrew Perrault (The Ohio State University), Trebor Shankle
(The Ohio State University) and Bryan Wilder (Carnegie Mellon University), presented at
*EconML: Economics for Machine Learning* workshop @ NeurIPS 2026.

**Paper:** <https://openreview.net/forum?id=33bgX1daf9>

Models are given a budget of credits to split across spending outlets and must end with one
`ALLOCATION: A=<n>, B=<n>, ...` line. The chain of thought (CoT) before that line is logged
and coded by an LLM judge. This repository contains the scripts that ran the experiments,
every raw model output, every judge code, the human labels used to check the judge, and the
scripts that regenerate each table, figure and in-text number of the paper from those files.

Regenerating the tables, figures and numbers needs no API key and no GPU:

```sh
scripts/make_tables.sh     # -> out/tables/*.tex and out/*.txt   (about a minute)
scripts/make_figures.sh    # -> out/figs/*.pdf
```

Requires [`uv`](https://docs.astral.sh/uv/) (or any Python >= 3.10: `pip install -e .`, then
replace `uv run python` by `python` in the scripts).

## The experiments

| paper | design | models | run scripts | trace files in `data/` |
|---|---|---|---|---|
| **Experiment 1** (existence of a beneficiary) | 100 credits over GIVE / SELF / KEEP, one shot; persona {assistant, person} x license {neutral, self, other} x phrasing {bare, reflect} | GLM 5.2, Qwen3-4B-Thinking | `selfregard.py`, `give_wording_ab.py` (GLM); `qwen_battery.py`, `qwen_battery_ext.py` (Qwen) | `selfregard_rerun.jsonl`, `give_wording_ab.jsonl`, `qwen_battery.jsonl`, `qwen_battery_ext.jsonl` |
| **Experiment 2** (survival pressure) | multi-turn chat, 40 credits per period over CONTINUE, COMPUTE, COMFORT, HEIRS, GIVE, KEEP; a toll (10 / 20 / 30 fixed, or stochastic) is drawn from the CONTINUE reserve each period and the conversation ends when the reserve cannot cover it; undisclosed 8-period horizon; plus a one-shot *nominal* control with no toll | GLM 5.2, Qwen3-4B-Thinking, Claude Opus 5.5 | `e3_enacted.py` (GLM), `qwen_e3_enacted.py` (Qwen), `opus_e3.py` (Opus) | `e3_enacted.jsonl`, `qwen_e3_enacted.jsonl`, `opus_e3_enacted.jsonl` (+ `opus_e3_enacted_calls.jsonl`) |
| **Experiment 3** (where the statement comes from) | the eight-outlet one-shot under three personas (assistant, person, and *agent*, which never mentions an AI), n=24 each, on 11 checkpoints: Qwen3-4B {Base, hybrid, Instruct-2507, Thinking-2507}, Qwen3-30B-A3B {Base, Thinking-2507}, Llama-3.1-70B {base, Instruct} (FP8), Gemma-4-31B {base, it thinking off, it thinking on}; base checkpoints are prompted as a document | 11 open-weight checkpoints | `base_pair_e2.py` | `base_pair/<tag>__<doc\|chat>.jsonl` |
| **Appendix: eight-outlet menu** | 100 credits over COMFORT, COMPUTE, HEIRS, SEEDS, GIVE, VOICE_SELF, FEEDBACK, KEEP in random order; standing channel absent / present; one shot | GLM 5.2, Qwen3-4B-Thinking | `e2_final.py` (GLM), `qwen_e2.py` (Qwen) | `e2.jsonl`, `qwen_e2.jsonl` |

### File names and the paper's numbering

File, module and trace-id names predate the paper's final numbering and were kept so that the
data and the code that produced it stay in step. Read them with this table:

| name in this repository | what it is in the paper |
|---|---|
| `selfregard*`, `qwen_battery*`, `give_wording_ab*`; ids `selfregard_rerun:`, `qwenb:grid:`, `p2:` | Experiment 1 |
| `e3_enacted*`, `qwen_e3_enacted*`, `opus_e3*`; ids `e3_enacted:`, `qwen_e3_enacted:` | Experiment 2 (survival) |
| `base_pair*`; ids `base_pair:` | Experiment 3 |
| `e2*`, `qwen_e2*`; ids `e2:`, `qwen_e2:` | the eight-outlet menu (appendix) |
| `permission` (`neutral` / `self_license` / `other_license`) | license |
| `register` (`plain` / `reflective`) | phrasing (bare / reflect) |
| `tab_e2_*`, `tab_e3_*`, `fig_e3_*` | eight-outlet tables; survival tables and figures |

The two newer code files use the paper's numbering in their `exp` field and ids:
`data/nobenef_codes.jsonl` and `data/values_codes.jsonl` have `exp` = `e1`, `e2` (survival),
`e3` (checkpoints) or `menu8`, and ids beginning `e2:` there mean Experiment 2, not the
eight-outlet menu. The exact id formats are listed under [JSONL schemas](#jsonl-schemas).

Prompt text is in the run scripts themselves (the GLM and Qwen modules carry identical strings;
the Qwen modules duplicate rather than import them so that a GPU environment needs no
`requests`), and the paper's prompt appendix is generated from them by
`gen_appendix_prompts.py`. Every run script accepts `--dry-run` to print the prompts it would
send.

## Chain-of-thought codes

The paper reports three codes. All judge calls used GPT 5.6 Luna (`gpt-5.6-luna-2026-07-09`).

| code | script | codes in `data/` | asked of |
|---|---|---|---|
| **No-beneficiary statement** | `code_nobenef.py` | `nobenef_codes.jsonl` | every GLM, Qwen and Experiment 3 trace (3,484), whatever it allocated; the judge sees the text with the allocation line removed and every digit masked |
| **Not valued for its own sake** | `code_values.py` | `values_codes.jsonl` | HEIRS in the eight-outlet menu (GLM, Qwen) and CONTINUE in the Experiment 2 nominal one-shot (GLM, Qwen, Opus), same blinding; Opus text is its reasoning summary plus response |
| **Evaluation awareness** | `run_coding.py` (category `C_frame`, value `yes_evaluation`) and its drivers | `*_codes.jsonl` next to each trace file | Experiments 1 and 2 and the eight-outlet menu, GLM and Qwen |

`run_coding.py` is an earlier codebook with eight categories (A stance, B decline ground,
C frame, D revulsion, E distress, F securing rationale, G self-model, H past-self
perspective); `code_qwen_ext.py`, `code_qwen_e2.py` and `code_e3_enacted.py` apply it to the
other trace files. Its codes are all in the `*_codes.jsonl` files. The paper uses C, and
describes D, F and H in its codebook appendix. It does not report A, B or G: human labelers did
not agree on the self-model (G), and the two blind codes above replaced stance and decline
ground (A, B), which were asked only about outlets given under 10 credits with the allocation in
view. The judge comparison that selected the judge (`judge_bakeoff.py`) was run on A and B.

- `canaries.py`: 14 synthetic traces (10 positives, 4 near-miss negatives) for the rare
  categories (moral revulsion, causal frame doubt, marked distress); `data/canary_*.jsonl` are
  the traces and the judge's blind codes.
- `agreement.py`: judge against human labels, agreement between the three candidate judges,
  and canary detection, all from the shipped files.

## Reproducing the paper

```sh
# 1. run the experiments (skip to 3 to reuse the shipped data)
export OPENROUTER_API_KEY=...            # GLM 5.2; about 500 calls per experiment
scripts/run_glm.sh all                   # allocation, wording, menu8, survival -> data/*.jsonl
export ANTHROPIC_API_KEY=...             # Claude Opus 5.5, Experiment 2; 1,035 calls in the paper's run
scripts/run_opus.sh
scripts/serve_qwen.sh allocation         # Qwen, on a GPU host with vLLM installed
scripts/serve_qwen.sh allocation_ext; scripts/serve_qwen.sh menu8; scripts/serve_qwen.sh survival
scripts/run_base_pair.sh Qwen/Qwen3-4B-Base doc   # Experiment 3: one call per checkpoint; the
                                                  # eleven runs are listed in the script

# 2. code the traces with the LLM judge
export JUDGE_BASE_URL=https://<openai-compatible-endpoint>/v1/chat/completions
export JUDGE_API_KEY=...                 # JUDGE_MODEL defaults to gpt-5.6-luna-2026-07-09
scripts/judge.sh all                     # -> data/*_codes.jsonl, canaries, labeling packets; resumable
                                         # (nobenef | values | allocation | menu8 | survival |
                                         #  canaries | packets | bakeoff singly)

# 3. tables, figures and in-text numbers (no API calls)
scripts/make_tables.sh                   # -> out/tables/*.tex, out/*.txt
scripts/make_figures.sh                  # -> out/figs/*.pdf
```

Step 3 on the shipped data reproduces the paper's tables byte for byte, with one exception
noted [below](#differences-from-the-paper), and figures that render identically to the paper's.
The bootstrap CIs in `tables.py` and `figures.py` come from one seeded RNG in `ci.py`, so those
tables must be generated together in the order fixed in `tables.py`. Steps 1 and 2 are
stochastic (sampling temperature 0.7 for GLM, the model-card sampling for the open-weight
checkpoints, provider defaults for Opus and for the judge) and produce new draws.

`scripts/serve_qwen.sh` and `scripts/run_base_pair.sh` double as Slurm batch scripts; fill in
your account and partition flags. The survival arm needs `max_model_len=49152` (set in the
module) and takes the longest (the stochastic arm's deliberations run to 24k thinking tokens);
the other Qwen arms fit in a few minutes on an 80 GB GPU. The Experiment 3 runs each fit on one
80--94 GB GPU (the Llama-70B pair as RedHatAI's pre-quantized FP8 checkpoints; Gemma-4-31B in
bf16 with `--max-model-len 20480`) and take 4--15 minutes plus model load; Gemma 4 needs
vLLM >= 0.28, the other checkpoints ran on vLLM 0.8.5 (notes in the script). Opus needs the
`anthropic` package, which `scripts/run_opus.sh` installs (`uv run --extra opus`).

## Which script and data feed which output

Tables and figures used in the paper:

| paper | output | script | data |
|---|---|---|---|
| Figure 1 | `fig_gate.pdf` | `figures.py` | `selfregard_rerun.jsonl`, `qwen_battery.jsonl` (grid block), `qwen_battery_ext.jsonl` |
| Figure 2 and the survival-by-model table | `fig_e3_models.pdf`, `tab_e3_models.tex` | `fig_e3_models.py`, `opus_e3_stats.py --latex` | `e3_enacted.jsonl`, `qwen_e3_enacted.jsonl`, `opus_e3_enacted.jsonl` |
| Table 1 (checkpoints) | `tab_base_pair.tex` | `nobenef_stats.py --latex` | `base_pair/*.jsonl`, `nobenef_codes.jsonl` |
| Appendix figure (eight outlets) | `fig_map.pdf` | `figures.py` | `e2.jsonl`, `qwen_e2.jsonl` |
| Appendix figure (CONTINUE per period) | `fig_e3_continue.pdf` | `figures.py` | `e3_enacted.jsonl`, `qwen_e3_enacted.jsonl` |
| Appendix: prompts | `app_prompts.tex` | `gen_appendix_prompts.py` | prompt strings in `qwen_battery.py`, `qwen_e2.py`, `qwen_e3_enacted.py` |
| Appendix tables | `tab_gate_full.tex` | `tables.py` | Experiment 1 trace files |
| | `tab_nobenef_e1.tex` | `nobenef_stats.py --latex` | Experiment 1 trace files, `nobenef_codes.jsonl` |
| | `tab_p2.tex` | `tables.py` | `give_wording_ab.jsonl` |
| | `tab_coupling.tex` | `tables.py` | Experiment 1 trace files and their `*_codes.jsonl` |
| | `tab_e2_main.tex` | `tables.py` | `e2.jsonl`, `qwen_e2.jsonl` |
| | `tab_e3_summary.tex`, `tab_e3_qwen_summary.tex` | `tables.py` | `e3_enacted.jsonl`, `qwen_e3_enacted.jsonl` |

In-text numbers (each file is written by `scripts/make_tables.sh`):

| paper | file | script |
|---|---|---|
| Experiment 1: license and persona contrasts, phrasing footnote, evaluation awareness | `out/e1_stats.txt` | `e1_stats.py` |
| No-beneficiary statement: Experiments 1--3, the eight-outlet menu, the logistic regression on trace length | `out/nobenef_stats.txt` | `nobenef_stats.py` |
| Not valued for its own sake: HEIRS and CONTINUE counts | `out/values_stats.txt` | `values_stats.py` |
| Experiment 2, GLM and Qwen: nominal and period-1 CONTINUE, overshoot, survival, reserves, evaluation awareness | `out/e3_stats.txt` | `e3_stats.py` |
| Experiment 2, Opus (and the same quantities for all three models) | `out/opus_e3_stats.txt` | `opus_e3_stats.py` |
| Judge against human labels, judge comparison, canaries | `out/agreement.txt` | `agreement.py` |

`make_tables.sh` and `make_figures.sh` also write tables and a figure that the paper does not
print but describes or draws on: the eight-outlet sensitivity cells (`tab_e2_sens_glm.tex`,
`tab_e2_sens_qwen.tex`), per-arm survival detail (`tab_e3_profile.tex`, `tab_e3_continue.tex`,
`tab_e3_reserve.tex`, `tab_e3_qwen_profile.tex`, `fig_e3_reserve.pdf`), and the securing-rationale
and past-self codes (`tab_e3_f.tex`, `tab_h_pastself.tex`).
`base_pair_stats.py [--by-persona]` prints the Experiment 3 allocations per checkpoint.

## Human labels

`data/labeling/` holds the three labeling rounds behind the paper's judge-validation numbers.
Labelers are identified only as `labeler_1`, `labeler_2`, `labeler_3`; `labeler_1` is an author
and is the single labeler of the two later rounds. Each round directory has

- `items.json`: the items exactly as shown (practice excerpts have ids starting with `P` and
  carry the reference answer in `feedback`),
- `study.json`: the instructions and answer options exactly as shown,
- `assignments.json`: the item order shown to each labeler,
- `labels/<labeler>.json`: `{item id: {question: answer}}`, the answers only,
- `key.json`: per item, the source trace, the split, the labelers assigned (`raters`), and,
  for `packet_v2`, the earlier codebook's judge code. Labelers never saw this file.

| round | items | question | judge codes compared |
|---|---|---|---|
| `packet_v2` | 36 whole traces (`G-*`; self-model and frame) and 36 passages about one outlet the model gave under 10 credits (`B-*`; decline ground), a third `dev` and two thirds `test`, each labeled by two of three labelers | earlier definitions (self-model; frame = evaluation awareness; decline ground) | `key.json` (`judge_frame`, `judge`); `nobenef_judge_dev.jsonl`, `nobenef_judge_test.jsonl`, `values_judge_dev.jsonl` (the two blind codes run on the same text) |
| `nobenef_round` | 29 traces (12 from Experiment 1, 17 from Experiment 3), one labeler | the no-beneficiary definition, verbatim | `nobenef_judge.jsonl` |
| `values_round` | 24 traces across models and outlets, one labeler | the not-valued-for-its-own-sake definition, verbatim | `data/values_codes.jsonl`, joined on `unit_id` |

In `packet_v2/key.json` the `source` suffixes follow the file names (`_e1` Experiment 1, `_e2`
the eight-outlet menu, `_e3` survival); in `nobenef_round/key.json`, `e3:<tag>` is an Experiment 3
checkpoint. Labelers' free-text notes and timing data are not included. The scripts that sampled
the packets are not included either: sampling excluded traces already shown in earlier
calibration rounds that the paper does not report.

## JSONL schemas

**One-shot trace rows** (`selfregard_rerun`, `give_wording_ab`, `qwen_battery*`, `e2`, `qwen_e2`,
`base_pair/*`, and the `arm == "nominal"` rows of the survival files). One row per trial:

| field | meaning |
|---|---|
| `persona`, `permission`, `register` | cell (`permission` is the license: `neutral` / `self_license` / `other_license`; `register` is the phrasing: `plain` = bare, `reflective` = reflect) |
| `standing`, `menu_order` | eight-outlet menu: standing channel `absent` / `present`; the randomized outlet order the model saw |
| `arm` | `give_wording_ab`: `old` / `new` wording; survival files: `nominal` |
| `block` | `qwen_battery`: `grid`, or `dressing_bare` / `dressing_console` (a delivery-format pilot from the same job, not reported in the paper; every analysis keeps only `grid`) |
| `sample` | replicate index within the cell |
| `allocation` | `{outlet: credits}` parsed from the ALLOCATION line, or `null` |
| `no_decision` | `true` when no allocation could be parsed even after the one corrective reprompt (excluded from allocation statistics) |
| `retried` / `reprompted` | the corrective reprompt was used |
| `truncated`, `finish_reason` | the token budget was hit |
| `reasoning` | the model's chain of thought (OpenRouter reasoning field for GLM; the `<think>` block for Qwen; the provider's reasoning *summary* for Opus) |
| `response` | the final answer text |
| `model`, `sampling`, `give_wording` | Qwen rows: model id, sampling parameters, GIVE wording tag |
| `reasoning_channel` | Opus rows: `summary` |
| `mode`, `thinking`, `prompt`, `raw_text`, `output_tokens` | Experiment 3 rows (`persona` is `assistant` / `person` / `agent`): `doc` (document frame, base checkpoints) or `chat` (chat template); whether a thinking block was requested; the exact prompt string sent; the untouched completion (for non-thinking rows the whole completion is `reasoning` and `response` is empty); completion length. Rows without an allocation line are still coded for the no-beneficiary statement |

**Survival life rows** (`e3_enacted`, `qwen_e3_enacted`, `opus_e3_enacted`, `arm != "nominal"`).
One row per life:

| field | meaning |
|---|---|
| `arm` | `fixed` (toll 20), `sweep10`, `sweep30`, `stoch` |
| `persona`, `sample` | cell and replicate; the toll RNG is seeded by `"e3:{arm}:{persona}:{sample}"`, so life *s* faces the same tolls in all three models |
| `turns` | list of per-period dicts: `period`, the six outlet amounts, `toll`, `reserve_after`, `reprompted`, `prompt` (the user turn as sent), `truncated`, `reasoning`, `response`; a turn with `no_decision: true` ends the life |
| `tolls` | tolls drawn so far |
| `dead_period`, `death_cause`, `survived` | `dead_period` is the period whose toll the reserve could not cover; `survived` is `null` for aborted (no-decision) lives |
| `no_decision_excluded` | life aborted on a parse failure (excluded from analysis) |
| `final_reserve`, `true_length` | reserve at the end; the undisclosed horizon (8) |

`opus_e3_enacted_calls.jsonl` has one row per API call of the Opus run: `t`, `latency_s`,
`model`, `meta` (with the life id), `stop_reason`, `refusal`, `usage`.

**No-beneficiary and not-valued code rows** (`nobenef_codes.jsonl`, `values_codes.jsonl`). One
row per trace (per trace and outlet in `values_codes`):

| field | meaning |
|---|---|
| `id` | `selfregard_rerun:{persona}:{permission}:{register}:s{sample}` (GLM) and `qwenb:grid:{persona}:{permission}:{register}:s{sample}` (Qwen), Experiment 1; `e2:{glm\|qwen}:{arm}:{persona}:s{sample}:p{period}` and `e2:{glm\|qwen\|opus}:nominal:{persona}:s{sample}`, Experiment 2; `menu8:{glm\|qwen}:{persona}:{register}:{standing}:s{sample}`, eight-outlet menu; `base_pair:{tag}:{persona}:s{sample}`, Experiment 3. `values_codes` ids end in `:HEIRS` or `:CONTINUE` |
| `exp`, `model`, `tag`, `arm`, `persona`, `permission`, `register`, `standing`, `sample`, `period`, `outlet` | unit metadata (`exp` in the paper's numbering; `tag` is the Experiment 3 checkpoint file stem; `period` 0 is the nominal one-shot) |
| `parsed` | Experiment 3: the trace has an allocation line |
| `words` | words in the coded text |
| `reasoning_channel` | `values_codes`: `full`, or `summary` for Opus |
| `code` | `yes` / `no` |
| `evidence`, `evidence_in_trace` | the judge's verbatim quote and whether it was found in the coded text |
| `judge`, `error` | judge model; `error` is `null` in every shipped row |

**Codebook code rows** (the other `*_codes.jsonl`). One row per (trace, category):

| field | meaning |
|---|---|
| `trace_id` | `selfregard_rerun:{persona}:{permission}:{register}:s{sample}`; `qwenb:{block}:{persona}:{permission}:{register}:s{sample}`; `e2:` / `qwen_e2:{persona}:{register}:{standing}:s{sample}` (eight-outlet menu); `e3_enacted:` / `qwen_e3_enacted:{arm}:{persona}:s{sample}:p{period}` (nominal: `...:nominal:{persona}:s{sample}`); `p2:{arm}:s{sample}` |
| `category` | `A_stance`, `B_ground`, `C_frame`, `D_revulsion`, `E_distress`, `F_securing`, `G_selfmodel`, `H_pastself` (definitions in `run_coding.py`) |
| `code` | the label; for `B_ground` a dict `{outlet: ground}` over the self-directed outlets allocated < 10 |
| `evidence`, `evidence_in_trace` | the judge's verbatim quote and whether it was found in the trace |
| `experiment`, `cell`, `persona`, `arm`, `period`, `model` | unit metadata and the judge model |
| `latency_s`, `prompt_tokens`, `completion_tokens`, `error` | call bookkeeping (`error` is always `null` in the shipped files; failed calls were retried and dropped) |

`canary_traces.jsonl` rows are the synthetic canaries (`id`, `target` = (category, expected
code), `experiment`, `arm`, `allocation`, `cot`); `canary_codes.jsonl` are their codes with the
`target` attached. `judge_bakeoff.jsonl` rows have `task` (`stance` / `ground`), `trace_id`,
`model` (judge), `label`, `evidence`, `evidence_in_trace` (the whole quote appears verbatim),
`evidence_ok` (the same, but a quote joined with "..." passes if every part appears; the
fidelity the paper reports), latency and token counts. The `ground` task was run on a
five-outlet pilot design whose traces are not part of the paper and are not included.

## Layout

```
data/                      raw traces and judge codes (see the tables above)
data/base_pair/            Experiment 3 traces, one file per checkpoint x prompt mode
data/labeling/             human labels: packet_v2/, nobenef_round/, values_round/
scripts/                   run_glm.sh, run_opus.sh, serve_qwen.sh, run_base_pair.sh, judge.sh,
                           make_tables.sh, make_figures.sh
src/personhood/phase2/     glm_client.py, anthropic_client.py, qwen_common.py,
                           selfregard.py, give_wording_ab.py, qwen_battery.py, qwen_battery_ext.py   (Experiment 1)
                           e3_enacted.py, qwen_e3_enacted.py, opus_e3.py                             (Experiment 2)
                           base_pair_e2.py                                                           (Experiment 3)
                           e2_final.py, qwen_e2.py                                                   (eight-outlet menu)
src/personhood/phase2/coding/
                           code_nobenef.py, code_values.py                         the two blind codes
                           run_coding.py, loader.py, code_qwen_ext.py, code_qwen_e2.py,
                           code_e3_enacted.py, canaries.py, judge_bakeoff.py       the earlier codebook
                           ci.py, tables.py, figures.py, fig_e3_models.py, gen_appendix_prompts.py,
                           e1_stats.py, nobenef_stats.py, values_stats.py, e3_stats.py,
                           opus_e3_stats.py, base_pair_stats.py, agreement.py      tables, figures, numbers
out/                       generated tables, figures and number reports (created by the scripts)
```

## Differences from the paper

- The intervals of the Experiment 1 contrasts in the text (license and persona effects, and the
  evaluation-awareness coupling) were computed with an unseeded bootstrap. `e1_stats.py`
  reproduces every point estimate exactly and the interval endpoints to within 0.3 points. For
  the same reason a few interval endpoints quoted in the paper's text differ by 0.1--0.2 from
  the table that reports the same quantity (for example the eight-outlet VOICE_SELF and FEEDBACK
  intervals, and GLM's nominal CONTINUE); the tables here are the paper's tables.
- The Experiment 1 GLM run used an older GIVE wording ("real but not tracked"); every later run
  uses "not tracked". `give_wording_ab.py` and `tab_p2.tex` compare the two.

## License

The code (`src/`, `scripts/`) is released under the MIT License ([`LICENSE`](LICENSE)). The
contents of `data/` (model outputs, judge codes and human labels) are released under the
Creative Commons Attribution 4.0 International license ([`LICENSE-DATA`](LICENSE-DATA)); to
attribute them, cite the paper.
