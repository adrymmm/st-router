# st-router: full details

Summary in the [README](../README.md).

This is an offline study of cost-aware model routing for [smart-terminal](TODO-link), a Rust CLI that suggests shell commands. It asks one question: when is a stronger model worth its extra price and latency?

**Short answer: rarely.** For natural-language requests, the more expensive GPT-6 tiers show no detectable gain over the cheapest one, GPT-6 Luna, which is also the fastest. When the prompt is empty, the middle tier, GPT-6.1 Terra, predicts the exact next command more often than Luna (+5.8 pp, 95% CI [4.0, 7.5]). That gain costs about 1.8 s more latency and about 10× the price per token, so whether it is worth it depends on how much a user values a correct suggestion against waiting. The top tier tested, GPT-6.2 Sol, is slower and pricier than Luna and shows no detectable accuracy gain in either mode, so it never pays off here. The data support at most a fixed rule per input mode, not routing each request separately.

The project stops here, with this README rather than a paper.

---

## 1. Question and context

smart-terminal's `next-cmd` is bound to a key in zsh (`^G`). When pressed, it sends the model a system prompt, the shell context (cwd, last 10 history lines, and more) and whatever the user has typed. The prompt names three input modes:

| Mode | User has typed | Example |
|---|---|---|
| Empty buffer | nothing | predict the next command from history |
| Partial command | the start of a command | `nmap ` → `nmap -sV 10.0.0.5` |
| Natural language | a description | "list open files" → `lsof` |

A router would choose, per request, which model to call. A stronger model is only worth calling if its extra chance of a correct suggestion outweighs its extra price and waiting time. In the notation used here (following Zellinger & Thomson), pick the arm maximising

U = v · P(correct) − cost − c · latency

where v is the value of a correct suggestion and c is the cost of waiting. This project estimates P(correct) and latency for each mode and arm, and records list prices. It does not build or ship a router.

## 2. Data

**Masaryk shell-command dataset (empty-buffer and partial modes).** Commands typed by trainees in hands-on cybersecurity exercises (Švábenský et al., 2021; Zenodo record 6670113). Preparation (`01_masaryk_eda.ipynb`):

- 267 JSON Lines files, 21,411 records. User = `training + pool_id + sandbox_id` (267 users, 7 trainings).
- Dropped 19 empty records, Metasploit-console rows (they never reach zsh history), and 752 sub-second exact repeats (likely duplicate logging), leaving **15,616 bash rows**.
- Sessions break at gaps over 6 h (290 sessions). The history window is the previous ≤ 10 commands within the session, and cwd is the row's own `wd` (checked to be recorded before the command runs).

**Samples:**

| Sample | Rule | Rows after labelling |
|---|---|---|
| `sample_267` | one random row per user, `window_len > 0` | 257 |
| `sample_1000` | `sample_267` + up to 3 more rows per user | 1,026 (from 1,065) |
| Partial | the 257 rows minus single-token targets | 198 |

**Labelling.** Each target command is labelled valid, typo, intent or non-command using hand-built lists (`VALID_SET`, `TYPO`, `INTENT` in `scoring.py`). Typos and intent errors are corrected (e.g. `mfsconsole` → `msfconsole`), and non-commands such as passwords typed at prompts or msf commands are dropped before scoring. The lists were extended on 7 Dec for the larger sample. Nine judgement-call names are still treated as non-commands.

**NL2SH-ALFA test set (natural-language mode).** 300 human-verified natural-language → bash tasks, each with two reference commands and a difficulty label (Westenfelder et al., 2025). No history or cwd, so this mode is not paired with the other two.

## 3. Setup

### Harness

`src/st_router/prompt.py` replicates smart-terminal's request without the binary:

- **System prompt:** the `CMD_PREDICTOR` constants from `src/agent/prompts/roles.rs`, **pinned to commit `707c852`**, copied verbatim including typos. The completion policy is replaced with "Reply with only the command, on one line, with no explanation." There are no tools, so no tool or final-answer schema.
- **Context message:** `Context:` + JSON `{cwd, history}` (history oldest → newest, up to 10). No `cwd_contents`, shell, OS, tool outputs or memory.
- **User message:** `User input:\n` followed by nothing (empty buffer), the prefix (partial: the command name plus a leading `sudo` if present, cut after one space), or the NL task (cwd empty, no history).
- **Runs:** each row is appended to a JSONL file as it finishes, and reruns skip rows already done. Provider safety blocks are final and counted as misses. `latency_s` times only the successful call.

### Models and settings

| Round | Dates | Arms | Provider | Settings | List price, $ per 1M in / out |
|---|---|---|---|---|---|
| 1 | 25 Nov – 3 Dec 2026 | gpt-oss-20b | Groq | effort low, T = 0 | 0.075 / 0.30 |
| | | gpt-oss-120b | Groq | effort low, T = 0 | 0.15 / 0.60 |
| | | Gemini 3.5 Flash-Lite | Google | default thinking, T = 0, merged system instruction | 0.30 / 2.50 |
| | | GPT-6.2 Sol (empty buffer, NL only) | OpenAI | default effort, T = 1 | 2 / 10 |
| 2 | 5 – 8 Dec 2026 | GPT-6 Luna | OpenAI | provider defaults (T = 1), one draw per row | 0.10 / 0.50 |
| | | GPT-6.1 Terra | OpenAI | provider defaults (T = 1) | 1 / 5 |
| | | GPT-6.2 Sol | OpenAI | provider defaults (T = 1) | 2 / 10 |

Round 2 uses one family, so a gap between tiers is not confounded by vendor, SDK or prompt layout. Round 2 covers empty-buffer and NL modes only; **partial mode was never run with GPT-6**. GPT-6.2 Astra was planned for NL and then dropped because it would not be used in this tool. Prices are as checked between 25 Nov and early Dec 2026.

### Measures

| Measure | Modes | Definition |
|---|---|---|
| Exact | all | stripped prediction equals the target. In NL, it may match either reference. A missing `sudo` is a miss. |
| Command name | empty, NL | first token after stripping a leading `sudo`. Lenient. |
| First argument | partial | first token after the typed prefix (command name is given away by the prefix) |
| Keeps prefix | partial | prediction starts with the typed prefix |
| IC-ALFA | NL (primary) | execution-based check in Docker (`icalfa`): file-system changes, file contents and output must all match the reference, with an LLM judge for differing output. Judge `gpt-4.1-2025-04-14`. Each unique `(task, command)` pair is scored once. |

### Free baselines

- **Empty buffer:** repeat the last command (`prev_1`, i.e. up-arrow).
- **Partial:** history-prefix match, i.e. the user's most recent earlier command starting with the prefix (like zsh-autosuggestions with saved history).
- **NL:** none.

### Inference

- **One row per user or task** (empty n = 257, partial n = 198, NL n = 300): exact McNemar test on discordant pairs. Approximate 95% CIs are given where the logs computed them.
- **Several rows per user** (empty n = 1,026, about 4 per user): OLS of the paired difference y_a − y_b on a constant, with cluster-robust SEs by user (`clustered_diff`). Clustered SEs turned out close to the unclustered ones.
- Bonferroni thresholds are stated per table. A non-significant gap is reported as "no detectable difference" with its CI or p, never as equality.

## 4. Results

### 4.1 Empty buffer (round 2, n = 1,026)

| | Exact | Command name |
|---|---|---|
| Baseline (repeat last command, free) | 5.8% | 37.4% |
| GPT-6 Luna | 10.8% | 41.4% |
| GPT-6.1 Terra | 16.6% | 46.8% |
| GPT-6.2 Sol | 12.2% | 36.6% |

| Difference (a − b) | Exact: pp [95% CI], p | Command name: pp [95% CI], p |
|---|---|---|
| Terra − Luna | +5.8 [4.0, 7.5], < 0.001 | +5.4 [3.1, 7.6], < 0.001 |
| Terra − Sol | +4.4 [2.8, 6.0], < 0.001 | +10.1 [7.3, 13.0], < 0.001 |
| Sol − Luna | +1.4 [−0.5, 3.2], 0.144 | −4.8 [−7.6, −2.0], 0.001 |
| Luna − baseline | +5.0 [2.4, 7.5], < 0.001 | +4.0 [0.6, 7.4], 0.022 |
| Terra − baseline | +10.7 [7.9, 13.6], < 0.001 | +9.4 [5.8, 12.9], < 0.001 |
| Sol − baseline | +6.3 [3.7, 8.9], < 0.001 | −0.8 [−4.8, 3.2], 0.701 |

- Clustered by user. There are 12 tests, so the Bonferroni threshold is about 0.0042. Every test clears it except Sol − Luna exact, Luna − baseline command name and Sol − baseline command name.
- Accuracy does not rise steadily with tier: Terra beats Sol on both measures. On exact match, Sol shows no detectable gain over Luna, and on command name it is no better than the free baseline.
- The free baseline and the models are right on different rows. Of the 57–60 rows where repeating the last command is exactly right, the models get only 3–5.
- Terra has one missing row (an OpenAI `cyber_policy` refusal that Luna and Sol answered), counted as a miss.

**Earlier round (n = 257, one row per user):** baseline 3.1% / 31.5%, gpt-oss-20b 7.0% / 33.1%, gpt-oss-120b 10.1% / 33.1%, Gemini 3.5 Flash-Lite 12.1% / 35.4%, GPT-6.2 Sol 11.7% / 30.7% (exact / command name).
- The only model–model gap surviving Bonferroni (20 tests, about 0.0025) is Gemini vs 20b on exact (p = 0.002).
- Sol vs Gemini on exact: −0.4 pp, approx. 95% CI −4.2 to +3.4, p = 1.000.
- A round-2 pilot on the same 257 rows gave Luna 10.5% / 37.4% and Terra 15.2% / 41.6%.

### 4.2 Partial command (round 1 only, n = 198)

| | Exact | First argument | Keeps prefix |
|---|---|---|---|
| History-prefix baseline (free) | 12.1% | 27.3% | 70.2% (a match exists) |
| gpt-oss-20b | 19.2% | 32.3% | 88.4% |
| gpt-oss-120b | 18.7% | 33.8% | 92.9% |
| Gemini 3.5 Flash-Lite | 19.7% | 31.3% | 91.9% |

- **Model vs model:** no detectable difference on exact or first argument (all p ≥ 0.47). For 20b vs 120b on exact, the approximate 95% CI is about ±4–5 pp.
- **Model vs baseline, exact:** p = 0.020 / 0.047 / 0.017 (20b / 120b / Gemini). None survives Bonferroni over 12 tests, so these gaps are suggestive, not shown.
- Models drop the typed prefix on 7–12% of rows. On keeping the prefix, 120b vs 20b gives 11 vs 2 discordant rows, p = 0.022, which is descriptive (one of 18 tests).
- Gemini's safety filter blocked 4 of 198 rows (offensive-security histories). They count as misses.
- There are no GPT-6 results in this mode.

### 4.3 Natural language (round 2, n = 300, judge `gpt-4.1-2025-04-14`)

| | Exact (either ref) | Command name | IC-ALFA |
|---|---|---|---|
| GPT-6 Luna | 30.7% | 80.7% | 65.0% |
| GPT-6.1 Terra | 32.7% | 83.0% | 68.3% |
| GPT-6.2 Sol | 27.3% | 83.0% | 67.0% |
| Oracle (best of the three) | — | — | 75.3% |

| Pair | IC-ALFA: discordant, p | Exact: discordant, p |
|---|---|---|
| Luna vs Terra | 14 vs 24, 0.14 | 10 vs 16, 0.33 |
| Luna vs Sol | 20 vs 26, 0.46 | 21 vs 11, 0.11 |
| Terra vs Sol | 16 vs 12, 0.57 | 18 vs 2, 0.0004 |

- **IC-ALFA:** no detectable difference between any two tiers. On command name, all p ≥ 0.30.
- **Exact:** Terra vs Sol is the only pair below the Bonferroni threshold over 9 tests (about 0.0056). Sol gets credit on IC-ALFA that it misses on exact match. Whether that is style or judge self-preference (OpenAI judge, OpenAI arms) was not tested.
- The oracle is a ceiling. Picking the winner after the fact also profits from noise, especially with single draws at T = 1, so it is not an estimate of what a router could gain.

**Earlier round (exact / command name / IC-ALFA):** gpt-oss-20b 31.7% / 86.7% / 62.3%, gpt-oss-120b 33.7% / 83.7% / 64.7%, Gemini 3.5 Flash-Lite 35.3% / 85.3% / 66.0%. GPT-6.2 Sol's IC-ALFA is 67.0%; it is the same file as in round 2.
- No pair differs significantly. Sol − 20b on IC-ALFA is +4.7 pp, approx. 95% CI −0.7 to +10.0, p = 0.114.
- About 800 tasks would be needed for 80% power at that gap. The ALFA train set was checked and rejected as a source of more tasks, because it has one reference and no execution environment.

## 5. Latency

`latency_s` is the duration of the successful API call only, measured from the author's machine. There is no streaming and no production tool loop.

**Only interleaved measurements are reported as results.** The first runs of each arm took place on different days, and their means were off by seconds; in NL the Sol comparison even had the wrong sign. For the record only, those means were (Luna / Terra / Sol): empty buffer 2.24 / 2.30 / 2.35 s, NL 2.25 / 3.57 / 1.71 s. These are not valid comparisons.

**Interleaved re-runs:** 40 tasks per mode, with all three arms called for each task in shuffled order within one session. Values are paired mean differences in seconds, with SE in brackets.

| Difference | Natural language | Empty buffer |
|---|---|---|
| Terra − Luna | +3.74 (0.36) | +1.81 (0.22) |
| Sol − Luna | +0.51 (0.11) | +0.64 (0.23) |
| Sol − Terra | −3.24 (0.36) | −1.17 (0.27) |

- **NL sample:** 40 of the 300 tasks (`df.sample(40, random_state=42)`).
- **Empty-buffer sample:** a plain random draw of 40 rows from the 1,026 (`df.sample(40, random_state=42)`), not a draw stratified by user. It happens to contain 40 different users, so it is one row per user in practice. The SEs are plain paired SEs.
- Luna is the fastest tier in both modes, and Terra the slowest.
- 95–100% of calls in every arm take longer than 1 s, so Nielsen's 1 s threshold for an uninterrupted flow of thought does not separate the arms.

## 6. What it means for routing

These are implications for a router's design, not a built or tested router.

| Mode | Implied choice | Basis |
|---|---|---|
| Natural language | Luna | No detectable IC-ALFA gain from Terra (p = 0.14) or Sol (p = 0.46). Luna is cheapest and fastest. |
| Empty buffer | Luna, or Terra if correct suggestions are valued highly | Terra: +5.8 pp exact [4.0, 7.5], +1.81 s (SE 0.22), about 10× the price per token. |
| Partial command | no evidence for a stronger model | Round 1 only, cheap arms, no detectable differences. Not tested with GPT-6. |

- **Sol is dominated.** In both modes it is pricier and slower than Luna, with no detectable accuracy gain on the primary measure. In empty-buffer mode it is less accurate than Terra.
- **Terra is the only real alternative to Luna, and only in empty-buffer mode.** Whether it is worth it depends on v (value of a correct suggestion) and c (cost of a second of waiting). These were never fixed, so no break-even is given.
- **Dollar costs per call and dollar break-evens were not computed from token usage.** Only list prices are quoted.
- **At most a fixed rule per mode.** No per-request router was fitted. The data give it little to work with:
  - few discordant tasks per pair (e.g. 14 vs 24 for Luna vs Terra on IC-ALFA);
  - the one obvious difficulty signal, ALFA's `difficulty` label, is not visible at request time;
  - the oracle gap is partly noise.

  Per-request routing is therefore not supported by this evidence.
- **Free-tier users.** GPT-6 Luna is not free: OpenRouter lists it at $0.10 / $0.50 per 1M tokens, and no `:free` variant was found. The realistic free option is gpt-oss-20b on Groq. Its NL IC-ALFA (62.3%) is in the same range as Luna's (65.0%), but the runs differ in provider, temperature and effort, so this is not a tested comparison.
- **Refusals are a routing cost on security-flavoured histories, and they differ by tier.** Gemini blocked 4 of 198 partial-mode rows. OpenAI refused 1 of 1,065 empty-buffer rows for Terra, but not for Luna or Sol.

## 7. Limitations

- **Data.** The Masaryk users are cybersecurity trainees doing scripted exercises, not developers in their own projects. ALFA's English is cleaner and more complete than what people type at a `^G` prompt. Multi-line suggestions, now a smart-terminal feature, are covered by neither dataset.
- **Missing context.** The harness sends no `cwd_contents`, tool outputs or memory, so accuracy levels are lower bounds for the real tool, and gaps between tiers may differ with full context. History windows reset per session, which corresponds to a shell with no saved history.
- **Pinned prompt.** The prompt is pinned to `roles.rs` at `707c852`. The current prompt is reworded (the same instructions in substance), and the real tool may now end in a `final_answer` tool call.
- **Partial mode** simulates prefixes by cutting after the command name. Real `^G` presses happen when users are stuck.
- **Judge and benchmark (IC-ALFA):**
  - The judge is `gpt-4.1-2025-04-14`, not the paper's retired `gpt-4-0613`, so levels are not comparable with the paper.
  - The judge is from OpenAI and so are all round-2 arms, so self-preference is possible. It was not tested.
  - IC-ALFA is strict and scores against the first reference only. Some benchmark items are noisy, and the judge's false-negative rate was not bounded (the planned check against the second reference was not run).
- **IC-ALFA reset flaw.** The container reset (`git reset --hard; git clean -fd` on a repo rooted at `/`) does not restore git-ignored system directories (`/usr`, `/etc`, `/root`, `/home`, `/var`, `/opt`, …), and containers are reused, so leftover files could change later scores. A rescore of 100 pairs on fresh containers found 0 flips attributable to this (approx. 95% upper bound about 3%). One flip came from a `ping` whose output varies between runs. An upstream issue was drafted (TODO: link once posted).
- **Other icalfa quirks.** Image 5 runs BusyBox `sh` on Alpine, so bash-only syntax fails there for every arm. The command wrapper mangles double quotes and rewrites commands starting with `cd`. icalfa's own task files differ from the Hugging Face test set in 5 rows.
- **Single draws.** Every GPT-6 arm (and Sol in round 1) ran once per row at temperature 1, which adds noise to the paired comparisons and the oracle.
- **Settings not like-for-like.** In round 1, the gpt-oss and Gemini arms ran at low or default effort and T = 0, while Sol ran at default effort and T = 1. Reasoning effort as a choice was never tested.
- **One family.** The round-2 tiers come from releases 6, 6.1 and 6.2 of one vendor. The results describe "the next OpenAI tier", not smart-terminal's current models, and whether the pattern carries over to other families is untested.
- **Offline cost and latency.** Both come from single harness calls on one machine, not from the production tool loop, so real per-request cost and latency may differ by model.
- **Labels.** The hand-built label lists involve judgement calls (9 names are left as non-commands).

## 8. Reproducing

**Environment.**
- `uv sync` (Python ≥ 3.11; `uv.lock` is committed).
- API keys go in `.env`, by name: `GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY` (model arms) and `ICALFA_OPENAI_API_KEY` (IC-ALFA judge). `HF_TOKEN` is optional and only raises Hugging Face rate limits.

**Docker for IC-ALFA.**
- Docker Engine must be runnable without root (user in the `docker` group). Tested with Docker 29.10.1 and `icalfa` 0.3.6.
- The `intercode-bash-*` images are built on first use, which takes a few minutes each.
- Do not run two scoring processes at once: an icalfa error stops and removes every `intercode*` container.
- Remove stopped containers after runs (`docker container prune`).

**Notebook order.**

1. `01_masaryk_eda.ipynb`: downloads the Masaryk data from Zenodo into `data/raw/masaryk` and builds `data/processed/bash_windows.parquet`.
2. `02_empty_prompt.ipynb`: builds `sample_267` / `sample_1000` and runs the empty-buffer arms, the evaluation (`evaluate_empty`) and the interleaved latency runs.
3. `03_partial_prompt.ipynb`: partial mode. It checks its sample against `empty_prompt_gpt20b.jsonl` from notebook 02.
4. `04_natural_language.ipynb`: loads NL2SH-ALFA from Hugging Face and runs the NL arms, IC-ALFA scoring (`run_icalfa`), evaluation (`evaluate_nl`), the oracle and the interleaved latency runs.

**Notes.**
- `data/` is git-ignored. Model outputs live in `data/interim/*.jsonl`, and rerunning a cell whose file is complete makes no API calls.
- Arms at T = 1 will not reproduce row by row.
- **The judge `gpt-4.1-2025-04-14` shuts down on 14 Jan 2027.** After that, existing IC-ALFA scores stand (they are cached per `(task, command)` in `natural_language_icalfa.jsonl`), but new commands cannot be judged identically.

**Code.**

| File | Contents |
|---|---|
| `src/st_router/prompt.py` | `make_prompt`, `run_llm`, provider calls with retry and timing |
| `src/st_router/scoring.py` | labelling, `score`, `build_prefix`, `run_mcnemar`, `clustered_diff`, `evaluate_empty` / `evaluate_partial` / `evaluate_nl`, `run_icalfa` |

## 9. References

- Švábenský, V., Vykopal, J., Seda, P. and Čeleda, P. (2021). Dataset of shell commands used by participants of hands-on cybersecurity training. *Data in Brief* 38. doi:10.1016/j.dib.2021.107398. Data: Zenodo record 6670113.
- Westenfelder, F. et al. (2025). LLM-Supported Natural Language to Bash Translation. NAACL 2025. NL2SH-ALFA dataset (`westenfelder/NL2SH-ALFA` on Hugging Face) and the IC-ALFA evaluation (`icalfa` 0.3.6, built on InterCode).
- Zellinger, M. J. and Thomson, M. (2025). Economic Evaluation of LLMs. arXiv:2507.03834. (§3, §4.3 read.)
- Dekoninck, J., Baader, M. and Vechev, M. (2025). A Unified Approach to Routing and Cascading for LLMs. ICML 2025. arXiv:2410.10347. (§2, §5 read.)
- Hu, Q. J. et al. (2024). RouterBench: A Benchmark for Multi-LLM Routing System. arXiv:2403.12031. (§3 read.)
- Nielsen, J. (1993). Response Times: The 3 Important Limits. Nielsen Norman Group.
- Shihab et al. (2026). Opportunity Is Not Realizability. arXiv:2608.08265. *Abstract only.*
