# st-router: when is a stronger LLM worth it for shell-command suggestions?

**Short answer: rarely.** For natural-language requests, the more expensive GPT-6 tiers show no detectable gain over the cheapest one, GPT-6 Luna, which is also the fastest. When the prompt is empty, the middle tier, GPT-6.1 Terra, predicts the exact next command more often than Luna (+5.8 pp, 95% CI [4.0, 7.5]). That gain costs about 1.8 s more latency and about 10× the price per token, so whether it is worth it depends on how much a user values a correct suggestion against waiting. The top tier tested, GPT-6.2 Sol, is slower and pricier than Luna and shows no detectable accuracy gain in either mode, so there is no case for it here. The data support at most a fixed rule per input mode, not routing each request separately.

**Setup.** This is an offline Python harness that replicates the prompt of [smart-terminal](https://github.com/sdi2200246/smart-terminal), a Rust CLI that suggests shell commands (prompt pinned to `roles.rs` at commit `707c852`). It covers smart-terminal's three input modes:

- **Empty buffer** and **partial command:** Masaryk shell histories from cybersecurity trainees.
- **Natural language (NL):** the NL2SH-ALFA test set, 300 tasks.

The models compared are GPT-6 Luna, GPT-6.1 Terra and GPT-6.2 Sol. The primary measure is exact match in empty-buffer mode and IC-ALFA (an execution-based check with an LLM judge) in NL mode.

| Mode | Accuracy: Luna / Terra / Sol | Latency vs Luna, s (SE): Terra / Sol | Implied choice |
|---|---|---|---|
| Empty buffer (exact, n = 1,026) | 10.8% / 16.6% / 12.2% | +1.81 (0.22) / +0.64 (0.23) | Luna, or Terra if correct suggestions are valued highly |
| Natural language (IC-ALFA, n = 300) | 65.0% / 68.3% / 67.0% | +3.74 (0.36) / +0.51 (0.11) | Luna (Terra vs Luna p = 0.14, Sol vs Luna p = 0.46) |
| Partial command | not tested with GPT-6 | — | no evidence for a stronger model (older, cheaper models only) |

- **Sol is dominated.** It is pricier and slower than Luna with no detectable gain on the primary measure, and in empty-buffer mode it is less accurate than Terra.
- **Only interleaved latency is valid.** Arms were called in shuffled order within one session, on 40 tasks per mode. Separate runs on different days were off by seconds.
- **No per-request router was fitted.** The data support at most a fixed rule per mode.
- **Free tier:** GPT-6 Luna is not free. The realistic free option is gpt-oss-20b on Groq, whose NL IC-ALFA (62.3%) is in the same range as Luna's, but this is not a tested comparison.

**Main limitations**
- The data are cybersecurity trainees (Masaryk) and clean benchmark English (ALFA), not real users.
- The harness sends no `cwd_contents`, tool outputs or memory, so accuracy levels are lower bounds.
- An OpenAI judge scores OpenAI arms in NL mode, so self-preference is possible (not tested).
- Every GPT-6 arm ran once per row at temperature 1.
- All arms are from one model family, so transfer to other families is untested.

**Reproducing**
1. `uv sync`.
2. Put API keys in `.env`: `GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY`, `ICALFA_OPENAI_API_KEY`.
3. Install Docker, runnable without root, for IC-ALFA. The judge `gpt-4.1-2025-04-14` shuts down on 14 Jan 2027.
4. Run `notebooks/01`–`04` in order.

Everything else (data, settings, per-mode tables, earlier rounds, full limitations, references) is in [docs/details.md](docs/details.md).
