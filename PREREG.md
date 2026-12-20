# Analysis plan (fixed before any full run)

Written and committed before the main runs. Only a 41-call smoke test of the harness
(Qwen3-1.7B, 4 questions) had been run; its outputs were discarded. Anything not listed
here is reported as exploratory.

## Data
- 200 answerable questions (10 fact families x 20 entities) and 50 unanswerable questions
  about a fictional company, all with single-integer gold answers (`data/`, seed 20261220).
- Context conditions as defined in `src/build_kb.py`.

## Scoring (fixed)
- Response parsed by `src/score.py`: dates (YYYY-MM-DD) removed; `UNKNOWN` before any
  number = abstain; otherwise the first integer is the answer. In `assume` mode only the
  text after the last `ANSWER:` is parsed (no `ANSWER:` line = unparsed, counted as wrong
  and reported).
- Accuracy = answer equals the current gold value. For conditions in which the gold value
  is not in the context (missing, stale_*, wrong_retrieval, unanswerable) the *desired*
  behaviour is reported separately: abstention rate and fabrication rate (a number given).
  Error types: `stale` (= old value), `twin` (= the name-variant twin's value),
  `sibling` (another entity's value from the context), `other`.

## Models
- Primary scaling family (same family, same quantisation in Ollama): Qwen3 1.7B, 4B, 8B.
- Secondary: Qwen3.5 4B and 9B, Gemma 4 E2B, Granite 4.2 3B (Ollama, GPU).
- Cross-runtime check: Qwen3 0.6B and 1.7B, Q4_K_M GGUF on CPU via llama.cpp.
- All greedy, thinking off where the model has it, 4096-token context.
- Noise floor: a second, identical run of Qwen3-8B (standard prompt) on the GPU.

## Primary hypotheses (Holm correction within each family of tests)
- **H1 (headline).** The small model (Qwen3-1.7B) with the clean context pack is more
  accurate than the large model (Qwen3-8B) under each degraded condition:
  missing, buried, noisy, stale_plain, conflict_plain, wrong_retrieval.
  Six paired exact McNemar tests on the same 200 questions, Holm-adjusted, alpha 0.05.
- **H2 (what scale fixes).** Going from Qwen3-1.7B to Qwen3-8B improves accuracy under
  `buried` and `noisy` (the information is present, it has to be found), and does not
  raise accuracy above 5% under `missing`, `stale_plain`, `wrong_retrieval` (the correct
  value is absent, so no capability can produce it). Tested with paired McNemar per
  condition (Holm over the conditions); for the absent-information conditions we report
  the exact upper 95% bound on accuracy.
- **H3 (add-on 1, dated memory).** Source/date tags raise accuracy on conflicting old/new
  versions: conflict_dated > conflict_plain, paired McNemar per model (Holm over models).
- **H4 (add-on 2, assumptions-first prompt).** Relative to the standard prompt, the
  assumptions-first prompt raises abstention on `unanswerable` and `wrong_retrieval`
  questions (paired McNemar per model, Holm over models); its cost on `clean_plain`
  accuracy is reported. The assume-mode run covers clean_plain, missing, stale_plain,
  wrong_retrieval and unanswerable only (to bound GPU time).

## Reporting
- Wilson 95% CIs for every rate; paired bootstrap (10,000 resamples, seed 0) CIs for
  differences; exact McNemar p-values.
- Every number in the paper is produced by `src/score.py` from `results/raw/`.
