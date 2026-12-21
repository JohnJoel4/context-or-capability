# Context or Capability? Does Better Context Beat a Bigger Model?

Code, data and every raw model output for the paper
**"Context or Capability? Does Better Context Beat a Bigger Model?"** by John Joel Mota.

- Preprint on Zenodo: [doi.org/10.5281/zenodo.25470207](https://doi.org/10.5281/zenodo.25470207)
- Paper: [`paper_context_or_capability.pdf`](paper_context_or_capability.pdf)
  (anonymous review build: [`paper_context_or_capability_anonymous.pdf`](paper_context_or_capability_anonymous.pdf))
- Analysis plan, written and committed before the full runs: [`PREREG.md`](PREREG.md)

## The question

When a language model gets an organisation's own facts wrong, is the model too weak, or was it
given bad context? We hold each question fixed and vary **only the context**, then compare model
sizes. The knowledge base belongs to an invented company ("Quillmere Systems"), so no model can
know any answer from pre-training. Every answer is one integer and is scored exactly.

| Condition | What the model gets |
|---|---|
| Clean pack | only the current document, structured with source and effective date |
| Clean (plain) | only the current document |
| Buried | the document at position 26 of 51 (about 1.9k tokens) |
| Noisy | the document plus 5 near-duplicates about sibling entities, plus 2 unrelated |
| Conflict (plain / dated) | old and current versions, without or with source and date tags |
| Stale (plain / dated) | only the superseded version |
| Wrong retrieval | only the look-alike entity's document (e.g. *Pro* instead of *Lite*) |
| Missing | 8 unrelated documents |
| Unanswerable | 50 questions about entities that do not exist |

## Main results

![Headline](paper/figures/fig1_headline.png)

- **With the right fact in hand, size barely matters.** Every GPU model scored 97.5 to 100% with the clean pack, including Qwen3 1.7B.
- **H1, supported for 4 of 6 conditions.** Qwen3 1.7B with the clean pack (97.5%) beat Qwen3 8B under missing, stale and wrong-retrieval context (0%) and undated conflicts (47.5%), all Holm p < 0.001. It did not beat 8B under buried (100%) or noisy (98.5%) context.
- **H2, supported.** From 1.7B to 8B, scale added +38 points on buried and +19 on noisy context, and nothing when the fact was absent (0/200 at every size).
- **H3, supported.** Source and date tags raised conflict accuracy for all 9 model runs, from 47.5% to 99% for Qwen3 8B but only from 45% to 52.5% for Qwen3 1.7B.
- **H4, not supported.** Asking models to list missing information first (7 models) raised refusals on wrong retrieval for Qwen3 1.7B (55.5% to 78.5%) and Gemma 4 E2B (69.5% to 77.5%), but lowered them for Qwen3 8B (97.5% to 88%), which stated an assumption and answered with it. It did not raise abstention on unanswerable questions for any model, and it cost nothing on clean context.
- **No model ever flagged a stale document as outdated.** Every GPU model returned the old value in 97.5 to 100% of answers, even with the 2021 to 2023 date shown.
- **Without dates, most models favour the version listed last** (8 of 9 runs, 62 to 92%; Qwen3.5 4B shows no preference; exploratory).
- **Noise floor:** a repeated Qwen3 8B run reproduced 99.8% of answers exactly.

![All models and contexts](paper/figures/fig2_heatmap.png)

| | |
|---|---|
| ![Scaling](paper/figures/fig3_scaling.png) | ![Dated memory](paper/figures/fig5_dated_memory.png) |
| ![Errors](paper/figures/fig4_errors.png) | ![Conflict order](paper/figures/fig7_conflict_order.png) |

![Assumptions-first prompt](paper/figures/fig6_assume_prompt.png)

Every number above is produced by `src/score.py` from `results/raw/` and is stored in
`results/summary.json`.

## Models

All Q4_K_M, greedy decoding, thinking off, 4096-token context.

| Model | Runtime |
|---|---|
| Qwen3 1.7B, 4B (instruct-2507), 8B | Ollama 0.40.25, RTX 5070 Laptop GPU (8 GB) |
| Qwen3.5 4B, 9B; Gemma 4 E2B; Granite 4.2 3B | same |
| Qwen3 0.6B, 1.7B (cross-check) | llama.cpp (llama-cpp-python 0.3.38), 4-core CPU |

The `qwen3:4b` tag on the test machine turned out to be a thinking-only build that ignored
`think=false`. Its unusable outputs are kept in `results/raw/qwen3-4b__standard.jsonl` and it
was replaced by `qwen3:4b-instruct-2507` (see the paper's appendix).

## Reproduce

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/build_kb.py                            # regenerates data/ (seed 20261220)

# GPU models through a local Ollama server (Windows PowerShell)
powershell -ExecutionPolicy Bypass -File scripts\run_gpu.ps1

# CPU cross-check with llama.cpp (Linux/macOS)
bash scripts/run_cpu.sh

python src/score.py        # results/summary.json, results/scored.csv, paper/tables/*.tex
python src/figures.py      # paper/figures/*.pdf|png
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Runs are resumable, so finished calls are skipped. Any OpenAI-compatible endpoint also works
(`--backend openai --base-url ...`). The key is read only from the `OPENAI_API_KEY`
environment variable and is never stored.

## Layout

```
data/       kb.json (the knowledge base), questions.jsonl, contexts.jsonl (one fixed context per question x condition)
src/        build_kb.py, run.py, score.py, figures.py
results/    raw/ (one JSON line per model call), summary.json, scored.csv, model details
paper/      LaTeX source (ACL style), tables, figures
scripts/    run_gpu.ps1, run_cpu.sh, fetch_models.py
```

## Citation

```bibtex
@misc{mota2026context,
  author    = {Mota, John Joel},
  title     = {Context or Capability? Does Better Context Beat a Bigger Model?},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25470207},
  url       = {https://doi.org/10.5281/zenodo.25470207}
}
```

See also [`CITATION.cff`](CITATION.cff). Code: MIT license. Paper: CC BY 4.0.
