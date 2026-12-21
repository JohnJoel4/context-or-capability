# Publishing steps (for Joe)

Order: your final read, then Zenodo DOI, then (optional) a workshop. No endorsement is needed for any of these.

## 1. Final review (you)
- Read `paper_context_or_capability.pdf`. Every number comes from `results/summary.json`, which `src/score.py` builds from the raw outputs in `results/raw/`.
- Check that the "Reproducibility and AI-use statement" (end of the paper) says what you want.
- The repo is public, and you are its only collaborator.

## 2. Zenodo DOI (about 10 minutes, free)
Recommended, same as your first paper: the GitHub integration, which archives the repo and mints a DOI.
1. Sign in at https://zenodo.org with GitHub.
2. Zenodo, then GitHub settings: flip the switch on `JohnJoel4/context-or-capability`. Do this BEFORE creating the release.
3. On GitHub, create a release: tag `v1.0.0`, title "Preprint v1.0.0". Zenodo reads `.zenodo.json` for the metadata.
4. Separately upload the paper PDF as a Publication / Preprint (Zenodo, then New upload): title, author "Mota, John Joel", license CC BY 4.0, description = the abstract. Link it to the software record ("is supplemented by").
5. Send me the DOIs and I'll add them to README.md, CITATION.cff and the paper.
Publishing on Zenodo is permanent: files can't be deleted later, only new versions added.

## 3. Workshop submission (optional, double-blind)
Use `paper_context_or_capability_anonymous.pdf` (built from `paper/main_anon.tex`).
- Insights from Negative Results in NLP @ NAACL 2027, direct submission deadline Feb 5, 2027. Check the CFP for the current page limits. The main text here is about 6 pages, so it fits a long-paper limit of 8. A 4-page short version would need cuts: drop the related-work detail, Figure 8 and the CPU discussion.
- In an anonymous submission, the named GitHub link must not appear. Link an anonymised copy (e.g. anonymous.4open.science) or write "code will be released".
- Check each venue's preprint policy. Posting on Zenodo before submission is usually allowed, but confirm on the CFP.

## 4. arXiv (later, optional)
First-time authors need an endorsement. Skipped by your choice.

Acceptance at any venue is not guaranteed.
