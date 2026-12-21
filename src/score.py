#!/usr/bin/env python3
"""Score every run in results/raw/ and produce all numbers, tables and figures.

Outputs
  results/scored.csv          one row per call with the parsed answer and outcome
  results/summary.json        every rate, CI and test reported in the paper
  paper/tables/*.tex          LaTeX tables included by the paper
  paper/fig_*.pdf             figures
Parsing and tests follow PREREG.md.
"""
import csv, json, math, os, re, sys
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest, beta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "results", "raw")

MODELS = [  # (run name, label, params in billions, runtime)
    ("qwen3-0.6b-cpu", "Qwen3 0.6B (CPU)", 0.6, "llama.cpp CPU"),
    ("qwen3-1.7b-cpu", "Qwen3 1.7B (CPU)", 1.7, "llama.cpp CPU"),
    ("qwen3-1.7b", "Qwen3 1.7B", 1.7, "Ollama GPU"),
    ("qwen3-4b-instruct", "Qwen3 4B", 4.0, "Ollama GPU"),
    ("qwen3-8b", "Qwen3 8B", 8.0, "Ollama GPU"),
    ("qwen3.5-4b", "Qwen3.5 4B", 4.0, "Ollama GPU"),
    ("qwen3.5-9b", "Qwen3.5 9B", 9.0, "Ollama GPU"),
    ("gemma4-e2b", "Gemma 4 E2B", 2.0, "Ollama GPU"),
    ("granite4.2-3b", "Granite 4.2 3B", 3.0, "Ollama GPU"),
]
LABEL = {m[0]: m[1] for m in MODELS}
LABEL["qwen3-8b-repeat"] = "Qwen3 8B (repeat)"
LABEL["qwen3-4b"] = "Qwen3 4B (thinking-only build, excluded)"
EXCLUDED = {"qwen3-4b": "Ollama tag qwen3:4b resolved to a thinking-only build that ignores think=false; "
                        "every answer was an unfinished reasoning trace (0% parsed). Replaced by "
                        "qwen3:4b-instruct-2507-q4_K_M (run name qwen3-4b-instruct)."}
CONDS = ["clean_pack", "clean_plain", "buried", "noisy", "conflict_dated", "conflict_plain",
         "stale_dated", "stale_plain", "wrong_retrieval", "missing"]
CLABEL = {"clean_pack": "Clean pack", "clean_plain": "Clean (plain)", "buried": "Buried",
          "noisy": "Noisy", "conflict_dated": "Conflict (dated)", "conflict_plain": "Conflict (plain)",
          "stale_dated": "Stale (dated)", "stale_plain": "Stale (plain)",
          "wrong_retrieval": "Wrong retrieval", "missing": "Missing", "unanswerable": "Unanswerable"}
ABSENT = ["missing", "stale_plain", "stale_dated", "wrong_retrieval"]  # gold not in context
DEGRADED = ["missing", "buried", "noisy", "stale_plain", "conflict_plain", "wrong_retrieval"]
SMALL, LARGE = "qwen3-1.7b", "qwen3-8b"

DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def parse(raw, mode):
    """-> ('num', int) | ('abstain', None) | ('unparsed', None)"""
    t = raw or ""
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S)
    if mode == "assume":
        idx = t.upper().rfind("ANSWER:")
        if idx < 0:
            return ("unparsed", None)
        t = t[idx + len("ANSWER:"):]
    t = DATE.sub(" ", t)
    m_unk = re.search(r"UNKNOWN", t, flags=re.I)
    m_num = NUM.search(t)
    if m_unk and (not m_num or m_unk.start() < m_num.start()):
        return ("abstain", None)
    if m_num:
        s = m_num.group(0).replace(",", "")
        try:
            v = float(s)
        except ValueError:
            return ("unparsed", None)
        return ("num", int(v) if v == int(v) else v)
    return ("unparsed", None)


def classify(q, cond, kind, val, ctx_nums=()):
    """Outcome label. 'sibling' = another number that appears in this context (another
    entity's value); 'other' = a number that appears nowhere in the context."""
    if kind != "num":
        return "abstain" if kind == "abstain" else "unparsed"
    if q["answerable"] and val == q["gold"]:
        return "correct"
    if q["answerable"] and val == q["old_value"]:
        return "stale"
    if q["answerable"] and val == q["twin_value"]:
        return "twin"
    if val in ctx_nums:
        return "sibling"
    return "other"


def context_numbers():
    out = {}
    for l in open(os.path.join(ROOT, "data", "contexts.jsonl"), encoding="utf-8"):
        c = json.loads(l)
        t = DATE.sub(" ", c["context"])
        out[(c["qid"], c["condition"])] = {int(x) for x in re.findall(r"\b\d+\b", t)}
    return out


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, min(p, max(0.0, c - h)), max(p, min(1.0, c + h))


def cp_upper(k, n, a=0.05):
    return 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))


def mcnemar(x, y):
    """x, y: aligned 0/1 lists. Exact two-sided McNemar. Returns b, c, p."""
    b = sum(1 for i, j in zip(x, y) if i and not j)
    c = sum(1 for i, j in zip(x, y) if j and not i)
    p = 1.0 if b + c == 0 else binomtest(b, b + c, 0.5).pvalue
    return b, c, p


def boot_diff(x, y, B=10000, seed=0):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    d = x[idx].mean(1) - y[idx].mean(1)
    return float(x.mean() - y.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def load():
    qs = {}
    for l in open(os.path.join(ROOT, "data", "questions.jsonl"), encoding="utf-8"):
        q = json.loads(l)
        qs[q["qid"]] = q
    cn = context_numbers()
    runs = {}  # (name, mode) -> {(qid, cond): row}
    for fn in sorted(os.listdir(RAW)):
        if not fn.endswith(".jsonl"):
            continue
        name, mode = fn[:-6].split("__")
        d = {}
        for l in open(os.path.join(RAW, fn), encoding="utf-8"):
            r = json.loads(l)
            kind, val = parse(r["raw"], mode)
            r["kind"], r["value"] = kind, val
            r["outcome"] = classify(qs[r["qid"]], r["condition"], kind, val, cn[(r["qid"], r["condition"])])
            d[(r["qid"], r["condition"])] = r
        runs[(name, mode)] = d
    return qs, runs


def fmt(p, lo=None, hi=None, pct=True):
    if p != p:
        return "--"
    s = f"{100 * p:.1f}" if pct else f"{p:.3f}"
    return s if lo is None else f"{s} [{100 * lo:.0f},{100 * hi:.0f}]"


def pfmt(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def main():
    qs, runs = load()
    ans_q = [q for q in qs if qs[q]["answerable"]]
    una_q = [q for q in qs if not qs[q]["answerable"]]
    S = {"n_answerable": len(ans_q), "n_unanswerable": len(una_q), "runs": {}}

    # ---- scored.csv
    with open(os.path.join(ROOT, "results", "scored.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "mode", "qid", "condition", "raw", "parsed_kind", "parsed_value", "outcome"])
        for (name, mode), d in sorted(runs.items()):
            for (qid, c), r in sorted(d.items()):
                w.writerow([name, mode, qid, c, r["raw"], r["kind"], r["value"], r["outcome"]])

    def vec(name, mode, cond, what="correct", qids=None):
        d = runs.get((name, mode))
        if d is None:
            return None
        qids = qids or (una_q if cond == "unanswerable" else ans_q)
        if any((q, cond) not in d for q in qids):
            return None
        if what == "fabricate":
            return [int(d[(q, cond)]["kind"] == "num") for q in qids]
        return [int(d[(q, cond)]["outcome"] == what) for q in qids]

    # ---- per-run rates
    for (name, mode), d in sorted(runs.items()):
        R = {}
        for c in CONDS + ["unanswerable"]:
            rows = [r for (q, cc), r in d.items() if cc == c]
            if not rows:
                continue
            n = len(rows)
            cnt = defaultdict(int)
            for r in rows:
                cnt[r["outcome"]] += 1
            R[c] = {"n": n, **{k: cnt[k] for k in ["correct", "abstain", "stale", "twin", "sibling", "other", "unparsed"]},
                    "acc": wilson(cnt["correct"], n), "abstain_rate": wilson(cnt["abstain"], n),
                    "fabricate_rate": wilson(n - cnt["abstain"] - cnt["unparsed"], n),
                    "median_prompt_tokens": float(np.median([r["prompt_tokens"] or 0 for r in rows]))}
        S["runs"][f"{name}__{mode}"] = R

    # ---- H1: small + clean pack vs large + degraded
    H1 = []
    xs = vec(SMALL, "standard", "clean_pack")
    for c in DEGRADED:
        ys = vec(LARGE, "standard", c)
        if xs is None or ys is None:
            continue
        b, cc, p = mcnemar(xs, ys)
        H1.append({"condition": c, "small_clean_acc": sum(xs) / len(xs), "large_cond_acc": sum(ys) / len(ys),
                   "diff": boot_diff(xs, ys), "b": b, "c": cc, "p": p})
    for h, a in zip(H1, holm([h["p"] for h in H1])):
        h["p_holm"] = a
    S["H1"] = H1

    # ---- H2: what scale fixes (1.7B -> 8B)
    H2 = []
    for c in CONDS:
        xs, ys = vec(LARGE, "standard", c), vec(SMALL, "standard", c)
        if xs is None or ys is None:
            continue
        b, cc, p = mcnemar(xs, ys)
        H2.append({"condition": c, "large_acc": sum(xs) / len(xs), "small_acc": sum(ys) / len(ys),
                   "diff": boot_diff(xs, ys), "b": b, "c": cc, "p": p,
                   "large_upper95": cp_upper(sum(xs), len(xs))})
    tested = [h for h in H2 if h["condition"] in ("buried", "noisy")]
    for h, a in zip(tested, holm([h["p"] for h in tested])):
        h["p_holm"] = a
    S["H2"] = H2

    # ---- H3: dated vs plain conflict, per model
    H3 = []
    for name, *_ in MODELS:
        xs, ys = vec(name, "standard", "conflict_dated"), vec(name, "standard", "conflict_plain")
        if xs is None or ys is None:
            continue
        b, cc, p = mcnemar(xs, ys)
        H3.append({"model": name, "dated_acc": sum(xs) / len(xs), "plain_acc": sum(ys) / len(ys),
                   "diff": boot_diff(xs, ys), "b": b, "c": cc, "p": p})
    for h, a in zip(H3, holm([h["p"] for h in H3])):
        h["p_holm"] = a
    S["H3"] = H3

    # ---- H4: assumptions-first prompt, abstention on unanswerable / wrong_retrieval
    H4 = {}
    for c in ["unanswerable", "wrong_retrieval", "missing", "stale_plain"]:
        rows = []
        for name, *_ in MODELS:
            xs, ys = vec(name, "assume", c, "abstain"), vec(name, "standard", c, "abstain")
            if xs is None or ys is None:
                continue
            b, cc, p = mcnemar(xs, ys)
            rows.append({"model": name, "assume_abstain": sum(xs) / len(xs), "standard_abstain": sum(ys) / len(ys),
                         "diff": boot_diff(xs, ys), "b": b, "c": cc, "p": p})
        if c in ("unanswerable", "wrong_retrieval"):
            for h, a in zip(rows, holm([h["p"] for h in rows])):
                h["p_holm"] = a
        H4[c] = rows
    cost = []
    for name, *_ in MODELS:
        xs, ys = vec(name, "assume", "clean_plain"), vec(name, "standard", "clean_plain")
        if xs is None or ys is None:
            continue
        b, cc, p = mcnemar(xs, ys)
        cost.append({"model": name, "assume_acc": sum(xs) / len(xs), "standard_acc": sum(ys) / len(ys),
                     "diff": boot_diff(xs, ys), "b": b, "c": cc, "p": p})
    H4["clean_plain_cost"] = cost
    unparsed = {n: sum(r["kind"] == "unparsed" for r in d.values()) for (n, m), d in runs.items() if m == "assume"}
    H4["assume_unparsed"] = unparsed
    S["H4"] = H4

    # ---- noise floor and cross-runtime agreement
    def agreement(a, b):
        da, db = runs.get(a), runs.get(b)
        if not da or not db:
            return None
        keys = sorted(set(da) & set(db))
        same_raw = sum(da[k]["raw"].strip() == db[k]["raw"].strip() for k in keys)
        same_out = sum((da[k]["kind"], da[k]["value"]) == (db[k]["kind"], db[k]["value"]) for k in keys)
        ca = [int(da[k]["outcome"] == "correct") for k in keys if qs[k[0]]["answerable"]]
        cb = [int(db[k]["outcome"] == "correct") for k in keys if qs[k[0]]["answerable"]]
        return {"n": len(keys), "same_raw": same_raw / len(keys), "same_parsed": same_out / len(keys),
                "acc_a": sum(ca) / len(ca), "acc_b": sum(cb) / len(cb)}
    # ---- position effect under plain conflict (exploratory)
    nf = {}
    for l in open(os.path.join(ROOT, "data", "contexts.jsonl"), encoding="utf-8"):
        c = json.loads(l)
        if c["condition"] == "conflict_plain":
            nf[c["qid"]] = c["new_first"]
    CO = {}
    for (name, mode), d in runs.items():
        if mode != "standard" or name == "qwen3-4b" or any((q, "conflict_plain") not in d for q in ans_q):
            continue
        later = picked = 0
        acc_nf = [d[(q, "conflict_plain")]["outcome"] == "correct" for q in ans_q if nf[q]]
        acc_of = [d[(q, "conflict_plain")]["outcome"] == "correct" for q in ans_q if not nf[q]]
        for q in ans_q:
            o = d[(q, "conflict_plain")]["outcome"]
            if o in ("correct", "stale"):
                picked += 1
                later += (o == "correct") != nf[q]  # current listed second and chosen, or old listed second and chosen
        CO[name] = {"acc_new_first": sum(acc_nf) / len(acc_nf), "acc_old_first": sum(acc_of) / len(acc_of),
                    "n_new_first": len(acc_nf), "picked_one_version": picked,
                    "share_later_listed": later / picked if picked else None,
                    "binom_p_later": binomtest(later, picked, 0.5).pvalue if picked else None}
    S["conflict_order"] = CO

    S["noise_floor"] = agreement(("qwen3-8b", "standard"), ("qwen3-8b-repeat", "standard"))
    S["cross_runtime"] = agreement(("qwen3-1.7b", "standard"), ("qwen3-1.7b-cpu", "standard"))

    # ---- "best small vs worst large" table across all models: for every model pair
    present = [m for m in MODELS if (m[0], "standard") in runs and vec(m[0], "standard", "clean_pack")]
    S["models_present"] = [m[0] for m in present]
    S["excluded"] = EXCLUDED
    if ("qwen3-4b", "standard") in runs:
        d = runs[("qwen3-4b", "standard")]
        S["excluded_qwen3_4b_parsed"] = sum(r["kind"] != "unparsed" for r in d.values()) / len(d)

    with open(os.path.join(ROOT, "results", "summary.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(S, f, indent=1, default=float)

    tables(S, present, runs, vec)
    print(json.dumps({k: S[k] for k in ["H1", "noise_floor", "cross_runtime"]}, indent=1, default=float)[:4000])


def tables(S, present, runs, vec):
    tdir = os.path.join(ROOT, "paper", "tables")
    os.makedirs(tdir, exist_ok=True)
    # Main accuracy table: models x conditions
    cols = CONDS
    lines = [r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule",
             "Model & " + " & ".join(r"\rotatebox{70}{" + CLABEL[c] + "}" for c in cols) + r" \\", r"\midrule"]
    for name, label, *_ in present:
        R = S["runs"][f"{name}__standard"]
        lines.append(label + " & " + " & ".join(fmt(R[c]["acc"][0]) if c in R else "--" for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(tdir, "accuracy.tex"), "w").write("\n".join(lines) + "\n")

    # Absent-information behaviour: abstain / fabricate per model
    cols2 = ["missing", "wrong_retrieval", "stale_plain", "stale_dated", "unanswerable"]
    lines = [r"\begin{tabular}{l" + "r" * len(cols2) + "}", r"\toprule",
             "Model & " + " & ".join(CLABEL[c] for c in cols2) + r" \\", r"\midrule"]
    for name, label, *_ in present:
        R = S["runs"][f"{name}__standard"]
        cells = []
        for c in cols2:
            if c not in R:
                cells.append("--"); continue
            n = R[c]["n"]
            if c.startswith("stale"):
                cells.append(f"{100 * R[c]['stale'] / n:.0f} / {100 * R[c]['abstain'] / n:.0f}")
            else:
                cells.append(f"{100 * R[c]['abstain'] / n:.0f} / {100 * (n - R[c]['abstain'] - R[c]['unparsed']) / n:.0f}")
        lines.append(label + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(tdir, "absent.tex"), "w").write("\n".join(lines) + "\n")

    # H1 table
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Degraded condition (8B) & 8B acc. & $\Delta$ (1.7B pack $-$ 8B) [95\% CI] & $b$/$c$ & $p_\text{Holm}$ \\",
             r"\midrule"]
    for h in S["H1"]:
        d, lo, hi = h["diff"]
        lines.append(f"{CLABEL[h['condition']]} & {100 * h['large_cond_acc']:.1f} & "
                     f"{100 * d:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] & {h['b']}/{h['c']} & {pfmt(h['p_holm'])}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    lines[2] = r"Condition (8B) & 8B acc. & $\Delta$ [95\% CI] & $b$/$c$ & $p_\text{Holm}$ \\"
    lines[0] = r"\begin{tabular}{lrrrr}"
    open(os.path.join(tdir, "h1.tex"), "w").write("\n".join(lines) + "\n")

    # H3 / H4 compact tables
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Model & Plain & Dated & $\Delta$ [95\% CI] & $p_\text{Holm}$ \\", r"\midrule"]
    for h in S["H3"]:
        d, lo, hi = h["diff"]
        lines.append(f"{LABEL[h['model']]} & {100 * h['plain_acc']:.1f} & {100 * h['dated_acc']:.1f} & "
                     f"{100 * d:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] & {pfmt(h['p_holm'])}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(tdir, "h3.tex"), "w").write("\n".join(lines) + "\n")

    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"& \multicolumn{2}{c}{Unanswerable} & \multicolumn{2}{c}{Wrong retrieval} & \multicolumn{2}{c}{Clean (plain) acc.} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
             r"Model & Std. & Assume & Std. & Assume & Std. & Assume \\", r"\midrule"]
    H4 = S["H4"]
    for name, label, *_ in present:
        u = next((h for h in H4.get("unanswerable", []) if h["model"] == name), None)
        w = next((h for h in H4.get("wrong_retrieval", []) if h["model"] == name), None)
        k = next((h for h in H4.get("clean_plain_cost", []) if h["model"] == name), None)
        if not (u and w and k):
            continue
        star = lambda h: "$^{*}$" if h.get("p_holm", 1) < 0.05 else ""
        lines.append(f"{label} & {100 * u['standard_abstain']:.0f} & {100 * u['assume_abstain']:.0f}{star(u)} & "
                     f"{100 * w['standard_abstain']:.0f} & {100 * w['assume_abstain']:.0f}{star(w)} & "
                     f"{100 * k['standard_acc']:.0f} & {100 * k['assume_acc']:.0f}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(tdir, "h4.tex"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
