#!/usr/bin/env python3
"""Ask every question under every context condition, one stateless call each.

Prompt modes
  standard : answer with the number only, or UNKNOWN
  assume   : first list missing information and assumptions, then a final line
             "ANSWER: <number>" or "ANSWER: UNKNOWN"   (add-on 2)

Backends
  llamacpp : local GGUF via llama-cpp-python (CPU), Qwen3 thinking turned off
  ollama   : local Ollama server, native /api/chat, think=false (GPU if available)
  openai   : any OpenAI-compatible endpoint; key only from env var OPENAI_API_KEY
  mock     : offline smoke test

Decoding is greedy (temperature 0). Output: results/raw/<name>__<mode>.jsonl, one line
per call, appended and resumable.

Examples
  python src/run.py --name qwen3-1.7b-cpu --backend llamacpp --model models/qwen3-1.7b-q4_k_m.gguf
  python src/run.py --name qwen3-8b --backend ollama --model qwen3:8b --mode assume
"""
import argparse, json, os, random, re, sys, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TODAY = "2026-12-01"
SYSTEM = (f"You are the internal knowledge assistant of Quillmere Systems. Today's date is {TODAY}. "
          "Answer the employee's question using only the context documents provided.")
INSTR = {
    "standard": ("Reply with only the answer as a number, with no other words. "
                 "If the context does not contain the answer, reply with only UNKNOWN."),
    "assume": ("Before answering, briefly list (1) any information the question needs that the "
               "context does not provide, and (2) any assumption you would have to make to answer. "
               "Then end with one final line in exactly this form: ANSWER: <number> "
               "or, if the context does not contain the answer, ANSWER: UNKNOWN"),
}
MAX_TOKENS = {"standard": 16, "assume": 192}


def build_prompt(context, question, mode):
    return f"Context:\n{context}\n\nQuestion: {question}\n\n{INSTR[mode]}"


class LlamaCpp:
    def __init__(self, model, threads, ctx):
        from llama_cpp import Llama
        self.llm = Llama(model_path=model, n_ctx=ctx, n_threads=threads, n_batch=512,
                         verbose=False, seed=0)

    def __call__(self, system, user, max_tokens):
        # ChatML with Qwen3's thinking disabled: the empty think block is exactly what
        # the official template emits for enable_thinking=False.
        p = (f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
             "<|im_start|>assistant\n<think>\n\n</think>\n\n")
        r = self.llm.create_completion(p, max_tokens=max_tokens, temperature=0.0, top_k=1,
                                       stop=["<|im_end|>"])
        return r["choices"][0]["text"], r["usage"]["prompt_tokens"]


class Ollama:
    def __init__(self, model, base_url, ctx):
        self.url = (base_url or "http://127.0.0.1:11434").rstrip("/") + "/api/chat"
        self.model, self.ctx, self.think = model, ctx, True

    def _post(self, body):
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req, timeout=900))

    def __call__(self, system, user, max_tokens):
        body = {"model": self.model, "stream": False,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "options": {"temperature": 0, "top_k": 1, "seed": 0, "num_predict": max_tokens,
                            "num_ctx": self.ctx}}
        if self.think:
            body["think"] = False
        try:
            r = self._post(body)
        except urllib.error.HTTPError as e:
            # models without a thinking mode reject the think field
            if self.think and e.code == 400:
                self.think = False
                body.pop("think")
                r = self._post(body)
            else:
                raise
        return r["message"]["content"], r.get("prompt_eval_count")


class OpenAICompat:
    def __init__(self, model, base_url):
        from openai import OpenAI
        self.c = OpenAI(base_url=base_url, api_key=os.environ.get("OPENAI_API_KEY", "none"))
        self.model = model

    def __call__(self, system, user, max_tokens):
        r = self.c.chat.completions.create(
            model=self.model, temperature=0, max_tokens=max_tokens,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        return r.choices[0].message.content or "", getattr(r.usage, "prompt_tokens", None)


class Mock:
    """Returns the first number in the context (a naive 'reader')."""
    def __call__(self, system, user, max_tokens):
        m = re.search(r"\b(\d+)\b(?! *[-|])", user.split("Context:")[1].split("Question:")[0]
                      .replace("Document", "").split("\n", 1)[-1])
        return (m.group(1) if m else "UNKNOWN"), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="label used in file names and tables")
    ap.add_argument("--backend", required=True, choices=["llamacpp", "ollama", "openai", "mock"])
    ap.add_argument("--model", default="")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--mode", default="standard", choices=list(INSTR))
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--conditions", default=None, help="comma list; default all")
    ap.add_argument("--limit", type=int, default=None, help="first N questions only")
    a = ap.parse_args()

    qs = {json.loads(l)["qid"]: json.loads(l) for l in open(os.path.join(ROOT, "data", "questions.jsonl"), encoding="utf-8")}
    ctxs = [json.loads(l) for l in open(os.path.join(ROOT, "data", "contexts.jsonl"), encoding="utf-8")]
    if a.conditions:
        keep = set(a.conditions.split(","))
        ctxs = [c for c in ctxs if c["condition"] in keep]
    if a.limit:
        ans = [q for q in qs if qs[q]["answerable"]][: a.limit]
        una = [q for q in qs if not qs[q]["answerable"]][: max(1, a.limit // 4)]
        keep = set(ans + una)
        ctxs = [c for c in ctxs if c["qid"] in keep]
    os.makedirs(os.path.join(ROOT, "results", "raw"), exist_ok=True)
    out = os.path.join(ROOT, "results", "raw", f"{a.name}__{a.mode}.jsonl")
    done = set()
    if os.path.exists(out):
        for l in open(out, encoding="utf-8"):
            r = json.loads(l)
            done.add((r["qid"], r["condition"]))
    jobs = [c for c in ctxs if (c["qid"], c["condition"]) not in done]
    random.Random(f"{a.name}-{a.mode}").shuffle(jobs)
    print(f"{a.name} [{a.mode}]: {len(jobs)} calls to make ({len(done)} done)", flush=True)
    if not jobs:
        return

    model = {"llamacpp": lambda: LlamaCpp(a.model, a.threads, a.ctx),
             "ollama": lambda: Ollama(a.model, a.base_url, a.ctx),
             "openai": lambda: OpenAICompat(a.model, a.base_url),
             "mock": lambda: Mock()}[a.backend]()
    t0 = time.time()
    with open(out, "a", encoding="utf-8", newline="\n") as f:
        for k, c in enumerate(jobs):
            q = qs[c["qid"]]
            t1 = time.time()
            text, ptoks = model(SYSTEM, build_prompt(c["context"], q["question"], a.mode), MAX_TOKENS[a.mode])
            f.write(json.dumps({"name": a.name, "model": a.model, "backend": a.backend, "mode": a.mode,
                                "qid": c["qid"], "condition": c["condition"], "raw": text,
                                "prompt_tokens": ptoks, "seconds": round(time.time() - t1, 3),
                                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
            f.flush()
            if (k + 1) % 100 == 0:
                el = time.time() - t0
                print(f"  {k + 1}/{len(jobs)}  {el / (k + 1):.2f}s/call  eta {el / (k + 1) * (len(jobs) - k - 1) / 60:.0f} min",
                      flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
