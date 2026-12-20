#!/usr/bin/env python3
"""Download the Qwen3 GGUF weights used in the paper into ./models/.

The files are the Q4_K_M GGUF builds of Qwen3 0.6B and 1.7B (the CPU cross-check models). They are fetched from
Docker Hub's `ai/qwen3` model namespace (an OCI registry that serves plain GGUF blobs);
the same quantisations are on Hugging Face (Qwen/Qwen3-*-GGUF, unsloth/Qwen3-*-GGUF).
The sha256 of every file used in the paper is recorded in results/models.json.
"""
import hashlib, json, os, sys, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAGS = {"qwen3-0.6b": "0.6b-q4_K_M", "qwen3-1.7b": "1.7b-q4_K_M"}
REPO = "ai/qwen3"


def token():
    u = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{REPO}:pull"
    return json.load(urllib.request.urlopen(u))["token"]


def get(url, tok, accept=None):
    h = {"Authorization": "Bearer " + tok}
    if accept:
        h["Accept"] = accept
    return urllib.request.urlopen(urllib.request.Request(url, headers=h))


def gguf_digest(tag, tok):
    acc = ("application/vnd.oci.image.manifest.v1+json,"
           "application/vnd.docker.distribution.manifest.v2+json,"
           "application/vnd.oci.image.index.v1+json")
    m = json.load(get(f"https://registry-1.docker.io/v2/{REPO}/manifests/{tag}", tok, acc))
    for layer in m.get("layers", []):
        path = layer.get("annotations", {}).get("org.cncf.model.filepath", "")
        if "gguf" in layer.get("mediaType", "") or path.lower().endswith(".gguf"):
            return layer["digest"].split(":", 1)[1], layer["size"]
    raise RuntimeError(f"no gguf layer in {tag}: {m}")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main(names):
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    tok = token()
    for name in names or TAGS:
        out = os.path.join(ROOT, "models", name + "-q4_k_m.gguf")
        digest, size = gguf_digest(TAGS[name], tok)
        if os.path.exists(out) and sha256(out) == digest:
            print("ok (cached)", name); continue
        print(f"downloading {name} ({size/1e9:.2f} GB)", flush=True)
        with get(f"https://registry-1.docker.io/v2/{REPO}/blobs/sha256:{digest}", tok) as r, open(out, "wb") as f:
            while (b := r.read(1 << 22)):
                f.write(b)
        print(name, "sha256", digest, "OK" if sha256(out) == digest else "MISMATCH", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
