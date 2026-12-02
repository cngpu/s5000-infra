"""Warm up hidden runtime JIT shapes (DeepGEMM / MATE / Triton) on MTT S5000.

Run once after launching an OpenAI-compatible vLLM-MUSA server before routing live traffic
to eliminate the 18s-84s unlogged first-prefill JIT compilation cliff.
"""
import argparse, time
import urllib.request, json

def send_req(base_url: str, model: str, n_words: int, max_tokens: int = 8):
    prompt = ("GPU inference memory bandwidth tensor core interconnect " * (n_words // 7 + 1))
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        resp.read()
    return time.perf_counter() - t0

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--model", required=True)
    args = p.parse_args()
    for words in [64, 256, 512, 1024, 2048, 4096]:
        dt = send_req(args.url, args.model, words)
        print(f"Warmup words={words:4d} done in {dt:.2f}s")

if __name__ == "__main__":
    main()
