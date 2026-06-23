"""Generate AI Nepali text via LLM APIs (round-robin across keys/models)."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests

# cp1252 can't encode Devanagari
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
HUMAN_FILE = DATA_DIR / "ne_wiki_pre2020.jsonl"
OUT_FILE = DATA_DIR / "ai_generated.jsonl"

SYSTEM_PROMPT = """
तपाईं एक नेपाली भाषाको लेखक हुनुहुन्छ। तल दिइएको विषयमा एउटा जानकारीमूलक लेख लेख्नुहोस्।
लेख स्वाभाविक, धाराप्रवाह र मौलिक हुनुपर्छ। कृपया कम्तीमा २०० शब्द लेख्नुहोस्।
""".strip()

PROMPT_TEMPLATE = "विषय: {title}\n\nकृपया यस विषयमा एउटा विस्तृत लेख लेख्नुहोस्।"


# load providers from api_keys.py or env vars
def load_providers():
    try:
        from api_keys import PROVIDERS  # when run as a script from scraping/
        return PROVIDERS
    except ImportError:
        pass
    try:
        from scraping.api_keys import PROVIDERS  # when imported as a module
        return PROVIDERS
    except ImportError:
        pass

    # fallback: env vars
    env_defaults = {
        "groq": ("https://api.groq.com/openai/v1", "openai",
                 ["openai/gpt-oss-20b", "meta-llama/llama-4-scout-17b-16e-instruct"]),
        "nara": ("https://router.naraya.ai/v1", "openai", ["mistral-large"]),
        "openmodel": ("https://api.openmodel.ai/v1", "openai", ["deepseek-v4-flash"]),
        "bluesminds": ("https://api.bluesminds.com/v1", "openai", ["gpt-4o-mini"]),
        "agentrouter": ("https://agentrouter.org/v1", "openai",
                        ["claude-opus-4-20250514"]),
    }
    providers = {}
    for name, (base, style, models) in env_defaults.items():
        key = os.environ.get(f"{name.upper()}_API_KEY")
        if key:
            providers[name] = {"base_url": base, "style": style,
                               "models": models, "keys": [key]}
    if not providers:
        raise RuntimeError(
            "No API keys found. Create scraping/api_keys.py or set *_API_KEY env vars."
        )
    return providers


def build_pool(providers, only=None):
    """Flatten providers into round-robin call list."""
    pool = []
    for name, cfg in providers.items():
        if only and name not in only:
            continue
        for key in cfg["keys"]:
            for model in cfg["models"]:
                pool.append({
                    "provider": name,
                    "base_url": cfg["base_url"].rstrip("/"),
                    "style": cfg.get("style", "openai"),
                    "key": key,
                    "model": model,
                })
    return pool


# chat API caller
def call_chat(cfg, prompt, temperature=0.9, max_tokens=1024, timeout=120):
    if cfg["style"] == "anthropic":
        resp = requests.post(
            cfg["base_url"] + "/messages",
            headers={
                "x-api-key": cfg["key"],
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": cfg["model"],
                "system": SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        return "".join(b.get("text", "") for b in data.get("content", [])).strip()

    # openai style
    resp = requests.post(
        cfg["base_url"] + "/chat/completions",
        headers={
            "Authorization": f"Bearer {cfg['key']}",
            "Content-Type": "application/json",
        },
        json={
            "model": cfg["model"],
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


# probe all tuples
def probe(pool):
    print(f"Probing {len(pool)} provider/key/model tuples...\n")
    ok = 0
    for cfg in pool:
        tag = f"{cfg['provider']:12} {cfg['model']:42} key=...{cfg['key'][-6:]}"
        try:
            out = call_chat(cfg, "नमस्ते भन्नुहोस्।", max_tokens=16, timeout=30)
            status = "OK  " + out.replace("\n", " ")[:40]
            ok += 1
        except Exception as e:
            msg = str(e)
            if hasattr(e, "response") and e.response is not None:
                msg = f"HTTP {e.response.status_code}: {e.response.text[:120]}"
            status = "FAIL " + msg[:120]
        print(f"  [{status[:4].strip():4}] {tag}  -> {status}")
    print(f"\n{ok}/{len(pool)} tuples working.")
    return ok


def load_human_articles():
    articles = []
    with open(HUMAN_FILE, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                articles.append(json.loads(line))
    return articles


def load_done_pageids():
    seen = set()
    if OUT_FILE.exists():
        with OUT_FILE.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    if "source_pageid" in rec:
                        seen.add(rec["source_pageid"])
    return seen


def main():
    ap = argparse.ArgumentParser(description="Generate AI Nepali text via many LLM APIs.")
    ap.add_argument("--limit", type=int, default=5000,
                    help="max NEW samples to generate (default 5000)")
    ap.add_argument("--delay", type=float, default=0.5,
                    help="seconds between successful calls")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--providers", default=None,
                    help="comma-separated subset, e.g. groq,bluesminds")
    ap.add_argument("--probe", action="store_true",
                    help="test each provider/key/model and exit")
    args = ap.parse_args()

    only = set(args.providers.split(",")) if args.providers else None
    pool = build_pool(load_providers(), only=only)
    if not pool:
        raise RuntimeError("Empty provider pool (check --providers / api_keys.py).")

    if args.probe:
        probe(pool)
        return

    articles = load_human_articles()
    done = load_done_pageids()
    todo = [a for a in articles if a.get("pageid") not in done]
    print(f"{len(articles)} human articles, {len(done)} already generated, "
          f"{len(todo)} to do. Pool size {len(pool)}.")

    out = OUT_FILE.open("a", encoding="utf-8")
    stored = 0
    pi = 0  # round-robin pointer into the pool
    try:
        for art in todo:
            if stored >= args.limit:
                break
            prompt = PROMPT_TEMPLATE.format(title=art["title"])

            text, used = None, None
            # Try up to len(pool) different tuples before giving up on this article.
            for _ in range(len(pool)):
                cfg = pool[pi % len(pool)]
                pi += 1
                try:
                    text = call_chat(cfg, prompt, temperature=args.temperature)
                    if text:
                        used = cfg
                        break
                except Exception as e:
                    msg = str(e)
                    if hasattr(e, "response") and e.response is not None:
                        msg = f"HTTP {e.response.status_code}"
                    print(f"  ! {cfg['provider']}/{cfg['model']} failed: {msg}")
                    continue

            if not text:
                print(f"  !! all providers failed for '{art['title']}'; skipping")
                continue

            record = {
                "source": f"ai_{used['provider']}",
                "provider": used["provider"],
                "source_pageid": art["pageid"],
                "source_title": art["title"],
                "model": used["model"],
                "temperature": args.temperature,
                "char_len": len(text),
                "text": text,
                "prompt": prompt,
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            stored += 1
            print(f"[{stored}] {used['provider']}/{used['model']}  "
                  f"{art['title']}  ({len(text)} chars)")
            time.sleep(args.delay)
    finally:
        out.close()
        print(f"\nDone. Generated {stored} new samples -> {OUT_FILE}")


if __name__ == "__main__":
    main()
