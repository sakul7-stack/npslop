"""Generate AI Nepali text in parallel with per-key rate limiting."""

import argparse
import json
import os
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
HUMAN_FILE = DATA_DIR / "ne_wiki_pre2020.jsonl"
OUT_FILE = DATA_DIR / "ai_generated.jsonl"
MIN_VALID_CHARS = 100

SYSTEM_PROMPT = """
तपाईं एक नेपाली भाषाको लेखक हुनुहुन्छ। तल दिइएको विषयमा एउटा जानकारीमूलक लेख लेख्नुहोस्।
लेख स्वाभाविक, धाराप्रवाह र मौलिक हुनुपर्छ। कृपया कम्तीमा २०० शब्द लेख्नुहोस्।
""".strip()

PROMPT_TEMPLATE = "विषय: {title}\n\nकृपया यस विषयमा एउटा विस्तृत लेख लेख्नुहोस्。"


def load_providers():
    try:
        from api_keys import PROVIDERS
        return PROVIDERS
    except ImportError:
        pass
    try:
        from scraping.api_keys import PROVIDERS
        return PROVIDERS
    except ImportError:
        pass

    env_defaults = {
        "groq": ("https://api.groq.com/openai/v1", "openai",
                 ["openai/gpt-oss-20b", "meta-llama/llama-4-scout-17b-16e-instruct"]),
        "nara": ("https://router.naraya.ai/v1", "openai", ["mistral-large"]),
        "openmodel": ("https://api.openmodel.ai/v1", "openai", ["deepseek-v4-flash"]),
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


# per-key rate limiter
class KeyRateLimiter:
    def __init__(self, base_delay=0.5):
        self.base_delay = base_delay
        self._last_call = 0.0
        self._backoff = 0.0
        self._lock = threading.Lock()

    def wait(self):
        with self._lock:
            delay = self.base_delay + self._backoff
            elapsed = time.time() - self._last_call
            if elapsed < delay:
                time.sleep(delay - elapsed)
            self._last_call = time.time()

    def report_429(self):
        with self._lock:
            self._backoff = min(self._backoff + 1.0, 15.0)
            self._last_call = 0.0

    def report_success(self):
        with self._lock:
            self._backoff = max(self._backoff - 0.5, 0.0)


# build key groups
def build_key_groups(providers):
    groups = []
    for name, cfg in providers.items():
        for key in cfg["keys"]:
            groups.append({
                "provider": name,
                "base_url": cfg["base_url"].rstrip("/"),
                "style": cfg.get("style", "openai"),
                "key": key,
                "models": cfg["models"],
                "fingerprint": key[-12:],
            })
    return groups


# thread-safe write
_write_lock = threading.Lock()


def write_record(record):
    with _write_lock:
        with OUT_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


# worker thread
def worker(key_group, article_queue, results_counter, temperature, stop_event):
    limiter = KeyRateLimiter(base_delay=0.5)
    tag = f"{key_group['provider']}/...{key_group['fingerprint']}"

    while not stop_event.is_set():
        try:
            article = article_queue.pop(0)
        except IndexError:
            break

        prompt = PROMPT_TEMPLATE.format(title=article["title"])
        text = None
        used_model = None

        for model in key_group["models"]:
            cfg = {
                "provider": key_group["provider"],
                "base_url": key_group["base_url"],
                "style": key_group["style"],
                "key": key_group["key"],
                "model": model,
            }
            for attempt in range(3):
                try:
                    limiter.wait()
                    text = call_chat(cfg, prompt, temperature=temperature)
                    if text:
                        used_model = model
                        limiter.report_success()
                        break
                except requests.exceptions.HTTPError as e:
                    status = e.response.status_code if e.response is not None else 0
                    if status == 429:
                        limiter.report_429()
                        print(f"  429 {tag}/{model} (attempt {attempt+1})", flush=True)
                        time.sleep(1.0 * (attempt + 1))
                        continue
                    msg = f"HTTP {status}" if status else str(e)[:80]
                    print(f"  ! {tag}/{model} failed: {msg}", flush=True)
                    break
                except Exception as e:
                    msg = str(e)[:80]
                    print(f"  ! {tag}/{model} failed: {msg}", flush=True)
                    break
            if text:
                break

        if text:
            record = {
                "source": f"ai_{key_group['provider']}",
                "provider": key_group["provider"],
                "source_pageid": article["pageid"],
                "source_title": article["title"],
                "model": used_model,
                "temperature": temperature,
                "char_len": len(text),
                "text": text,
                "prompt": prompt,
            }
            write_record(record)
            with results_counter["lock"]:
                results_counter["count"] += 1
                n = results_counter["count"]
            print(f"[{n}] {tag}/{used_model}  {article['title']}  "
                  f"({len(text)} chars)", flush=True)
        else:
            print(f"  !! All failed for '{article['title']}' via {tag}", flush=True)


def probe(key_groups):
    print(f"Probing {len(key_groups)} API key groups...\n")
    ok = 0
    for grp in key_groups:
        tag = f"{grp['provider']:12} ...{grp['fingerprint']}"
        cfg = {k: grp[k] for k in ("provider", "base_url", "style", "key")}
        cfg["model"] = grp["models"][0]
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
    print(f"\n{ok}/{len(key_groups)} key groups working.")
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
                    if "source_pageid" in rec and len(rec.get("text", "")) >= MIN_VALID_CHARS:
                        seen.add(rec["source_pageid"])
    return seen


def main():
    ap = argparse.ArgumentParser(description="Regenerate AI Nepali text with parallel providers.")
    ap.add_argument("--limit", type=int, default=0,
                    help="max articles to generate (default: all remaining)")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--providers", default=None,
                    help="comma-separated subset, e.g. groq,openmodel")
    ap.add_argument("--probe", action="store_true",
                    help="test each provider/key and exit")
    args = ap.parse_args()

    providers = load_providers()
    if "bluesminds" in providers:
        del providers["bluesminds"]
        print("Excluded bluesminds (broken provider)")

    key_groups = build_key_groups(providers)
    if not key_groups:
        raise RuntimeError("Empty provider pool.")

    if args.providers:
        only = set(args.providers.split(","))
        key_groups = [g for g in key_groups if g["provider"] in only]

    if args.probe:
        probe(key_groups)
        return

    articles = load_human_articles()
    done = load_done_pageids()
    todo = [a for a in articles if a.get("pageid") not in done]
    print(f"{len(articles)} human articles, {len(done)} already generated, "
          f"{len(todo)} to do. API key groups: {len(key_groups)}")

    if args.limit:
        todo = todo[:args.limit]

    if not todo:
        print("Nothing to generate.")
        return

    # Shared article queue
    article_queue = list(todo)

    results_counter = {"count": 0, "lock": threading.Lock()}
    stop_event = threading.Event()

    print(f"\nStarting generation with {len(key_groups)} parallel workers...")
    print(f"Per-key base delay: 0.5s between calls")
    start = time.time()

    with ThreadPoolExecutor(max_workers=len(key_groups)) as executor:
        futures = []
        for grp in key_groups:
            futures.append(executor.submit(
                worker, grp, article_queue, results_counter,
                args.temperature, stop_event
            ))
        for f in as_completed(futures):
            f.result()

    elapsed = time.time() - start
    stored = results_counter["count"]
    print(f"\nDone. Generated {stored} new samples in {elapsed:.1f}s "
          f"({stored/elapsed:.1f} art/min) -> {OUT_FILE}")


if __name__ == "__main__":
    main()
