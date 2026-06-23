"""Scrape Nepali Wikipedia articles for human-text corpus."""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

# cp1252 can't encode Devanagari
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

API = "https://ne.wikipedia.org/w/api.php"
HEADERS = {
    "User-Agent": "nepali-text-detector-corpus/0.2 (research; contact: you@example.com)"
}

# paths
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUT_FILE = DATA_DIR / "ne_wiki_pre2020.jsonl"
SEEN_FILE = DATA_DIR / "seen_pageids.txt"


def make_session():
    s = requests.Session()
    s.headers.update(HEADERS)
    return s


def api_get(session, params, retries=4):
    """GET MediaWiki API as JSON with backoff."""
    params = {**params, "format": "json", "formatversion": "2"}
    for attempt in range(retries):
        try:
            r = session.get(API, params=params, timeout=60)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as e:
            wait = 2 ** attempt
            print(f"  ! request failed ({e}); retry in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"API failed after {retries} retries: {params}")


def html_to_text(html):
    """Extract readable prose from Wikipedia HTML."""
    soup = BeautifulSoup(html, "html.parser")

    # Drop tables, refs, navboxes, infoboxes
    drop_selectors = [
        "table", "style", "sup.reference", "ol.references",
        ".mw-editsection", ".reference", ".navbox", ".infobox",
        ".mbox-small", ".noprint", ".metadata",
    ]
    for sel in drop_selectors:
        for el in soup.select(sel):
            el.decompose()

    # Keep paragraphs and list items
    chunks = [el.get_text(" ", strip=True) for el in soup.select("p, li")]
    text = "\n".join(c for c in chunks if c)

    # Strip citation markers, collapse whitespace
    text = re.sub(r"\[[\d०-९]+\]", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def iter_allpages(session, namespace=0, batch=500):
    """Yield (pageid, title) for every page in namespace via list API (500/call)."""
    cont_params = {}
    while True:
        params = {
            "action": "query",
            "list": "allpages",
            "apnamespace": namespace,
            "aplimit": batch,
        }
        params.update(cont_params)
        data = api_get(session, params)
        for p in data.get("query", {}).get("allpages", []):
            yield p["pageid"], p["title"]
        cont = data.get("continue")
        if not cont:
            return
        cont_params = cont


def fetch_meta_batch(session, pageids):
    """Fetch title + latest revid/timestamp for up to 50 pageids."""
    params = {
        "action": "query",
        "pageids": "|".join(str(p) for p in pageids),
        "prop": "revisions",
        "rvprop": "ids|timestamp",
    }
    data = api_get(session, params)
    meta = {}
    for p in data.get("query", {}).get("pages", []):
        revs = p.get("revisions", [])
        if not revs:
            continue
        meta[p["pageid"]] = {
            "title": p.get("title", ""),
            "revid": revs[0].get("revid"),
            "timestamp": revs[0].get("timestamp", ""),
        }
    return meta


def fetch_old_revision(session, pageid, cutoff):
    """Fetch latest revision strictly before cutoff."""
    params = {
        "action": "query",
        "pageids": str(pageid),
        "prop": "revisions",
        "rvprop": "ids|timestamp",
        "rvlimit": 1,
        "rvdir": "older",
        "rvstart": cutoff,
    }
    data = api_get(session, params)
    pages = data.get("query", {}).get("pages", [])
    if not pages:
        return None
    revs = pages[0].get("revisions", [])
    if not revs:
        return None
    return {"revid": revs[0]["revid"], "timestamp": revs[0]["timestamp"]}


def parse_text(session, oldid):
    """Render revision to HTML then strip to clean prose."""
    data = api_get(
        session,
        {
            "action": "parse",
            "oldid": oldid,
            "prop": "text",
            "disablelimitreport": 1,
            "disableeditsection": 1,
        },
    )
    html = data.get("parse", {}).get("text", "")
    return html_to_text(html) if html else ""


def load_seen():
    if SEEN_FILE.exists():
        return set(SEEN_FILE.read_text(encoding="utf-8").split())
    return set()


def scrape(limit=5000, cutoff="2030-01-01T00:00:00Z", min_chars=200, delay=0.2):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    session = make_session()
    seen = load_seen()
    print(f"Resuming with {len(seen)} page ids already seen. Target: {limit} new records.")

    stored = 0
    out = OUT_FILE.open("a", encoding="utf-8")
    seen_fh = SEEN_FILE.open("a", encoding="utf-8")

    def process_batch(pageids):
        """Fetch metadata + render text for a batch of unseen pageids."""
        nonlocal stored
        meta = fetch_meta_batch(session, pageids)
        for pageid in pageids:
            m = meta.get(pageid)
            if not m:
                continue  # no revision / deleted
            ts = m["timestamp"]
            revid = m["revid"]

            # If too recent, find the latest pre-cutoff revision
            if ts and ts >= cutoff:
                old = fetch_old_revision(session, pageid, cutoff)
                if not old:
                    continue  # page did not exist before cutoff
                revid = old["revid"]
                ts = old["timestamp"]

            text = parse_text(session, revid)
            time.sleep(delay)
            if len(text) < min_chars:
                continue  # too short to be a useful sample

            record = {
                "source": "ne.wikipedia",
                "pageid": pageid,
                "title": m["title"],
                "revid": revid,
                "rev_timestamp": ts,
                "cutoff": cutoff,
                "char_len": len(text),
                "text": text,
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            stored += 1
            print(f"[{stored}] {m['title']}  ({len(text)} chars, rev {m['revid']} @ {ts})")
            if limit and stored >= limit:
                return

    try:
        batch_ids = []
        # Phase 1: walk page titles, collect unseen ids
        for pageid, title in iter_allpages(session):
            if str(pageid) in seen:
                continue
            seen.add(str(pageid))
            seen_fh.write(f"{pageid}\n")
            batch_ids.append(pageid)

            # Phase 2: render batch of unseen ids
            if len(batch_ids) >= 20:
                seen_fh.flush()
                process_batch(batch_ids)
                batch_ids = []
                if limit and stored >= limit:
                    return

        if batch_ids:
            seen_fh.flush()
            process_batch(batch_ids)
    finally:
        out.close()
        seen_fh.close()
        print(f"\nDone. Stored {stored} new articles -> {OUT_FILE}")


def main():
    ap = argparse.ArgumentParser(description="Scrape pre-2030 Nepali Wikipedia text.")
    ap.add_argument("--limit", type=int, default=5000,
                    help="stop after storing this many NEW articles (default 5000)")
    ap.add_argument("--cutoff", default="2030-01-01T00:00:00Z",
                    help="ISO timestamp; keep current revision strictly before this")
    ap.add_argument("--min-chars", type=int, default=200,
                    help="skip articles shorter than this many characters")
    ap.add_argument("--delay", type=float, default=0.2,
                    help="seconds to sleep between batches (be polite)")
    args = ap.parse_args()
    scrape(limit=args.limit, cutoff=args.cutoff,
           min_chars=args.min_chars, delay=args.delay)


if __name__ == "__main__":
    main()
