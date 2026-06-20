"""
Scrape pre-2020 Nepali Wikipedia article text for the human-text corpus of a
Nepali AI-text detector.

Why pre-2020: text written before ~2020 predates the wide availability of LLMs,
so revisions saved before the cutoff are a reliable source of *human-written*
Nepali prose to use as ground-truth negatives in an AI-text detector.

What it does, for each article in ne.wikipedia.org main namespace:
  1. find the newest revision saved STRICTLY BEFORE the cutoff (default 2020-01-01)
  2. render that exact old revision to HTML and strip it to clean plain text
  3. store one JSON object per line in data/ne_wiki_pre2020.jsonl

The run is resumable: already-scraped page ids are skipped on restart.
"""

import argparse
import json
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

API = "https://ne.wikipedia.org/w/api.php"
HEADERS = {
    "User-Agent": "nepali-text-detector-corpus/0.1 (research; contact: you@example.com)"
}

# Default storage lives in <repo>/data next to the scraping/ folder.
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUT_FILE = DATA_DIR / "ne_wiki_pre2020.jsonl"
SEEN_FILE = DATA_DIR / "seen_pageids.txt"


def make_session():
    s = requests.Session()
    s.headers.update(HEADERS)
    return s


def api_get(session, params, retries=4):
    """GET the MediaWiki API as JSON with simple backoff on errors."""
    params = {**params, "format": "json", "formatversion": "2"}
    for attempt in range(retries):
        try:
            r = session.get(API, params=params, timeout=30)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as e:
            wait = 2 ** attempt
            print(f"  ! request failed ({e}); retry in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"API failed after {retries} retries: {params}")


def iter_all_pages(session, namespace=0, batch=500):
    """Yield (pageid, title) for every page in the namespace, paging via apcontinue."""
    apcontinue = None
    while True:
        params = {
            "action": "query",
            "list": "allpages",
            "apnamespace": namespace,
            "aplimit": batch,
        }
        if apcontinue:
            params["apcontinue"] = apcontinue
        data = api_get(session, params)
        for p in data.get("query", {}).get("allpages", []):
            yield p["pageid"], p["title"]
        cont = data.get("continue")
        if not cont:
            return
        apcontinue = cont["apcontinue"]


def revision_before(session, pageid, cutoff):
    """
    Return (revid, timestamp) of the newest revision strictly before `cutoff`,
    or None if the page had no revision before the cutoff.
    cutoff is an ISO-8601 string like '2020-01-01T00:00:00Z'.
    """
    data = api_get(
        session,
        {
            "action": "query",
            "prop": "revisions",
            "pageids": pageid,
            "rvlimit": 1,
            "rvdir": "older",      # walk newest -> oldest
            "rvstart": cutoff,     # ...starting just before the cutoff
            "rvprop": "ids|timestamp",
        },
    )
    pages = data.get("query", {}).get("pages", [])
    if not pages:
        return None
    revs = pages[0].get("revisions", [])
    if not revs:
        return None
    rev = revs[0]
    return rev["revid"], rev["timestamp"]


def revision_text(session, revid):
    """Render a specific old revision to HTML and strip it to clean plain text."""
    data = api_get(
        session,
        {
            "action": "parse",
            "oldid": revid,
            "prop": "text",
            "disablelimitreport": 1,
            "disableeditsection": 1,
        },
    )
    html = data.get("parse", {}).get("text", "")
    if not html:
        return ""
    return html_to_text(html)


def html_to_text(html):
    """Extract readable prose from rendered Wikipedia HTML."""
    soup = BeautifulSoup(html, "html.parser")

    # Drop non-prose furniture: tables, infoboxes, references, nav boxes, etc.
    drop_selectors = [
        "table", "style", "sup.reference", "ol.references",
        ".mw-editsection", ".reference", ".navbox", ".infobox",
        ".mbox-small", ".noprint", ".metadata",
    ]
    for sel in drop_selectors:
        for el in soup.select(sel):
            el.decompose()

    # Keep only paragraph and list-item text from the article body.
    chunks = [el.get_text(" ", strip=True) for el in soup.select("p, li")]
    text = "\n".join(c for c in chunks if c)

    # Strip leftover citation markers like [१] / [12] and collapse whitespace.
    text = re.sub(r"\[[\d०-९]+\]", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_seen():
    if SEEN_FILE.exists():
        return set(SEEN_FILE.read_text(encoding="utf-8").split())
    return set()


def scrape(limit=None, cutoff="2020-01-01T00:00:00Z", min_chars=200, delay=0.3):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    session = make_session()
    seen = load_seen()

    stored = 0
    out = OUT_FILE.open("a", encoding="utf-8")
    seen_fh = SEEN_FILE.open("a", encoding="utf-8")
    try:
        for pageid, title in iter_all_pages(session):
            if str(pageid) in seen:
                continue
            seen.add(str(pageid))
            seen_fh.write(f"{pageid}\n")
            seen_fh.flush()

            rev = revision_before(session, pageid, cutoff)
            time.sleep(delay)
            if rev is None:
                continue  # page created after the cutoff -> not human-pre-2020
            revid, ts = rev

            text = revision_text(session, revid)
            time.sleep(delay)
            if len(text) < min_chars:
                continue  # too short to be a useful sample

            record = {
                "source": "ne.wikipedia",
                "pageid": pageid,
                "title": title,
                "revid": revid,
                "rev_timestamp": ts,
                "cutoff": cutoff,
                "char_len": len(text),
                "text": text,
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            stored += 1
            print(f"[{stored}] {title}  ({len(text)} chars, rev {revid} @ {ts})")

            if limit and stored >= limit:
                break
    finally:
        out.close()
        seen_fh.close()

    print(f"\nDone. Stored {stored} new articles -> {OUT_FILE}")


def main():
    ap = argparse.ArgumentParser(description="Scrape pre-2020 Nepali Wikipedia text.")
    ap.add_argument("--limit", type=int, default=None,
                    help="stop after storing this many new articles (default: all)")
    ap.add_argument("--cutoff", default="2020-01-01T00:00:00Z",
                    help="ISO timestamp; keep newest revision strictly before this")
    ap.add_argument("--min-chars", type=int, default=200,
                    help="skip articles shorter than this many characters")
    ap.add_argument("--delay", type=float, default=0.3,
                    help="seconds to sleep between API calls (be polite)")
    args = ap.parse_args()
    scrape(limit=args.limit, cutoff=args.cutoff,
           min_chars=args.min_chars, delay=args.delay)


if __name__ == "__main__":
    main()
