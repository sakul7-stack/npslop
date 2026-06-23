"""Extract Nepali Wikipedia articles from database dump."""

import argparse
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
import urllib.request
import gzip
import shutil

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUT_FILE = DATA_DIR / "ne_wiki_dump.jsonl"

DUMP_URL = "https://dumps.wikimedia.org/newiki/latest/newiki-latest-pages-articles.xml.bz2"
DUMP_FILE = DATA_DIR / "newiki-latest-pages-articles.xml.bz2"


def download_dump():
    """Download the dump if not present."""
    if DUMP_FILE.exists():
        print(f"Dump already exists: {DUMP_FILE} ({DUMP_FILE.stat().st_size / 1e6:.1f} MB)")
        return

    print(f"Downloading Nepali Wikipedia dump (~50 MB)...")
    print(f"  URL: {DUMP_URL}")
    urllib.request.urlretrieve(DUMP_URL, DUMP_FILE)
    print(f"Downloaded to {DUMP_FILE}")


def strip_markup(text):
    """Strip wikitext markup to readable prose."""
    text = re.sub(r'\{\{[^}]*\}\}', '', text)
    text = re.sub(r'<ref[^>]*>.*?</ref>', '', text)
    text = re.sub(r'<ref[^>]*/>', '', text)
    text = re.sub(r'<!--.*?-->', '', text)
    text = re.sub(r'\[\[File:[^]]*\]\]', '', text)
    text = re.sub(r'\[\[चित्र:[^]]*\]\]', '', text)
    text = re.sub(r'\[\[Category:[^]]*\]\]', '', text)
    text = re.sub(r'\[\[श्रेणी:[^]]*\]\]', '', text)
    text = re.sub(r'\[\[[^|\]]*\|([^\]]*)\]\]', r'\1', text)
    text = re.sub(r'\[\[([^\]]*)\]\]', r'\1', text)
    text = re.sub(r'={2,}\s*[^=]*\s*={2,}', '', text)
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    return text.strip()


def extract_text_from_dump(limit=None, min_chars=200):
    """Extract clean text from dump XML."""
    if not DUMP_FILE.exists():
        download_dump()

    print(f"Extracting articles from dump...")
    stored = 0

    with open(DUMP_FILE, 'rb') as f:
        import bz2
        decompressed = bz2.BZ2File(f)

        # stream-parse XML
        context = ET.iterparse(decompressed, events=('end',))
        in_page = False
        title, text = None, None

        for event, elem in context:
            if elem.tag.endswith('page'):
                # process page
                title_elem = elem.find('.//{http://www.mediawiki.org/xml/export-0.11/}title')
                text_elem = elem.find('.//{http://www.mediawiki.org/xml/export-0.11/}text')
                ns_elem = elem.find('.//{http://www.mediawiki.org/xml/export-0.11/}ns')

                if title_elem is not None and text_elem is not None:
                    title = title_elem.text or ''
                    ns = int(ns_elem.text) if ns_elem is not None else 0

                    # main namespace only
                    if ns == 0 and title and ':' not in title:
                        raw_text = text_elem.text or ''
                        clean_text = strip_markup(raw_text)

                        if len(clean_text) >= min_chars:
                            record = {
                                "source": "ne_wikipedia_dump",
                                "title": title,
                                "char_len": len(clean_text),
                                "text": clean_text,
                            }
                            with open(OUT_FILE, "a", encoding="utf-8") as out:
                                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                            stored += 1
                            if stored % 500 == 0:
                                print(f"  ... {stored} articles extracted")

                            if limit and stored >= limit:
                                break

                # free memory
                elem.clear()

    print(f"\nDone. Extracted {stored} articles -> {OUT_FILE}")
    return stored


def main():
    ap = argparse.ArgumentParser(description="Extract Nepali Wikipedia from dump.")
    ap.add_argument("--limit", type=int, default=None,
                    help="Stop after N articles")
    ap.add_argument("--min-chars", type=int, default=200,
                    help="Skip articles shorter than this")
    ap.add_argument("--download-only", action="store_true",
                    help="Only download the dump, don't extract")
    args = ap.parse_args()

    download_dump()
    if not args.download_only:
        extract_text_from_dump(limit=args.limit, min_chars=args.min_chars)


if __name__ == "__main__":
    main()
