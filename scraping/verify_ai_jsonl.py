"""Verify ai_generated.jsonl: schema issues, broken records, duplicates."""

import json
from collections import Counter
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
AI_FILE = DATA_DIR / "ai_generated.jsonl"
HUMAN_FILE = DATA_DIR / "ne_wiki_pre2020.jsonl"

MIN_VALID_CHARS = 100


def load_jsonl(path):
    recs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                recs.append(json.loads(line))
    return recs


def main():
    ai = load_jsonl(AI_FILE)
    humans = load_jsonl(HUMAN_FILE)
    human_ids = {a["pageid"] for a in humans}

    print(f"{'='*60}")
    print(f"AI Generated JSONL Verification")
    print(f"{'='*60}")
    print(f"Total records in ai_generated.jsonl: {len(ai)}")
    print(f"Total human articles: {len(humans)}")
    print()

    # schema
    print("--- Schema Issues ---")
    required_fields = {"source", "source_pageid", "source_title", "model",
                       "temperature", "char_len", "text", "prompt"}
    optional_but_good = {"provider"}
    field_counts = Counter()
    for r in ai:
        for k in r:
            field_counts[k] += 1

    for field in required_fields:
        if field_counts.get(field, 0) < len(ai):
            print(f"  MISSING field '{field}': only {field_counts.get(field, 0)}/{len(ai)} records")
    for field in optional_but_good:
        if field_counts.get(field, 0) < len(ai):
            print(f"  MISSING field '{field}': only {field_counts.get(field, 0)}/{len(ai)} records (should be all)")

    # unexpected fields
    known = required_fields | optional_but_good
    for field, count in field_counts.most_common():
        if field not in known:
            print(f"  UNEXPECTED field '{field}': in {count} records")

    # provider distribution
    print()
    print("--- Provider Distribution ---")
    prov = Counter(r.get("provider", "MISSING") for r in ai)
    for p, c in prov.most_common():
        print(f"  {p:20s}: {c:5d}")
    src = Counter(r.get("source", "MISSING") for r in ai)
    print("  By source field:")
    for p, c in src.most_common():
        print(f"    {p:20s}: {c:5d}")

    # broken / garbage records
    print()
    print("--- Broken Records ---")
    source_breakdown = Counter()
    broken_pageids = set()
    for r in ai:
        text = r.get("text", "")
        is_broken = False
        if len(text) < MIN_VALID_CHARS:
            is_broken = True
        if r.get("provider") == "bluesminds" or r.get("source") == "ai_bluesminds":
            is_broken = True
        if is_broken:
            tag = f"{r.get('provider', 'MISSING')}/{r.get('source', 'MISSING')}"
            source_breakdown[tag] += 1
            broken_pageids.add(r.get("source_pageid"))

    print(f"  Records with text < {MIN_VALID_CHARS} chars or bluesminds: {sum(source_breakdown.values())}")
    for tag, cnt in source_breakdown.most_common():
        print(f"    {tag}: {cnt}")
    print(f"  Unique broken pageids: {len(broken_pageids)}")

    # duplicates
    print()
    print("--- Duplicates ---")
    id_records = {}
    for r in ai:
        pid = r.get("source_pageid")
        if pid is not None:
            id_records.setdefault(pid, []).append(r)
    dup_count = sum(1 for v in id_records.values() if len(v) > 1)
    print(f"  Pageids with multiple records: {dup_count}")
    if dup_count:
        # worst offenders
        by_dup = sorted(id_records.items(), key=lambda x: -len(x[1]))[:5]
        for pid, recs in by_dup:
            print(f"    PID {pid}: {len(recs)} records")
            for r in recs:
                status = "OK" if len(r.get("text", "")) >= MIN_VALID_CHARS else "BROKEN"
                print(f"      [{status}] {r.get('provider', 'MISSING')} / {r.get('model')} / {len(r.get('text',''))} chars")

    # coverage
    done_ids = set()
    for r in ai:
        pid = r.get("source_pageid")
        if pid is not None and len(r.get("text", "")) >= MIN_VALID_CHARS \
                and r.get("provider") != "bluesminds" \
                and r.get("source") != "ai_bluesminds":
            done_ids.add(pid)

    print()
    print("--- Coverage ---")
    print(f"  Human articles: {len(humans)}")
    print(f"  Valid AI generations (unique pageids, non-bluesminds, text>={MIN_VALID_CHARS}): {len(done_ids)}")
    print(f"  Bluesminds/broken pageids to regenerate: {len(broken_pageids)}")
    print(f"  Not yet generated at all: {len(human_ids - done_ids - broken_pageids)}")
    print(f"  TOTAL still needed: {len(human_ids - done_ids)}")

    # recommended actions
    print()
    print("--- Recommended Actions ---")
    if "bluesminds" in prov:
        print("  1. Remove all bluesminds records (provider not working)")
    if field_counts.get("provider", 0) < len(ai):
        n = len(ai) - field_counts.get("provider", 0)
        print(f"  2. Fix {n} records missing 'provider' field")
    if dup_count > 0:
        print(f"  3. Deduplicate {dup_count} pageids with multiple records")
    still = len(human_ids - done_ids)
    if still > 0:
        print(f"  4. Generate {still} missing article(s) using working providers")
    print()


if __name__ == "__main__":
    main()
