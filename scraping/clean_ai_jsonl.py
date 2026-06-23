"""Clean ai_generated.jsonl: remove bluesminds, junk, duplicates."""

import json
import shutil
from collections import defaultdict
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
AI_FILE = DATA_DIR / "ai_generated.jsonl"
BACKUP_FILE = DATA_DIR / "ai_generated.jsonl.bak"
MIN_VALID_CHARS = 100


def load_jsonl(path):
    recs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                recs.append(json.loads(line))
    return recs


def best_record(records):
    """Best record by score (provider, length)."""
    scored = []
    for r in records:
        score = 0
        if r.get("provider") and r.get("provider") not in ("bluesminds",):
            score += 100
        if r.get("source") and "bluesminds" not in r.get("source", ""):
            score += 50
        text_len = len(r.get("text", ""))
        if text_len >= MIN_VALID_CHARS:
            score += text_len
        scored.append((score, text_len, r))
    scored.sort(key=lambda x: (-x[0], -x[1]))
    return scored[0][2]


def main():
    print("Loading ai_generated.jsonl...")
    recs = load_jsonl(AI_FILE)
    print(f"  Total records: {len(recs)}")

    # backup
    print(f"Backing up to {BACKUP_FILE}...")
    shutil.copy2(AI_FILE, BACKUP_FILE)

    # fix missing provider field
    fixed = 0
    for r in recs:
        if "provider" not in r:
            src = r.get("source", "")
            if src.startswith("ai_"):
                r["provider"] = src[3:]
                fixed += 1
    print(f"  Fixed {fixed} records missing 'provider' field")

    # remove bluesminds and junk
    before = len(recs)
    recs = [
        r for r in recs
        if r.get("provider") != "bluesminds"
        and "bluesminds" not in r.get("source", "")
        and len(r.get("text", "")) >= MIN_VALID_CHARS
    ]
    removed_broken = before - len(recs)
    print(f"  Removed {removed_broken} bluesminds/junk records")

    # deduplicate
    by_pageid = defaultdict(list)
    for r in recs:
        pid = r.get("source_pageid")
        if pid is not None:
            by_pageid[pid].append(r)

    before_dedup = len(recs)
    deduped = []
    for pid, records in by_pageid.items():
        deduped.append(best_record(records))
    after_dedup = len(deduped)

    # keep orphans
    orphans = [r for r in recs if r.get("source_pageid") is None]
    all_clean = deduped + orphans

    print(f"  Deduplicated: {before_dedup} -> {after_dedup} unique pageids"
          f" ({before_dedup - after_dedup} removed)")
    print(f"  Orphan records (no pageid): {len(orphans)}")

    # sort by pageid
    all_clean.sort(key=lambda r: r.get("source_pageid", 0) or 0)

    # Write
    print(f"\nWriting cleaned file ({len(all_clean)} records)...")
    with open(AI_FILE, "w", encoding="utf-8") as f:
        for r in all_clean:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Done. Cleaned file has {len(all_clean)} records.")

    # Print summary
    from collections import Counter
    prov = Counter(r.get("provider", "MISSING") for r in all_clean)
    print(f"Provider distribution after cleaning:")
    for p, c in prov.most_common():
        print(f"  {p}: {c}")
    print(f"Total unique pageids: {len(all_clean)}")


if __name__ == "__main__":
    main()
