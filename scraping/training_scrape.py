import requests
from bs4 import BeautifulSoup, NavigableString
import random
import time
import json
from tqdm import tqdm

HEADERS = {
    "User-Agent": "NepaliSlopDetector/1.0 kushal-kc"
}

OUTPUT_FILE = "scrapes/nepali_paragraphs.jsonl"
TARGET_COUNT = 20

paragraphs = []
session = requests.Session()


def get_random_page_title():
    url = "https://ne.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "format": "json",
        "list": "random",
        "rnnamespace": 0,
        "rnlimit": 1
    }
    r = session.get(url, params=params, headers=HEADERS).json()
    return r["query"]["random"][0]["title"]


def get_pre2022_revision_id(title):
    url = "https://ne.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "format": "json",
        "prop": "revisions",
        "titles": title,
        "rvlimit": 1,
        "rvdir": "older",
        "rvstart": "2022-01-01T00:00:00Z",
        "rvprop": "ids|timestamp"
    }
    r = session.get(url, params=params, headers=HEADERS).json()
    pages = r["query"]["pages"]
    page = next(iter(pages.values()))

    if "revisions" in page:
        return page["revisions"][0]["revid"]
    return None


def extract_paragraphs(html):
    soup = BeautifulSoup(html, "html.parser")
    content = soup.find("div", class_="mw-parser-output")
    if not content:
        return []

    paras = []

    for p in content.find_all("p"):

        text = "".join(
            str(c) for c in p.contents
            if isinstance(c, (NavigableString, str))
        ).strip()

        if len(text) > 50:
            paras.append(text)

    return paras


print("Starting scrape (pre-2022 Nepali Wikipedia)...")

pbar = tqdm(total=TARGET_COUNT)


while len(paragraphs) < TARGET_COUNT:
    try:
        title = get_random_page_title()
        revid = get_pre2022_revision_id(title)

        if not revid:
            time.sleep(1)
            continue

        page_url = f"https://ne.wikipedia.org/w/index.php?oldid={revid}"
        r = session.get(page_url, headers=HEADERS)

        if r.status_code != 200:
            time.sleep(2)
            continue

        page_paras = extract_paragraphs(r.text)
        if len(page_paras) >= 2:
            chosen = random.sample(page_paras, 2)
            remaining = TARGET_COUNT - len(paragraphs)
            paragraphs.extend(chosen[:remaining])
            pbar.update(len(chosen[:remaining]))
            if len(paragraphs) % 5 == 0:
                with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
                    for p in paragraphs:
                        f.write(
                            json.dumps(
                                {"human_text": p},
                                ensure_ascii=False
                            ) + "\n"
                        )

    except Exception as e:
        time.sleep(3)
        continue

    time.sleep(1.5)

pbar.close()

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for p in paragraphs:
        f.write(
            json.dumps(
                {"human_text": p},
                ensure_ascii=False
            ) + "\n"
        )

print(f"Saved {len(paragraphs)} pre-2022 Nepali paragraphs to {OUTPUT_FILE}")