"""Download FOMC policy statements from federalreserve.gov into data/fomc_statements.csv"""
import re
import time
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE = "https://www.federalreserve.gov"
CALENDAR = BASE + "/monetarypolicy/fomccalendars.htm"            # 2021 onwards
HISTORICAL = BASE + "/monetarypolicy/fomchistorical{year}.htm"   # older years
HEADERS = {"User-Agent": "cb-tone-tracker student research project"}
LINK_RE = re.compile(r"monetary/?(\d{8})a\.htm$")
RAW_DIR = Path("data/raw/fomc")          # one text file per statement (cache)
OUT = Path("data/fomc_statements.csv")

session = requests.Session()
session.headers.update(HEADERS)


def get_soup(url, tries=5):
    """Download a page, retrying if the connection drops."""
    for attempt in range(1, tries + 1):
        try:
            r = session.get(url, timeout=30)
            r.raise_for_status()
            return BeautifulSoup(r.content, "html.parser")
        except requests.RequestException as e:
            if attempt == tries:
                raise
            wait = 5 * attempt
            print(f"  retry {attempt}/{tries - 1} in {wait}s ({type(e).__name__})")
            time.sleep(wait)


def find_statement_links(page_url):
    links = {}
    for a in get_soup(page_url).find_all("a", href=True):
        m = LINK_RE.search(a["href"])
        if m:
            links[m.group(1)] = urljoin(page_url, a["href"])
    return links


def extract_text(url):
    soup = get_soup(url)
    box = soup.find("div", id="article") or soup.find("div", id="leftText") or soup.body
    return box.get_text(" ", strip=True)


def main(start_year=2015):
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Collect links
    links = find_statement_links(CALENDAR)
    for year in range(start_year, 2021):
        try:
            links.update(find_statement_links(HISTORICAL.format(year=year)))
        except requests.RequestException as e:
            print(f"Could not read {year} page: {e}")
        time.sleep(1)
    print(f"Found {len(links)} statement links")

    # 2. Download each statement (skip ones already saved)
    failed = []
    for date, url in sorted(links.items()):
        if int(date[:4]) < start_year:
            continue
        path = RAW_DIR / f"{date}.txt"
        if path.exists():
            continue
        try:
            text = extract_text(url)
        except requests.RequestException as e:
            print(f"FAILED {date}: {type(e).__name__}")
            failed.append(date)
            continue
        path.write_text(url + "\n" + text, encoding="utf-8")
        print(date, len(text.split()), "words")
        time.sleep(5)

    # 3. Combine all saved files into one CSV
    rows = []
    for path in sorted(RAW_DIR.glob("*.txt")):
        url, text = path.read_text(encoding="utf-8").split("\n", 1)
        if "federal funds rate" in text.lower():
            rows.append({"date": pd.to_datetime(path.stem), "url": url, "text": text})
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False, encoding="utf-8")
    print(f"Saved {len(df)} statements to {OUT}")
    if failed:
        print(f"{len(failed)} failed: {failed} -> just run the script again")


if __name__ == "__main__":
    main()