"""Find UK theses on intelligence that are not in the library (OpenAlex).

Writes monitor_theses.csv, which the Add to Zotero screen lists as "Thesis".
Run by .github/workflows/theses_search.yml. Needs OPENALEX_API_KEY (free).
"""
import os
import re
import sys
import time
from datetime import datetime, timezone
from urllib.parse import urlparse

import pandas as pd
import requests

SINCE = "2023-10-01"            # where the EThOS download stops
OUTPUT = "monitor_theses.csv"
LIBRARY = "all_items.csv"
CONTACT = "brief@intelarchive.io"
API = "https://api.openalex.org/works"

# A thesis must have one of these in its title or abstract. Add or remove as you like.
TERMS = [
    "intelligence service", "intelligence services", "intelligence agency", "intelligence agencies",
    "secret intelligence", "military intelligence", "signals intelligence", "human intelligence sources",
    "intelligence analysis", "intelligence community", "intelligence cooperation", "intelligence sharing",
    "intelligence oversight", "intelligence history", "intelligence studies", "national security intelligence",
    "espionage", "counterintelligence", "counter-intelligence", "codebreaking", "code-breaking",
    "Bletchley Park", "GCHQ", "MI5", "MI6", "covert action", "Special Operations Executive",
    "Central Intelligence Agency", "KGB",
]
PATTERN = re.compile(r"\b(" + "|".join(re.escape(t) for t in TERMS) + r")\b", re.I)


def normalise(title):
    return re.sub(r"[\W_]+", "", str(title).lower())


def abstract_of(work):
    words = work.get("abstract_inverted_index") or {}
    placed = sorted((i, word) for word, places in words.items() for i in places)
    return " ".join(word for _, word in placed)


def get(params, key):
    for attempt in range(4):
        r = requests.get(API, params={**params, "api_key": key}, timeout=60,
                         headers={"User-Agent": f"IntelArchive/1.0 (mailto:{CONTACT})"})
        if r.status_code == 200:
            return r.json()
        if r.status_code not in (429, 500, 502, 503, 504):
            break
        time.sleep(5 * (attempt + 1))
    # never print the address: it contains the key
    raise RuntimeError(f"OpenAlex answered {r.status_code}")


def search(term, key):
    cursor = "*"
    while cursor:
        page = get({"filter": f"type:dissertation,from_publication_date:{SINCE},"
                              f'title_and_abstract.search:"{term}"',
                    "per_page": 100, "cursor": cursor}, key)
        yield from page.get("results", [])
        cursor = page.get("meta", {}).get("next_cursor") if page.get("results") else None


def british(work):
    """(is it from the UK?, university name)"""
    institutions = [i for a in work.get("authorships") or [] for i in a.get("institutions") or []]
    for i in institutions:
        if i.get("country_code") == "GB":
            return True, i.get("display_name") or ""
    if institutions:
        return False, ""
    # Repository records often name no institution: go by a .ac.uk address
    for place in work.get("locations") or []:
        host = urlparse(place.get("landing_page_url") or "").netloc.lower()
        if host.endswith(".ac.uk"):
            return True, (place.get("source") or {}).get("display_name") or host
    return False, ""


def row_for(work):
    """A line for the CSV, or None if the work does not belong there."""
    title = re.sub(r"<[^>]+>|\s+", " ", work.get("title") or "").strip()
    abstract = abstract_of(work)
    found = PATTERN.search(f"{title}. {abstract}")
    uk, university = british(work)
    if not (title and found and uk):
        return None
    location = work.get("primary_location") or {}
    doi = (work.get("doi") or "").replace("https://doi.org/", "")
    return {
        "Title": title,
        "Author": "; ".join((a.get("author") or {}).get("display_name") or ""
                            for a in work.get("authorships") or []),
        "Publication Date": work.get("publication_date") or "",
        "Journal": university,
        "Link": location.get("landing_page_url") or work.get("doi") or work.get("id"),
        "DOI": doi,
        "Abstract": abstract,
        "Matched": found.group(0),
    }


def main():
    key = os.environ.get("OPENALEX_API_KEY", "").strip()
    if not key:
        sys.exit("Add the OPENALEX_API_KEY_2 secret (Settings > Secrets and variables > Actions).")

    works = {}
    for term in TERMS:
        for work in search(term, key):
            works[work["id"]] = work
    print(f"{len(works):,} dissertations worldwide matched a term.")

    library = pd.read_csv(LIBRARY, usecols=["Title"])
    seen = {normalise(t) for t in library["Title"].dropna()}
    rows = []
    for work in sorted(works.values(), key=lambda w: w.get("publication_date") or "", reverse=True):
        row = row_for(work)
        if row and normalise(row["Title"]) not in seen:
            seen.add(normalise(row["Title"]))
            rows.append(row)

    print(f"{len(rows):,} UK theses since {SINCE} are not in the library.")
    if not works:
        sys.exit("The search returned nothing at all, so the old file is kept.")
    table = pd.DataFrame(rows, columns=["Title", "Author", "Publication Date", "Journal",
                                        "Link", "DOI", "Abstract", "Matched"])
    table["generated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    table.to_csv(OUTPUT, index=False)


if __name__ == "__main__":
    main()
