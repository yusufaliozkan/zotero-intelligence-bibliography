"""Find new intelligence podcast episodes for the daily monitor.

Two sources:
  1. The shows listed in podcast_feeds.csv, read straight from their RSS feeds.
     filter = all       -> every episode of the show is listed
     filter = keywords  -> only episodes that look intelligence-related
     days   = all       -> the whole back catalogue (empty: the last FEED_DAYS days)
  2. A keyword search of Apple's podcast directory, to catch episodes from
     shows that are not in the list (marked "Found by search").

Episodes already in the library (all_items.csv) or dismissed are left out.
Run "python podcasts.py" to print the results without sending any email.
"""
import html
import os
import re
import time
from datetime import datetime, timedelta, timezone

import feedparser
import pandas as pd
import requests

FEEDS_FILE = "podcast_feeds.csv"
PREVIOUS_FILE = "monitor_podcasts.csv"    # last run's results, to mark what is new
LIBRARY_FILE = "all_items.csv"

FEED_DAYS = 60          # how far back to look in the listed shows
SEARCH_DAYS = 30        # how far back to keep search results
MAX_SEARCH_RESULTS = 40
SEARCH_TERMS = ["espionage", "intelligence agency", "counterintelligence", "spy history",
                "CIA", "MI6", "KGB", "GCHQ", "covert action"]
SEARCH_PAUSE = 4        # seconds; Apple allows about 20 searches a minute
TIMEOUT = 30
HEADERS = {"User-Agent": "Mozilla/5.0 (IntelArchive podcast monitor)"}
COLUMNS = ["Title", "PubDate", "Link", "Show", "Source", "New"]

# "Intelligence" in these senses is not intelligence studies
NOT_INTELLIGENCE = re.compile(
    r"\b(artificial|emotional|business|competitive|market|threat|cultural|collective|"
    r"ambient|machine|social|spiritual)[\s-]+intelligence\b", re.I)
WORDS = re.compile(
    r"\b(intelligence|counter-?intelligence|espionage|spy|spies|spying|spymasters?|spycraft|"
    r"covert|clandestine|codebreak\w*|code-?breakers?|cryptanalysis|bletchley|"
    r"secret service|secret agents?|double agents?)\b", re.I)
ACRONYMS = re.compile(r"\b(CIA|MI5|MI6|KGB|GRU|FSB|SVR|NSA|GCHQ|OSS|SOE|Stasi|Mossad|"
                      r"SIGINT|HUMINT|OSINT|GEOINT)\b")


def is_relevant(text: str) -> bool:
    text = NOT_INTELLIGENCE.sub(" ", text or "")
    return bool(WORDS.search(text) or ACRONYMS.search(text))


def normalise(title) -> str:
    """Compare titles ignoring case, punctuation, dash and apostrophe styles."""
    return re.sub(r"[\W_]+", "", html.unescape(str(title)).lower())


def plain(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html.unescape(text or ""))).strip()


# ── 1. Listed shows ──────────────────────────────────────────────────────────
def from_feeds(now):
    episodes, problems = [], []
    if not os.path.exists(FEEDS_FILE):
        return episodes, [f"{FEEDS_FILE} is missing"]
    feeds = pd.read_csv(FEEDS_FILE).fillna("")
    cutoff = now - timedelta(days=FEED_DAYS)

    for _, show in feeds.iterrows():
        if str(show.get("active", "yes")).strip().lower() == "no":
            continue
        name, url = str(show["name"]).strip(), str(show["rss_url"]).strip()
        try:
            response = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
            response.raise_for_status()
            feed = feedparser.parse(response.content)
            if not feed.entries:
                raise ValueError("no episodes found in the feed")
        except Exception as e:
            print(f"Podcast feed error ({name}): {e}")
            problems.append(name)
            continue

        only_relevant = str(show.get("filter", "all")).strip().lower() == "keywords"
        whole_show = str(show.get("days", "")).strip().lower() == "all"
        for entry in feed.entries:
            stamp = entry.get("published_parsed") or entry.get("updated_parsed")
            title = plain(entry.get("title", ""))
            if not stamp or not title:
                continue
            published = datetime(*stamp[:6], tzinfo=timezone.utc)
            if (published < cutoff and not whole_show) or published > now + timedelta(days=1):
                continue
            if only_relevant and not is_relevant(f"{title}. {plain(entry.get('summary', ''))[:600]}"):
                continue
            link = entry.get("link") or next(
                (e.get("href") for e in entry.get("enclosures", []) if e.get("href")),
                feed.feed.get("link", url))
            episodes.append({"Title": title, "PubDate": published.strftime("%Y-%m-%d"),
                             "Link": link, "Show": name, "Source": "Followed show"})
    return episodes, problems


# ── 2. Keyword search for other shows ────────────────────────────────────────
def from_search(now):
    found, failures = [], 0
    cutoff = now - timedelta(days=SEARCH_DAYS)
    for i, term in enumerate(SEARCH_TERMS):
        if i:
            time.sleep(SEARCH_PAUSE)
        try:
            response = requests.get(
                "https://itunes.apple.com/search",
                params={"media": "podcast", "entity": "podcastEpisode", "term": term, "limit": 200},
                headers=HEADERS, timeout=TIMEOUT)
            response.raise_for_status()
            results = response.json().get("results", [])
        except Exception as e:
            print(f"Podcast search error ({term}): {e}")
            failures += 1
            continue

        for r in results:
            title = plain(r.get("trackName", ""))
            try:
                published = datetime.fromisoformat(r["releaseDate"].replace("Z", "+00:00"))
            except (KeyError, ValueError):
                continue
            # The title itself must be about intelligence, to keep the noise down
            if not title or published < cutoff or published > now or not is_relevant(title):
                continue
            found.append({"Title": title, "PubDate": published.strftime("%Y-%m-%d"),
                          "Link": r.get("trackViewUrl") or r.get("episodeUrl", ""),
                          "Show": plain(r.get("collectionName", "")), "Source": "Found by search"})
    found.sort(key=lambda e: e["PubDate"], reverse=True)
    problems = ["Apple podcast search"] if failures == len(SEARCH_TERMS) else []
    return found, problems


# ── Putting it together ──────────────────────────────────────────────────────
def get_new_podcasts(dismissed_titles=frozenset()):
    """Return (table of episodes not yet in the library, list of sources that failed)."""
    now = datetime.now(timezone.utc)
    followed, feed_problems = from_feeds(now)
    searched, search_problems = from_search(now)

    skip = {normalise(t) for t in dismissed_titles}
    if os.path.exists(LIBRARY_FILE):
        library = pd.read_csv(LIBRARY_FILE, usecols=["Title", "Link to publication"])
        skip |= {normalise(t) for t in library["Title"].dropna()}
        links = set(library["Link to publication"].dropna().str.rstrip("/"))
    else:
        links = set()

    seen, rows, from_search_count = set(skip), [], 0
    for episode in followed + searched:            # followed shows win over search
        key = normalise(episode["Title"])
        if not key or key in seen or str(episode["Link"]).rstrip("/") in links:
            continue
        if episode["Source"] == "Found by search":
            if from_search_count >= MAX_SEARCH_RESULTS:
                continue
            from_search_count += 1
        seen.add(key)
        rows.append(episode)

    previous = set()
    if os.path.exists(PREVIOUS_FILE):
        try:
            previous = {normalise(t) for t in pd.read_csv(PREVIOUS_FILE)["Title"].dropna()}
        except (pd.errors.EmptyDataError, KeyError):
            pass
    for row in rows:
        row["New"] = "yes" if normalise(row["Title"]) not in previous else ""

    table = pd.DataFrame(rows, columns=COLUMNS)
    table = table.sort_values(["New", "PubDate"], ascending=False).reset_index(drop=True)
    return table, feed_problems + search_problems


if __name__ == "__main__":
    table, problems = get_new_podcasts()
    print(table.to_string(index=False) if not table.empty else "No episodes found.")
    print(f"\n{len(table)} episode(s). Problems: {', '.join(problems) or 'none'}")
