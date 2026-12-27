"""Turn monitor results into Zotero items and add them to the group library.

No Streamlit code here (that is in zotero_add_page.py), so this can be tested
on its own.

Metadata sources
  DOI            Crossref, with OpenAlex filling gaps (mainly abstracts)
  Podcasts       the show's RSS feed
  Everything else the page's own meta tags / JSON-LD
The empty item templates come from Zotero, so only fields that Zotero accepts
for that item type are ever sent.
"""
import base64
import html
import io
import json
import os
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from urllib.parse import parse_qs, unquote, urlparse

import feedparser
import pandas as pd
import requests
from bs4 import BeautifulSoup

GROUP_ID = "2514686"
API = "https://api.zotero.org"
CONTACT = "brief@intelarchive.io"
# The monitor commits its results to main, so read them from there. This keeps the
# test app (test branch) showing the same items as the latest monitor email.
REPO_RAW = "https://raw.githubusercontent.com/yusufaliozkan/zotero-intelligence-bibliography/main/"
CACHE_SECONDS = 300
HEADERS = {"User-Agent": f"IntelArchive/1.0 (mailto:{CONTACT})"}
TIMEOUT = 25
DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"<>?#]+", re.I)


class ZoteroError(Exception):
    pass


# ── Small helpers ────────────────────────────────────────────────────────────
def clean(value) -> str:
    """Plain one-line text: no tags, no entities, no stray spaces."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = html.unescape(str(value))
    text = re.sub(r"</?[a-zA-Z][^>]*>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return "" if text.lower() in ("nan", "none", "unknown") else text


def normalise(title) -> str:
    return re.sub(r"[\W_]+", "", html.unescape(str(title)).lower())


def find_doi(*values) -> str:
    for value in values:
        match = DOI_RE.search(unquote(clean(value)))
        if match:
            return match.group(0).rstrip(".,;)").lower()
    return ""


def get_json(url, **kwargs):
    r = requests.get(url, headers=HEADERS, timeout=TIMEOUT, **kwargs)
    r.raise_for_status()
    return r.json()


def person(full_name, role="author") -> dict:
    """'Last, First' or 'First Last' -> Zotero creator."""
    name = clean(full_name)
    if "," in name:
        last, first = [p.strip() for p in name.split(",", 1)]
    else:
        parts = name.split()
        if len(parts) < 2:
            return {"creatorType": role, "name": name}
        first, last = " ".join(parts[:-1]), parts[-1]
    return {"creatorType": role, "firstName": first, "lastName": last}


# ── Reading the repository's files ───────────────────────────────────────────
_files = {}


def read_repo_csv(path) -> pd.DataFrame:
    """The latest copy on main; the app's own copy if GitHub can't be reached."""
    cached = _files.get(path)
    if cached and time.time() - cached[0] < CACHE_SECONDS:
        return cached[1].copy()
    try:
        r = requests.get(REPO_RAW + path, headers=HEADERS, timeout=TIMEOUT)
        r.raise_for_status()
        df = pd.read_csv(io.BytesIO(r.content))
        _files[path] = (time.time(), df)
    except pd.errors.EmptyDataError:
        df = pd.DataFrame()
    except Exception as e:
        print(f"Could not read {path} from main ({e}); using the app's copy.")
        try:
            df = pd.read_csv(path)
        except (FileNotFoundError, pd.errors.EmptyDataError):
            df = pd.DataFrame()
    return df.copy()


def results_time() -> str:
    """When the monitor last ran (UTC), if the results say."""
    for path in ("monitor_last30.csv", "monitor_last90.csv", "monitor_future.csv"):
        df = read_repo_csv(path)
        if "generated_at" in df.columns and not df.empty:
            return pd.to_datetime(df["generated_at"].iloc[0]).strftime("%d %B %Y, %H:%M UTC")
    return ""


# ── Candidates from the monitor's CSV files ──────────────────────────────────
MONITOR_FILES = [
    ("monitor_future.csv", "Journal article"),
    ("monitor_last30.csv", "Journal article"),
    ("monitor_last90.csv", "Journal article"),
    ("monitor_podcasts.csv", "Podcast"),
    ("monitor_magazines.csv", "Magazine article"),
    ("monitor_other.csv", "Other"),
    ("monitor_theses.csv", "Thesis"),
]


def load_candidates(dismissed_titles=(), dismissed_dois=()) -> pd.DataFrame:
    """Everything the monitor found that is not in the library or dismissed."""
    columns = ["Type", "Title", "Date", "Source", "Link", "DOI"]
    skip_titles = {normalise(t) for t in dismissed_titles}
    skip_dois = {str(d).lower() for d in dismissed_dois}
    skip_links = set()
    lib = read_repo_csv("all_items.csv")
    if not lib.empty:
        skip_titles |= {normalise(t) for t in lib["Title"].dropna()}
        skip_links = {str(x).rstrip("/").lower() for x in lib["Link to publication"].dropna()}
        skip_dois |= {find_doi(x) for x in lib["DOI"].dropna()}

    rows = []
    for path, kind in MONITOR_FILES:
        df = read_repo_csv(path)
        for _, r in df.iterrows():
            title, link = clean(r.get("Title")), clean(r.get("Link"))
            doi = find_doi(r.get("DOI"), link)
            key = normalise(title)
            if not key or key in skip_titles or (doi and doi in skip_dois) \
                    or (link and link.rstrip("/").lower() in skip_links):
                continue
            skip_titles.add(key)
            rows.append({"Type": kind, "Title": title,
                         "Date": clean(r.get("Publication Date") or r.get("PubDate"))[:10],
                         "Source": clean(r.get("Show")) or clean(r.get("Journal")) or clean(r.get("label")),
                         "Link": link, "DOI": doi})
    return pd.DataFrame(rows, columns=columns)


def candidates_from_text(text) -> pd.DataFrame:
    """One DOI or web address per line."""
    rows = []
    for line in str(text).splitlines():
        line = line.strip()
        if not line:
            continue
        doi = find_doi(line)
        link = line if line.lower().startswith("http") else ""
        if not doi and not link:
            continue
        rows.append({"Type": "Added by hand", "Title": "", "Date": "", "Source": "",
                     "Link": link or f"https://doi.org/{doi}", "DOI": doi})
    return pd.DataFrame(rows, columns=["Type", "Title", "Date", "Source", "Link", "DOI"])


# ── Dismissed items ──────────────────────────────────────────────────────────
# dismissed.csv on main is what the daily monitor reads, so dismissing here also
# keeps the item out of future monitor emails.
DISMISSED = "dismissed.csv"


class DismissError(Exception):
    pass


def describe_token(token) -> str:
    """Say what kind of value the app is sending, without showing any of the secret part."""
    kinds = {"github_pat_": (93, "fine-grained token"), "ghp_": (40, "classic token")}
    for prefix, (length, name) in kinds.items():
        if token.startswith(prefix):
            note = "That is the usual length, so it has probably expired or been revoked." \
                if len(token) == length else f"It should be {length} characters, so it looks cut off or altered."
            return f"The app is sending a {name} of {len(token)} characters. {note}"
    return (f"The app is sending {len(token)} characters that do not start like a GitHub token "
            "(github_pat_ or ghp_). Check the value of `github_token`.")


def _change_dismissed(change, token, repo):
    """Read dismissed.csv from GitHub, apply `change`, and save it back."""
    if not token or not repo:
        raise DismissError("The app's secrets need `github_token` and `github_repo` to save this.")
    token, repo = str(token).strip(), str(repo).strip()
    url = f"https://api.github.com/repos/{repo}/contents/{DISMISSED}"
    headers = {**HEADERS, "Authorization": f"token {token}"}
    for _ in range(3):                    # someone else may save at the same moment
        r = requests.get(url, headers=headers, timeout=TIMEOUT)
        if r.status_code == 401:
            raise DismissError(f"GitHub rejected the token (401). {describe_token(token)}")
        if r.status_code != 200:
            raise DismissError(f"Could not read {DISMISSED} from GitHub ({r.status_code}).")
        text = base64.b64decode(r.json()["content"]).decode("utf-8")
        table = pd.read_csv(io.StringIO(text), dtype=str) if text.strip() else \
            pd.DataFrame(columns=["DOI", "Title", "dismissed_at"])
        table = change(table)
        body = {"message": f"Update {DISMISSED} from the Add to Zotero screen", "sha": r.json()["sha"],
                "content": base64.b64encode(table.to_csv(index=False).encode("utf-8")).decode("ascii")}
        saved = requests.put(url, headers=headers, json=body, timeout=TIMEOUT)
        if saved.status_code in (200, 201):
            _files[DISMISSED] = (time.time(), table)      # show the change straight away
            return
        if saved.status_code != 409:
            raise DismissError(f"GitHub did not save the change ({saved.status_code}).")
    raise DismissError("GitHub is busy. Please try again.")


def dismiss(rows, token, repo) -> list:
    """Dismiss these candidates for good. Returns what was written, for undo."""
    now = datetime.now().isoformat()
    new = [{"DOI": clean(row.get("DOI")), "Title": str(row.get("Title", "")).strip(), "dismissed_at": now}
           for row in rows if str(row.get("Title", "")).strip()]

    def add(table):
        have = {normalise(t) for t in table["Title"].dropna()}
        fresh = [n for n in new if normalise(n["Title"]) not in have]
        return pd.concat([table, pd.DataFrame(fresh)], ignore_index=True) if fresh else table

    _change_dismissed(add, token, repo)
    return new


def restore(entries, token, repo):
    """Undo a dismissal."""
    stamps = {(e["Title"], e["dismissed_at"]) for e in entries}

    def remove(table):
        keep = [(t, w) not in stamps for t, w in zip(table["Title"], table["dismissed_at"])]
        return table[keep]

    _change_dismissed(remove, token, repo)


def dismissed_list(token, repo):
    """The current dismissed list, straight from GitHub so it is never a stale copy."""
    token, repo = str(token or "").strip(), str(repo or "").strip()
    if token and repo:
        try:
            r = requests.get(f"https://api.github.com/repos/{repo}/contents/{DISMISSED}",
                             headers={**HEADERS, "Authorization": f"token {token}"}, timeout=TIMEOUT)
            if r.status_code == 200:
                text = base64.b64decode(r.json()["content"]).decode("utf-8")
                table = pd.read_csv(io.StringIO(text), dtype=str)
                _files[DISMISSED] = (time.time(), table)
                return table
        except Exception:
            pass                  # fall back to the public copy
    return read_repo_csv(DISMISSED)


def bring_back(titles, token, repo):
    """Take these titles off the dismissed list."""
    wanted = {normalise(t) for t in titles}
    _change_dismissed(lambda table: table[~table["Title"].fillna("").map(normalise).isin(wanted)], token, repo)


def clear_dismissed(token, repo, older_than_days=None):
    """Empty the dismissed list, or only the entries older than a number of days."""
    def clear(table):
        if older_than_days is None:
            return table.iloc[0:0]
        when = pd.to_datetime(table["dismissed_at"], errors="coerce")
        cutoff = datetime.now() - timedelta(days=older_than_days)
        return table[~(when < cutoff)]        # entries with no date are kept

    _change_dismissed(clear, token, repo)


# ── Zotero reading ───────────────────────────────────────────────────────────
def zotero_headers(api_key):
    h = {**HEADERS, "Zotero-API-Version": "3"}
    if api_key:
        h["Zotero-API-Key"] = api_key
    return h


_templates = {}


def template(item_type) -> dict:
    if item_type not in _templates:
        _templates[item_type] = get_json(f"{API}/items/new", params={"itemType": item_type})
    return json.loads(json.dumps(_templates[item_type]))      # a fresh copy


def collections() -> dict:
    """{collection key: collection name}, sorted by name."""
    found, start = {}, 0
    while True:
        r = requests.get(f"{API}/groups/{GROUP_ID}/collections", headers=zotero_headers(None),
                         params={"limit": 100, "start": start}, timeout=TIMEOUT)
        r.raise_for_status()
        batch = r.json()
        for c in batch:
            found[c["key"]] = c["data"]["name"]
        start += len(batch)
        if not batch or start >= int(r.headers.get("Total-Results", start)):
            break
    return dict(sorted(found.items(), key=lambda kv: kv[1].lower()))


def find_duplicates(item) -> list:
    """Titles already in the live library that match by DOI, link or title."""
    title, doi = item.get("title", ""), find_doi(item.get("DOI"), item.get("extra"))
    url = str(item.get("url", "")).rstrip("/").lower()
    matches = []
    queries = [{"q": title[:200], "qmode": "titleCreatorYear"}]
    if doi:
        queries.append({"q": doi, "qmode": "everything"})
    def search(query):
        r = requests.get(f"{API}/groups/{GROUP_ID}/items/top", headers=zotero_headers(None),
                         params={**query, "limit": 25}, timeout=TIMEOUT)
        r.raise_for_status()
        return r.json()

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(search, [q for q in queries if q["q"]]))
    for found_items in results:
        for found in found_items:
            d = found.get("data", {})
            same = (normalise(d.get("title", "")) == normalise(title)
                    or (doi and find_doi(d.get("DOI"), d.get("url"), d.get("extra")) == doi)
                    or (url and str(d.get("url", "")).rstrip("/").lower() == url))
            if same and d.get("title") not in matches:
                matches.append(d.get("title"))
    return matches


# ── Metadata: DOI ────────────────────────────────────────────────────────────
CROSSREF_TYPES = {
    "journal-article": "journalArticle", "book": "book", "monograph": "book",
    "edited-book": "book", "reference-book": "book", "book-chapter": "bookSection",
    "book-section": "bookSection", "reference-entry": "bookSection",
    "proceedings-article": "conferencePaper", "posted-content": "preprint",
    "report": "report", "dissertation": "thesis", "dataset": "dataset",
}


def date_from(parts) -> str:
    try:
        p = parts["date-parts"][0]
        return "-".join(f"{int(x):02d}" for x in p)
    except (KeyError, IndexError, TypeError, ValueError):
        return ""


def from_crossref(doi) -> dict:
    w = get_json(f"https://api.crossref.org/works/{doi}", params={"mailto": CONTACT})["message"]
    title = clean((w.get("title") or [""])[0])
    subtitle = clean((w.get("subtitle") or [""])[0])
    if subtitle and subtitle.lower() not in title.lower():
        title = f"{title}: {subtitle}"
    creators = []
    for role, field in (("author", "author"), ("editor", "editor")):
        for a in w.get(field, []):
            if a.get("family"):
                creators.append({"creatorType": role, "firstName": clean(a.get("given")),
                                 "lastName": clean(a.get("family"))})
            elif a.get("name"):
                creators.append({"creatorType": role, "name": clean(a["name"])})
    kind = CROSSREF_TYPES.get(w.get("type"), "journalArticle")
    container = clean((w.get("container-title") or [""])[0])
    abstract = re.sub(r"<jats:title>\s*abstract\s*</jats:title>", " ", w.get("abstract", ""), flags=re.I)
    meta = {
        "itemType": kind, "title": title, "creators": creators, "abstractNote": clean(abstract),
        "date": date_from(w.get("published-print") or w.get("published") or w.get("published-online") or {}),
        "volume": clean(w.get("volume")), "issue": clean(w.get("issue")), "pages": clean(w.get("page")),
        "DOI": doi, "url": f"https://doi.org/{doi}", "language": clean(w.get("language")),
        "ISSN": ", ".join(w.get("ISSN", [])), "ISBN": " ".join(w.get("ISBN", [])),
        "publisher": clean(w.get("publisher")), "place": clean(w.get("publisher-location")),
        "journalAbbreviation": clean((w.get("short-container-title") or [""])[0]),
    }
    meta["publicationTitle"] = meta["bookTitle"] = meta["proceedingsTitle"] = container
    meta["repository"] = clean((w.get("institution") or [{}])[0].get("name")) or meta["publisher"]
    meta["university"] = meta["institution"] = meta["repository"]
    meta["conferenceName"] = clean((w.get("event") or {}).get("name"))
    if kind == "journalArticle":
        meta["publisher"] = meta["place"] = ""      # the journal is what matters
    return meta


def from_openalex(doi) -> dict:
    w = get_json(f"https://api.openalex.org/works/doi:{doi}", params={"mailto": CONTACT})
    words = w.get("abstract_inverted_index") or {}
    positions = sorted((i, word) for word, places in words.items() for i in places)
    biblio = w.get("biblio") or {}
    source = ((w.get("primary_location") or {}).get("source") or {})
    first, last = clean(biblio.get("first_page")), clean(biblio.get("last_page"))
    kind = {"book": "book", "book-chapter": "bookSection", "dissertation": "thesis",
            "preprint": "preprint", "report": "report"}.get(w.get("type"), "journalArticle")
    return {
        "itemType": kind, "title": clean(w.get("title")),
        "creators": [person(a["author"]["display_name"]) for a in w.get("authorships", [])
                     if a.get("author", {}).get("display_name")],
        "abstractNote": clean(" ".join(word for _, word in positions)),
        "date": clean(w.get("publication_date")), "DOI": doi, "url": f"https://doi.org/{doi}",
        "publicationTitle": clean(source.get("display_name")),
        "volume": clean(biblio.get("volume")), "issue": clean(biblio.get("issue")),
        "pages": f"{first}-{last}" if first and last and first != last else first,
        "language": clean(w.get("language")),
    }


def doi_metadata(doi):
    """Crossref first; OpenAlex fills whatever Crossref leaves empty."""
    meta, used = {}, []
    with ThreadPoolExecutor(2) as pool:
        lookups = [("Crossref", pool.submit(from_crossref, doi)),
                   ("OpenAlex", pool.submit(from_openalex, doi))]
    for name, lookup in lookups:
        try:
            extra = lookup.result()
        except Exception as e:
            print(f"{name} lookup failed for {doi}: {e}")
            continue
        for key, value in extra.items():
            if value and not meta.get(key):
                meta[key] = value
        used.append(name)
    return meta, used


# ── Metadata: podcasts ───────────────────────────────────────────────────────
def show_feed_url(show, link) -> str:
    if os.path.exists("podcast_feeds.csv"):
        feeds = pd.read_csv("podcast_feeds.csv")
        match = feeds[feeds["name"] == show]
        if not match.empty:
            return str(match.iloc[0]["rss_url"])
    apple = re.search(r"podcasts\.apple\.com/.*?/id(\d+)", link)     # found by search
    if apple:
        results = get_json("https://itunes.apple.com/lookup", params={"id": apple.group(1)})["results"]
        if results:
            return results[0].get("feedUrl", "")
    return ""


def download_feed(url) -> str:
    """The feed's text, kept for a while so several episodes share one download."""
    cached = _files.get(url)
    if cached and time.time() - cached[0] < CACHE_SECONDS * 2:
        return cached[1]
    r = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
    r.raise_for_status()
    text = r.content.decode("utf-8", errors="replace")
    _files[url] = (time.time(), text)
    return text


def find_episode(text, title):
    """Return (show details, episode). Reading a whole large feed takes many
    seconds, so pick out the one episode first and only read that."""
    wanted = normalise(title)
    items = list(re.finditer(r"<item[\s>].*?</item>", text, re.S))
    for match in items:
        found = re.search(r"<title[^>]*>(.*?)</title>", match.group(0), re.S)
        if found and normalise(clean(re.sub(r"<!\[CDATA\[(.*?)\]\]>", r"\1", found.group(1), flags=re.S))) == wanted:
            head = re.sub(r"^\s*<\?xml[^>]*\?>", "", text[:items[0].start()])
            feed = feedparser.parse((head + match.group(0) + "</channel></rss>").encode("utf-8"))
            if feed.entries:
                return feed.feed, feed.entries[0]
    feed = feedparser.parse(text.encode("utf-8"))            # unusual layout: read it all
    return feed.feed, next((e for e in feed.entries if normalise(clean(e.get("title"))) == wanted), None)


def podcast_metadata(row):
    meta = {"itemType": "podcast", "title": row["Title"], "date": row["Date"],
            "url": row["Link"], "seriesTitle": row["Source"], "creators": []}
    try:
        feed_url = show_feed_url(row["Source"], row["Link"])
        if not feed_url:
            return meta, ["monitor"]
        show, entry = find_episode(download_feed(feed_url), row["Title"])
    except Exception as e:
        print(f"Podcast feed lookup failed ({row['Source']}): {e}")
        return meta, ["monitor"]

    if entry is None:
        return meta, ["monitor"]
    meta.update({
        "seriesTitle": clean(show.get("title")) or row["Source"],
        "publisher": clean(show.get("author")),
        "abstractNote": clean(entry.get("summary")),
        "episodeNumber": clean(entry.get("itunes_episode")),
        "runningTime": running_time(entry.get("itunes_duration")),
        "language": clean(show.get("language")),
        "audioFileType": next((clean(e.get("type")) for e in entry.get("enclosures", [])), ""),
    })
    page = clean(entry.get("link"))
    if page and ".mp3" not in page:
        meta["url"] = page
    return meta, ["RSS feed"]


def running_time(value) -> str:
    text = clean(value)
    if not text.isdigit():
        return text
    hours, rest = divmod(int(text), 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"


# ── Metadata: theses ─────────────────────────────────────────────────────────
def thesis_metadata(row):
    """Details come from the theses search, which already has the abstract."""
    meta = {"itemType": "thesis", "title": row["Title"], "date": row["Date"], "url": row["Link"],
            "university": row["Source"], "DOI": row["DOI"], "creators": []}
    found = read_repo_csv("monitor_theses.csv")
    if not found.empty:
        match = found[found["Title"].map(normalise) == normalise(row["Title"])]
        if not match.empty:
            first = match.iloc[0]
            meta["abstractNote"] = clean(first.get("Abstract"))
            meta["creators"] = [person(name) for name in clean(first.get("Author")).split(";")
                                if name.strip()]
    return meta, ["theses search"]


# ── Metadata: web pages and magazines ────────────────────────────────────────
def page_metadata(row):
    link = row["Link"]
    kind = "magazineArticle" if row["Type"] == "Magazine article" else "webpage"
    meta = {"itemType": kind, "title": row["Title"], "date": row["Date"], "url": link, "creators": []}
    try:
        r = requests.get(link, headers=HEADERS, timeout=TIMEOUT)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
    except Exception as e:
        print(f"Could not read {link}: {e}")
        return meta, ["monitor"]

    def tags(*names):
        values = []
        for name in names:
            for attr in ("name", "property"):
                for tag in soup.find_all("meta", attrs={attr: name}):
                    if clean(tag.get("content")):
                        values.append(clean(tag.get("content")))
            if values:
                return values
        return values

    def tag(*names):
        return (tags(*names) or [""])[0]

    doi = find_doi(tag("citation_doi", "dc.identifier"))
    if doi:                                  # a scholarly page: use the DOI record
        by_doi, used = doi_metadata(doi)
        if by_doi:
            return by_doi, used

    ld = {}
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.string or "")
        except json.JSONDecodeError:
            continue
        nodes = data if isinstance(data, list) else data.get("@graph", [data])
        for node in nodes:
            if isinstance(node, dict) and ("headline" in node or "datePublished" in node):
                ld = node
    authors = tags("citation_author") or tags("author", "article:author")
    if not authors and ld.get("author"):
        ld_authors = ld["author"] if isinstance(ld["author"], list) else [ld["author"]]
        authors = [a.get("name", "") if isinstance(a, dict) else a for a in ld_authors]

    site = tag("og:site_name")
    meta.update({
        "title": row["Title"] or tag("citation_title", "og:title") or clean(soup.title.string if soup.title else ""),
        "creators": [person(a) for a in authors if clean(a) and not str(a).startswith("http")],
        "abstractNote": tag("og:description", "description") or clean(ld.get("description")),
        "date": (tag("citation_publication_date", "article:published_time")
                 or clean(ld.get("datePublished")) or row["Date"])[:10],
        "websiteTitle": site or urlparse(link).netloc.removeprefix("www."),
        "publicationTitle": site,
        "language": clean(soup.html.get("lang")) if soup.html else "",
    })
    return meta, ["web page"]


# ── Building the Zotero item ─────────────────────────────────────────────────
def build_item(row):
    """Return (item ready for Zotero, list of metadata sources used)."""
    link = row["Link"]
    if row["Type"] == "Podcast":
        meta, used = podcast_metadata(row)
    elif row["Type"] == "Thesis":
        meta, used = thesis_metadata(row)
    else:
        doi = row["DOI"] or find_doi(link)
        meta, used = doi_metadata(doi) if doi else ({}, [])
        if not meta and link:
            meta, used = page_metadata(row)
        if not meta:
            meta = {"itemType": "journalArticle", "creators": [], "DOI": doi}
    meta.setdefault("title", "")
    for key, fallback in (("title", row["Title"]), ("date", row["Date"]), ("url", link)):
        meta[key] = meta.get(key) or fallback
    if meta["itemType"] == "journalArticle" and not meta.get("publicationTitle"):
        meta["publicationTitle"] = row["Source"]
    if meta["itemType"] == "thesis":
        meta["thesisType"] = meta.get("thesisType") or "PhD thesis"

    item = template(meta["itemType"])
    for key in list(item):
        if key in meta and key not in ("itemType", "tags", "collections", "relations"):
            item[key] = meta[key]
    item["creators"] = [c for c in meta.get("creators", []) if c.get("lastName") or c.get("name")]
    if meta.get("DOI") and "DOI" not in item:        # types without a DOI field
        item["extra"] = f"DOI: {meta['DOI']}"
    if "accessDate" in item and item.get("url"):
        item["accessDate"] = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    return item, used or ["monitor"]


# ── Writing to Zotero ────────────────────────────────────────────────────────
def new_write_token() -> str:
    return uuid.uuid4().hex


def add_items(items, api_key, write_token):
    """Create the items. Returns (added {index: key}, failed {index: reason})."""
    if not api_key:
        raise ZoteroError("No Zotero API key.")
    if not 0 < len(items) <= 50:
        raise ZoteroError("Zotero accepts between 1 and 50 items at a time.")
    r = requests.post(f"{API}/groups/{GROUP_ID}/items",
                      headers={**zotero_headers(api_key), "Zotero-Write-Token": write_token},
                      json=items, timeout=60)
    if r.status_code == 403:
        raise ZoteroError("Zotero refused the key. Check it has write access to the IntelArchive group.")
    if r.status_code == 412:
        raise ZoteroError("Zotero has already received this request. Check the library before trying again.")
    if r.status_code != 200:
        raise ZoteroError(f"Zotero returned {r.status_code}: {r.text[:200]}")
    body = r.json()
    added = {int(i): key for i, key in body.get("success", {}).items()}
    failed = {int(i): f.get("message", "unknown error") for i, f in body.get("failed", {}).items()}
    return added, failed
