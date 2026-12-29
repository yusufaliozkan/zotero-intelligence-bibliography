"""Find intelligence events, conferences and calls for papers for the Item monitoring page.

Sources are listed in event_sources.csv:
  kcsi  the monthly digest of the King's Centre for the Study of Intelligence
  ics   any calendar feed (for example a talks.cam series)

Only basic facts and the link are taken from a source. The details text comes from
the organiser's own page (or the calendar entry), and is edited before it is added.
Anything already in the Google Sheet, or over, is left out. Results go to
monitor_events.csv. To catch up on a past month, set PAST_DIGEST (for example
"dec-2026"): that digest's events and conferences are listed even though they are over. No Streamlit code here, so it can be tested on its own.
"""
import json
import os
import re
import sys
from datetime import date, datetime, timezone
from urllib.parse import urljoin, urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup, NavigableString
from rapidfuzz import fuzz

SHEET_ID = "10ezNUOUpzBayqIMJWuS_zsvwklxP49zlfBWsiJI6aqI"
# The tabs the Events page reads. The first of each list is the one new rows go to.
SHEET_TABS = {
    "Event": ["1941981997", "0"],
    "Conference": ["312814443", "939232836"],
    "Call for papers": ["1589739166", "135096406"],
}
RESULTS = "monitor_events.csv"
SOURCES = "event_sources.csv"
COLUMNS = ["kind", "name", "organiser", "link", "date", "date_end", "venue", "location",
           "details", "source", "found_at", "past"]
HEADERS = {"User-Agent": "IntelArchive/1.0 (mailto:brief@intelarchive.io)"}
TIMEOUT = 25
MAX_DETAILS = 2000

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december"]
_M = r"(?:%s)\.?" % "|".join(MONTHS + ["jan", "feb", "mar", "apr", "jun", "jul", "aug",
                                       "sept", "sep", "oct", "nov", "dec"])
_DAY = r"(\d{1,2})(?:st|nd|rd|th)?"
_WEEKDAY = r"(?:(?:mon|tues|wednes|thurs|fri|satur|sun)day,?\s+)?"
DATES = re.compile(
    rf"{_WEEKDAY}{_DAY}(?:\s+({_M}))?(?:\s+(\d{{4}}))?"            # 30 April (2027)
    rf"(?:\s*(?:-|–|—|to|&)\s*{_WEEKDAY}{_DAY}(?:\s+({_M}))?)?"     # - 1 May
    rf"(?:\s+({_M}))?\s*,?\s*(\d{{4}})", re.I)


def text_of(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    value = re.sub(r"\s+", " ", str(value)).strip()
    return "" if value.lower() in ("nan", "none") else value


def normalise(value) -> str:
    return re.sub(r"[\W_]+", "", text_of(value).lower())


def clean_link(value) -> str:
    return re.sub(r"^https?://(www\.)?", "", text_of(value).lower()).rstrip("/")


def month_number(name):
    start = name.lower().strip(".")[:3]
    return next(i for i, m in enumerate(MONTHS, 1) if m.startswith(start))


def parse_dates(text):
    """(first day, last day) of the first date or date range in the text, or None."""
    m = DATES.search(text or "")
    if not m:
        return None
    d1, m1, y1, d2, m2, m_after, year = m.groups()
    end_month = m2 or m_after
    if d2 is None:
        end_month = None
        m1 = m1 or m_after
    start_month = m1 or end_month
    if not start_month:
        return None
    try:
        first = date(int(y1 or year), month_number(start_month), int(d1))
        last = date(int(year), month_number(end_month or start_month), int(d2)) if d2 else first
    except ValueError:
        return None
    if first > last:                                    # 30 December - 2 January 2027
        first = first.replace(year=first.year - 1)
    return first, last


def record(kind, name, organiser="", link="", first=None, last=None, venue="", location="",
           details="", source=""):
    return {"kind": kind, "name": text_of(name), "organiser": text_of(organiser), "link": text_of(link),
            "date": first.isoformat() if first else "", "date_end": last.isoformat() if last else "",
            "venue": venue, "location": text_of(location), "details": details, "source": source,
            "found_at": datetime.now(timezone.utc).strftime("%Y-%m-%d")}


def venue_type(text) -> str:
    low = (text or "").lower()
    if "hybrid" in low or ("online" in low and "in person" in low):
        return "Hybrid event"
    if re.search(r"\b(online|virtual|webinar|zoom)\b", low):
        return "Online event"
    return "In person event"


# ── KCSI digest ──────────────────────────────────────────────────────────────
BLOCKS = {"p", "div", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "br", "section",
          "article", "header", "footer", "nav", "tr", "table", "blockquote", "hr"}
SECTIONS = {"events": "Event", "conferences": "Conference", "call for papers": "Call for papers",
            "calls for papers": "Call for papers", "recent publications": None, "podcasts": None,
            "digests": None, "books": None}
DUE = re.compile(r"\b(abstracts?|submissions?|proposals?|papers?|applications?)\b[^:]{0,30}"
                 r"\b(due|deadline)\b|^\s*deadline\b", re.I)


def page_lines(soup, base):
    """The visible text as lines, each with the links that sit in it."""
    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()
    lines, text, links = [], [], []

    def flush():
        joined = text_of("".join(text).replace("\u200b", "").replace("\xa0", " "))
        if joined or links:
            lines.append((joined, list(links)))
        text.clear()
        links.clear()

    def walk(node):
        for child in node.children:
            if isinstance(child, NavigableString):
                if type(child) is NavigableString:
                    text.append(str(child))
                continue
            if child.name in BLOCKS:
                flush()
            if child.name == "a" and child.get("href"):
                links.append(urljoin(base, child["href"]))
            walk(child)
            if child.name in BLOCKS:
                flush()

    walk(soup.body or soup)
    flush()
    return [(t, l) for t, l in lines if t or l]


def is_date_line(line):
    m = DATES.search(line)
    return bool(m) and len(line) - len(m.group(0)) <= 20


def parse_kcsi(html_text, url):
    lines = page_lines(BeautifulSoup(html_text, "html.parser"), url)
    sections, current = [], None
    for text, links in lines:
        key = text.lower().strip(" :")
        if key in SECTIONS:
            current = SECTIONS[key]
            sections.append((current, []))
        elif current:
            sections[-1][1].append((text, links))

    found = []
    for kind, body in sections:
        if not kind:
            continue
        body = [(t, l) for t, l in body]
        texts = [t for t, _ in body]
        if kind == "Call for papers":
            anchors = [i for i, t in enumerate(texts) if DUE.search(t) and DATES.search(t)]
        else:
            anchors = [i for i, t in enumerate(texts) if is_date_line(t)]

        # Every entry ends with "More details here", and its description may hold other
        # dates, so only the first date line of an entry counts.
        ends = [i for i, (t, ls) in enumerate(body) if ls and t.lower().startswith("more details")]
        if ends:
            firsts = [next((i for i in anchors if a < i < b), None) for a, b in zip([-1] + ends, ends)]
            anchors = [i for i in firsts if i is not None]

        def title_at(i):
            j = i - 1
            while j >= 0 and not texts[j]:
                j -= 1
            return j

        for n, i in enumerate(anchors):
            start = title_at(i)
            if start < 0:
                continue
            stop = title_at(anchors[n + 1]) if n + 1 < len(anchors) else len(body)
            links = [u for _, ls in body[start:stop] for u in ls
                     if u.startswith("http") and "kcsi.uk" not in urlparse(u).netloc]
            after = [t for t in texts[i + 1:stop] if t]
            title = re.sub(r"^calls? for papers\s*:\s*", "", texts[start], flags=re.I).strip(" ’‘'\"")
            when = parse_dates(texts[i])
            if not when:                        # a typo such as "39 January": set it when reviewing
                print(f"  date to check: {title} ({texts[i]})")
            first, last = when or (None, None)
            link = links[-1] if links else url
            if kind == "Event":
                line = after[0] if after else ""
                if len(line) > 150:                         # that was the description
                    line = ""
                organiser, _, place = (part.strip() for part in line.partition(","))
                found.append(record(kind, title, organiser, link, first, last,
                                    venue=venue_type(place), location=place, source="KCSI digest"))
            elif kind == "Conference":
                line = after[0] if after and len(after[0]) <= 150 else ""
                found.append(record(kind, title, "", link, first, last,
                                    venue=venue_type(line), location=line, source="KCSI digest"))
            else:                                           # the deadline is kept as the date
                line = after[0] if after and len(after[0]) <= 150 else ""
                organiser = "" if line.lower().startswith("conference") else line
                found.append(record(kind, title, organiser, link, first, source="KCSI digest"))
    return found


def month_addresses(base, today):
    """This month's and next month's digest."""
    spellings = {6: ["jun", "june"], 7: ["jul", "july"], 9: ["sep", "sept"]}
    for step in (0, 1):
        year, month = today.year + (today.month + step - 1) // 12, (today.month + step - 1) % 12 + 1
        yield [f"{base.rstrip('/')}/{s}-{year}" for s in spellings.get(month, [MONTHS[month - 1][:3]])]


def from_kcsi(source, today):
    found, pages = [], 0
    for options in month_addresses(source["url"], today):
        for url in options:
            r = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
            if r.status_code == 200:
                items = parse_kcsi(r.text, url)
                print(f"  {url}: {len(items)} entries")
                pages += bool(items)
                found += items
                break
            print(f"  {url}: {r.status_code}")
    if not pages:
        raise RuntimeError("no entries read from the KCSI digest (not published, or the page changed)")
    return found


def from_past_digest(source, month):
    """Events and conferences from an earlier month's digest, kept although they are over."""
    url = f"{source['url'].rstrip('/')}/{month}"
    r = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
    if r.status_code != 200:
        raise RuntimeError(f"{url} returned {r.status_code}. Write the month as in its address, e.g. dec-2026")
    items = [i for i in parse_kcsi(r.text, url) if i["kind"] != "Call for papers"]
    print(f"  {url}: {len(items)} events and conferences")
    if not items:
        raise RuntimeError(f"nothing read from {url}")
    for item in items:
        item["past"] = "yes"
    return items


# ── Calendar feeds ───────────────────────────────────────────────────────────
def parse_ics(raw, source_name):
    raw = re.sub(r"\r?\n[ \t]", "", raw)                    # join folded lines
    found = []
    for block in re.findall(r"BEGIN:VEVENT(.*?)END:VEVENT", raw, re.S):
        fields = {}
        for line in block.splitlines():
            key, sep, value = line.partition(":")
            if sep:
                value = value.replace("\\n", "\n").replace("\\N", "\n")
                fields[key.split(";")[0].upper()] = re.sub(r"\\([,;\\])", r"\1", value).strip()
        day = re.match(r"\d{8}", fields.get("DTSTART", ""))
        if not day or not fields.get("SUMMARY") or fields.get("STATUS", "").upper() == "CANCELLED":
            continue
        first = datetime.strptime(day.group(0), "%Y%m%d").date()
        link = fields.get("URL", "")
        if not link:
            m = re.search(r"https?://\S+", fields.get("DESCRIPTION", ""))
            link = m.group(0) if m else ""
        place = fields.get("LOCATION", "")
        details = BeautifulSoup(fields.get("DESCRIPTION", ""), "html.parser").get_text().strip()
        found.append(record("Event", fields["SUMMARY"], source_name, link, first, first,
                            venue=venue_type(place), location=place, details=details[:MAX_DETAILS],
                            source=source_name))
    return found


def from_ics(source, today):
    r = requests.get(source["url"], headers=HEADERS, timeout=TIMEOUT)
    r.raise_for_status()
    if "BEGIN:VCALENDAR" not in r.text:
        raise RuntimeError("that address did not return a calendar")
    items = parse_ics(r.content.decode("utf-8", "replace"), source["name"])
    print(f"  {len(items)} entries in the calendar")
    return items


READERS = {"kcsi": from_kcsi, "ics": from_ics}


# ── Details from the organiser's page ────────────────────────────────────────
def describe(soup) -> str:
    """The page's own description of the event."""
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.string or "")
        except ValueError:
            continue
        queue = data if isinstance(data, list) else [data]
        while queue:
            node = queue.pop(0)
            if not isinstance(node, dict):
                continue
            queue += node.get("@graph", [])
            if "Event" in str(node.get("@type", "")) and node.get("description"):
                text = BeautifulSoup(str(node["description"]), "html.parser").get_text(" ")
                if len(text_of(text)) > 150:
                    return text_of(text)[:MAX_DETAILS]
    for tag in soup(["script", "style", "nav", "header", "footer", "form", "aside"]):
        tag.decompose()
    paragraphs, length = [], 0
    for p in (soup.find("main") or soup.find("article") or soup).find_all("p"):
        text = text_of(p.get_text(" "))
        if len(text) < 80 or re.search(r"cookie|privacy|all rights reserved", text, re.I):
            continue
        if length + len(text) > MAX_DETAILS:
            break
        paragraphs.append(text)
        length += len(text)
    if paragraphs:
        return "\n\n".join(paragraphs)
    for attrs in ({"property": "og:description"}, {"name": "description"}):
        tag = soup.find("meta", attrs=attrs)
        if tag and tag.get("content"):
            return text_of(tag["content"])[:MAX_DETAILS]
    return ""


def add_details(item):
    link = item["link"]
    if item["details"] or not link.startswith("http") or re.search(r"linkedin\.com|kcsi\.uk", link):
        return
    try:
        r = requests.get(link, headers=HEADERS, timeout=TIMEOUT)
        if r.ok and "html" in r.headers.get("content-type", ""):
            item["details"] = describe(BeautifulSoup(r.content, "html.parser"))
    except Exception as e:
        print(f"  no details from {link}: {e}")


# ── What is already known ────────────────────────────────────────────────────
def sheet_url(gid):
    return f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/export?format=csv&gid={gid}"


def as_day(value):
    when = pd.to_datetime(text_of(value) or None, errors="coerce")
    return "" if pd.isna(when) else when.date().isoformat()


def sheet_rows():
    """Every entry already in the sheet as (kind, name, link, day)."""
    rows = []
    for kind, gids in SHEET_TABS.items():
        for gid in gids:
            df = pd.read_csv(sheet_url(gid))
            df.columns = [c.strip() for c in df.columns]
            df = df.rename(columns={"Event name": "name", "event_name": "name", "conference_name": "name",
                                    "Link to the event": "link", "Date of event": "date",
                                    "deadline": "date"})
            for row in df.to_dict("records"):
                rows.append((kind, normalise(row.get("name")), clean_link(row.get("link")),
                             as_day(row.get("date"))))
    return rows


def is_known(item, rows) -> bool:
    name, link, day = normalise(item["name"]), clean_link(item["link"]), item["date"]
    for kind, other_name, other_link, other_day in rows:
        if kind != item["kind"]:
            continue
        same_day = day == other_day
        # series often share one link, so a link only counts on the same day
        if same_day and link and link == other_link:
            return True
        if (same_day or kind != "Event") and name and other_name and (
                name == other_name or (same_day and fuzz.partial_ratio(name, other_name) >= 90)):
            return True
    return False


def is_over(item, today) -> bool:
    last = item.get("date_end") or item.get("date")
    return bool(last) and str(last) < today.isoformat()


def key_of(item) -> str:
    """Stays the same from run to run, so a dismissal sticks."""
    return f"{text_of(item['kind'])}|{normalise(item['name'])}|{text_of(item['date'])}"


# ── The run ──────────────────────────────────────────────────────────────────
def main():
    today = date.today()
    sources = pd.read_csv(SOURCES).to_dict("records")
    found, failed, worked = [], [], set()
    for source in sources:
        print(source["name"])
        try:
            found += READERS[source["type"]](source, today)
            worked.add(source["name"])
        except Exception as e:
            print(f"  FAILED: {e}")
            failed.append(source["name"])

    months = [m for m in re.split(r"[\s,]+", os.environ.get("PAST_DIGEST", "").lower()) if m]
    for month in months:
        for source in (s for s in sources if s["type"] == "kcsi"):
            try:
                found = from_past_digest(source, month) + found     # first, so they keep the mark
            except Exception as e:
                print(f"  FAILED: {e}")
                failed.append(month)

    known = sheet_rows()
    try:
        old = pd.read_csv(RESULTS, dtype=str).fillna("").to_dict("records")
    except (FileNotFoundError, pd.errors.EmptyDataError):
        old = []
    before = {key_of(o): o for o in old}
    # Keep earlier finds that are still to come: a digest drops out after its month.
    keep, seen = [], []
    for item in found + old:
        previous = before.get(key_of(item))
        if previous and previous.get("past"):              # asked for in an earlier run
            item["past"] = previous["past"]
        over = is_over(item, today) and not item.get("past")
        if not item["name"] or over or is_known(item, known):
            continue
        if is_known(item, seen):                            # listed twice
            continue
        seen.append((item["kind"], normalise(item["name"]), clean_link(item["link"]), item["date"]))
        if previous:                                        # no need to fetch again
            item["details"] = item["details"] or previous["details"]
            item["found_at"] = previous["found_at"]
        else:
            add_details(item)
        keep.append(item)

    table = pd.DataFrame(keep, columns=COLUMNS).sort_values(["kind", "date"])
    table.to_csv(RESULTS, index=False)
    print(f"{len(table)} to review: {table['kind'].value_counts().to_dict()}")
    if failed:
        print("Could not read: " + ", ".join(failed))
        sys.exit(1)                                         # so GitHub reports it


if __name__ == "__main__":
    main()
