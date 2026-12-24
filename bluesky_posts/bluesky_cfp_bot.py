"""Share new calls for papers on Bluesky and LinkedIn.

Runs daily from .github/workflows/post_cfp.yml. It reads the two call-for-papers
sheets that the Events page uses, and every open call (deadline today or later)
that hasn't been shared yet is:

  * posted to Bluesky (@intelarchive.io), and
  * added to feeds/cfp.xml, which Zapier watches to post it on the
    IntelArchive LinkedIn page.

Each call is shared once. What has been shared is remembered in
bluesky_posts/last_posted_cfps.json, keyed by the call's link (or by name and
deadline when there is no link), so editing a call or extending its deadline
doesn't post it again.

Set DRY_RUN=1 to print what would be shared without posting or saving anything.
"""
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import format_datetime
from urllib.parse import quote

import pandas as pd
import requests
from bs4 import BeautifulSoup

SHEET_ID = "10ezNUOUpzBayqIMJWuS_zsvwklxP49zlfBWsiJI6aqI"
CFP_GIDS = ["135096406", "1589739166"]          # same two sheets as the Events page
STATE_FILE = "bluesky_posts/last_posted_cfps.json"
FEED_FILE = "feeds/cfp.xml"
FEED_TITLE = "IntelArchive calls for papers"
EVENTS_URL = "https://intelligence.streamlit.app/Events"
CARD_IMAGE_URL = ("https://raw.githubusercontent.com/yusufaliozkan/zotero-intelligence-bibliography/"
                  "main/images/03_social/IntelArchive_Digital_OG.png")
HASHTAGS = ["IntelligenceStudies", "CallForPapers"]
MAX_PER_RUN = int(os.getenv("MAX_PER_RUN", "5"))   # safety limit, so a sheet mistake can't flood the feeds
MAX_FEED_ITEMS = 30
TIMEOUT = 15
DRY_RUN = os.getenv("DRY_RUN", "").lower() in ("1", "true", "yes")


# ── Reading the sheets ───────────────────────────────────────────────────────
def sheet_url(gid):
    return f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/export?format=csv&gid={gid}"


def clean(x) -> str:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return ""
    return re.sub(r"\s+", " ", str(x)).strip()


def parse_deadline(value):
    text = clean(value)
    if not text:
        return pd.NaT
    for fmt in ("%m/%d/%Y", "%Y-%m-%d", "%d %B %Y", "%d %b %Y"):
        try:
            return pd.Timestamp(datetime.strptime(text, fmt))
        except ValueError:
            pass
    return pd.to_datetime(text, errors="coerce", dayfirst=True)


def call_key(row) -> str:
    link = clean(row.get("link")).lower().rstrip("/")
    link = re.sub(r"^https?://(www\.)?", "", link)
    if link:
        return link
    return f"{clean(row.get('name')).lower()}|{row['deadline'].date()}"


def open_calls() -> pd.DataFrame:
    frames = []
    for gid in CFP_GIDS:
        df = pd.read_csv(sheet_url(gid))
        df.columns = [c.strip() for c in df.columns]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    for col in ("name", "organiser", "link", "details"):
        df[col] = df[col].map(clean) if col in df.columns else ""
    df["deadline"] = df["deadline"].map(parse_deadline)
    df = df[(df["name"] != "") & df["deadline"].notna()]
    today = pd.Timestamp.now(tz="Europe/London").normalize().tz_localize(None)
    df = df[df["deadline"] >= today].copy()
    df["key"] = df.apply(call_key, axis=1)
    df = df.drop_duplicates(subset="key", keep="first")
    return df.sort_values("deadline").reset_index(drop=True)


# ── Remembering what was shared ──────────────────────────────────────────────
def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE) as f:
            state = json.load(f)
    else:
        state = {}
    state.setdefault("bluesky", [])
    state.setdefault("linkedin_feed", [])
    return state


def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)
        f.write("\n")


# ── Text ─────────────────────────────────────────────────────────────────────
def deadline_text(d) -> str:
    return f"{d.day} {d.strftime('%B %Y')}"


def shorten(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit - 1].rstrip(" ,;:-") + "…"


def bluesky_text(row):
    """Return (text, link_text). Bluesky allows 300 characters."""
    link_text = "Read the call →" if row["link"] else "More calls for papers →"
    tags = " ".join(f"#{t}" for t in HASHTAGS)
    org = f"{row['organiser']}\n" if row["organiser"] else ""
    fixed = f"📢 Call for papers\n\n\n{org}🗓️ Deadline: {deadline_text(row['deadline'])}\n\n{link_text}\n\n{tags}"
    name = shorten(row["name"], 300 - len(fixed))
    text = f"📢 Call for papers\n\n{name}\n{org}🗓️ Deadline: {deadline_text(row['deadline'])}\n\n{link_text}\n\n{tags}"
    if len(text) > 300:                       # a very long organiser name
        org = shorten(row["organiser"], 80) + "\n" if row["organiser"] else ""
        fixed = f"📢 Call for papers\n\n\n{org}🗓️ Deadline: {deadline_text(row['deadline'])}\n\n{link_text}\n\n{tags}"
        name = shorten(row["name"], 300 - len(fixed))
        text = f"📢 Call for papers\n\n{name}\n{org}🗓️ Deadline: {deadline_text(row['deadline'])}\n\n{link_text}\n\n{tags}"
    return text, link_text


def linkedin_text(row) -> str:
    lines = [f"📢 Call for papers: {row['name']}"]
    if row["organiser"]:
        lines.append(row["organiser"])
    lines.append(f"🗓️ Deadline: {deadline_text(row['deadline'])}")
    details = row["details"]
    if details and details.lower() != "no details":
        lines += ["", shorten(details, 600)]
    if row["link"]:
        lines += ["", f"Full call: {row['link']}"]
    lines += ["", f"More calls for papers, conferences and events on IntelArchive: {EVENTS_URL}",
              "", " ".join(f"#{t}" for t in HASHTAGS + ["IntelligenceHistory", "NationalSecurity"])]
    return "\n".join(lines)


# ── Bluesky ──────────────────────────────────────────────────────────────────
def byte_span(text: str, part: str):
    b = text.encode("utf-8")
    start = b.index(part.encode("utf-8"))
    return {"byteStart": start, "byteEnd": start + len(part.encode("utf-8"))}


def facets_for(text: str, link_text: str, url: str):
    facets = [{"index": byte_span(text, link_text),
               "features": [{"$type": "app.bsky.richtext.facet#link", "uri": url}]}]
    for tag in HASHTAGS:
        facets.append({"index": byte_span(text, f"#{tag}"),
                       "features": [{"$type": "app.bsky.richtext.facet#tag", "tag": tag}]})
    return facets


def page_preview(url: str) -> dict:
    """Title, description and image from the call's own page, if it can be read."""
    try:
        r = requests.get(quote(url, safe=":/?&=#%+~,;@!$'()*"), timeout=TIMEOUT,
                         headers={"User-Agent": "Mozilla/5.0 (IntelArchive bot)"})
        soup = BeautifulSoup(r.text, "html.parser")

        def meta(prop):
            tag = soup.find("meta", property=prop) or soup.find("meta", attrs={"name": prop})
            return clean(tag.get("content")) if tag and tag.get("content") else ""
        image = meta("og:image")
        if image.startswith("//"):
            image = "https:" + image
        return {"title": meta("og:title"), "description": meta("og:description"),
                "image": image if image.startswith("http") else ""}
    except Exception as e:
        print(f"  Could not read the call's page for a preview: {e}")
        return {}


def upload_thumb(client, image_url: str):
    for src in (image_url, CARD_IMAGE_URL):
        if not src:
            continue
        try:
            img = requests.get(src, timeout=TIMEOUT)
            img.raise_for_status()
            if len(img.content) > 950_000:     # Bluesky's image limit is about 1 MB
                continue
            return client.upload_blob(img.content)["blob"]
        except Exception as e:
            print(f"  Could not use image {src}: {e}")
    return None


def link_card(client, row, url: str):
    preview = page_preview(url) if row["link"] else {}
    description = preview.get("description") or (
        f"{row['organiser']} · Deadline: {deadline_text(row['deadline'])}" if row["organiser"]
        else f"Deadline: {deadline_text(row['deadline'])}")
    return {
        "$type": "app.bsky.embed.external",
        "external": {
            "uri": url,
            "title": shorten(preview.get("title") or row["name"], 300),
            "description": shorten(description, 300),
            "thumb": upload_thumb(client, preview.get("image", "")),
        },
    }


def post_to_bluesky(client, row):
    url = row["link"] or EVENTS_URL
    text, link_text = bluesky_text(row)
    client.send_post(text=text, facets=facets_for(text, link_text, url),
                     embed=link_card(client, row, url))


# ── LinkedIn feed (read by Zapier) ───────────────────────────────────────────
def new_feed():
    rss = ET.Element("rss", version="2.0")
    ch = ET.SubElement(rss, "channel")
    ET.SubElement(ch, "title").text = FEED_TITLE
    ET.SubElement(ch, "link").text = EVENTS_URL
    ET.SubElement(ch, "description").text = (
        "New calls for papers in intelligence studies, shared by IntelArchive.")
    ET.SubElement(ch, "language").text = "en-gb"
    return rss


def add_to_feed(row):
    rss = ET.parse(FEED_FILE).getroot() if os.path.exists(FEED_FILE) else new_feed()
    ch = rss.find("channel")
    guid = f"cfp:{row['key']}"
    if any(g.text == guid for g in ch.iter("guid")):
        return
    now = format_datetime(datetime.now(timezone.utc))
    item = ET.Element("item")
    ET.SubElement(item, "title").text = f"Call for papers: {row['name']}"
    ET.SubElement(item, "link").text = row["link"] or EVENTS_URL
    ET.SubElement(item, "description").text = linkedin_text(row)
    ET.SubElement(item, "guid", isPermaLink="false").text = guid
    ET.SubElement(item, "pubDate").text = now
    items = ch.findall("item")
    ch.insert(list(ch).index(items[0]) if items else len(ch), item)   # newest first
    for old in ch.findall("item")[MAX_FEED_ITEMS:]:
        ch.remove(old)
    lbd = ch.find("lastBuildDate")
    if lbd is None:
        lbd = ET.SubElement(ch, "lastBuildDate")
    lbd.text = now
    os.makedirs(os.path.dirname(FEED_FILE), exist_ok=True)
    ET.indent(rss)
    ET.ElementTree(rss).write(FEED_FILE, encoding="utf-8", xml_declaration=True)


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    calls = open_calls()
    state = load_state()
    print(f"Open calls for papers: {len(calls)}")

    todo_bsky = calls[~calls["key"].isin(state["bluesky"])].head(MAX_PER_RUN)
    todo_feed = calls[~calls["key"].isin(state["linkedin_feed"])].head(MAX_PER_RUN)
    if todo_bsky.empty and todo_feed.empty:
        print("Nothing new to share.")
        return

    if DRY_RUN:
        for _, row in todo_bsky.iterrows():
            print("\n── Bluesky ──\n" + bluesky_text(row)[0])
        for _, row in todo_feed.iterrows():
            print("\n── LinkedIn ──\n" + linkedin_text(row))
        print("\nDry run: nothing posted or saved.")
        return

    for _, row in todo_feed.iterrows():
        add_to_feed(row)
        state["linkedin_feed"].append(row["key"])
        print(f"Added to LinkedIn feed: {row['name']}")
    save_state(state)

    if not todo_bsky.empty:
        from atproto import Client
        client = Client(base_url="https://bsky.social")
        client.login("intelarchive.io", os.getenv("BLUESKY_PASSWORD"))
        for _, row in todo_bsky.iterrows():
            try:
                post_to_bluesky(client, row)
                state["bluesky"].append(row["key"])
                save_state(state)
                print(f"Posted to Bluesky: {row['name']}")
                time.sleep(5)
            except Exception as e:
                print(f"Failed to post to Bluesky ({row['name']}): {e}. Will try again next run.")


if __name__ == "__main__":
    main()
