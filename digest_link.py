"""Find this week's digest on Google Groups and save its link.

Runs after send_digest.py. send_digest.py sets the email's Message-ID itself and
saves it in digest_post.json. Google Groups can look up an archived message at
https://groups.google.com/d/msgid/<group>/<Message-ID>. Once the message is
archived, that page names the real thread, e.g.
https://groups.google.com/g/intelarchive/c/3AxMORgJQSQ/m/4gYd86kJBQAJ
and we save the clean thread link https://groups.google.com/g/intelarchive/c/3AxMORgJQSQ

Before the message is archived, Google returns a placeholder page that still
loads (HTTP 200) but shows "conversation cannot be found", so we only accept
the answer once a real thread ID appears.
"""
import json
import os
import re
import time
from urllib.parse import quote

import requests

GROUP = "intelarchive"
GROUP_URL = f"https://groups.google.com/g/{GROUP}"
HANDOFF_FILE = "digest_post.json"
FIRST_WAIT = 3 * 60        # give Google Groups a few minutes to archive the email
CHECK_ATTEMPTS = 10        # then check every 3 minutes, up to ~30 minutes in total
CHECK_INTERVAL = 3 * 60
TIMEOUT = 20

# A real thread link: /g/intelarchive/c/<thread id>/m/<message id>.
# Thread IDs are short codes like 3AxMORgJQSQ (never an email-style ID with "@").
THREAD_RE = re.compile(
    r"groups\.google\.com/g/" + re.escape(GROUP) + r"/c/([A-Za-z0-9_-]{6,30})/m/[A-Za-z0-9_-]+"
)


CANONICAL_RE = re.compile(r'<link[^>]*rel="canonical"[^>]*>', re.I)


def thread_link_from(text: str):
    m = THREAD_RE.search(text or "")
    return f"{GROUP_URL}/c/{m.group(1)}" if m else None


def canonical_of(html: str) -> str:
    """The page's own canonical address (ignores links to other threads on the page)."""
    tag = CANONICAL_RE.search(html or "")
    href = re.search(r'href="([^"]+)"', tag.group(0)) if tag else None
    return href.group(1) if href else ""


def find_link(message_id: str) -> str:
    url = f"https://groups.google.com/d/msgid/{GROUP}/{quote(message_id, safe='')}"
    print(f"Waiting {FIRST_WAIT // 60} minutes for Google Groups to archive the digest...")
    time.sleep(FIRST_WAIT)
    for attempt in range(1, CHECK_ATTEMPTS + 1):
        try:
            r = requests.get(url, timeout=TIMEOUT, allow_redirects=True,
                             headers={"User-Agent": "Mozilla/5.0 (compatible; IntelArchiveBot/1.0)"})
            link = thread_link_from(r.url) or thread_link_from(canonical_of(r.text))
            if r.status_code == 200 and link:
                print(f"Digest archived: {link}")
                return link
            print(f"Attempt {attempt}: not archived yet (HTTP {r.status_code})")
        except requests.RequestException as e:
            print(f"Attempt {attempt}: {e}")
        if attempt < CHECK_ATTEMPTS:
            time.sleep(CHECK_INTERVAL)
    print("Could not find the archived digest; using the group page instead.")
    return GROUP_URL


def main():
    if not os.path.exists(HANDOFF_FILE):
        print("No digest was sent this run.")
        return
    with open(HANDOFF_FILE) as f:
        info = json.load(f)
    info["link"] = find_link(info["message_id"])
    with open(HANDOFF_FILE, "w") as f:
        json.dump(info, f, indent=2)
    print(f"Digest link: {info['link']}")


if __name__ == "__main__":
    main()
