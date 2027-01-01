"""Publish the IntelArchive data files to Zenodo as a new version of the dataset.

The CSV files come from this repository and the events / calls-for-papers sheets
from Google Sheets. A published Zenodo version cannot be withdrawn by this script
(or easily at all), so every file is checked before anything is uploaded.

MODE  check    download and check the files, change nothing (no token needed)
      draft    also build the new version on Zenodo, for you to review and publish
      publish  build it and publish it
FORCE true     carry on even if a file has shrunk a lot since the last version
"""
import datetime
import hashlib
import io
import os
import re
import smtplib
import sys
import time
from email.message import EmailMessage
from urllib.parse import quote

import pandas as pd
import requests

ZENODO = os.environ.get("ZENODO_URL", "https://zenodo.org")
RECORD_ID = "20291777"          # any version of the dataset; the newest is looked up each time
SHEET_ID = "10ezNUOUpzBayqIMJWuS_zsvwklxP49zlfBWsiJI6aqI"
REPO_FILES = ["all_items.csv", "all_items_duplicated.csv", "book_reviews.csv", "citations.csv"]
SHEETS = {                      # file name on Zenodo: sheet tab (the gid in its address)
    "events_database - events_v1.csv": "0",
    "events_database - events_v2.csv": "1941981997",
    "events_database - conferences.csv": "939232836",
    "events_database - conferences_v2.csv": "312814443",
    "events_database - cfps.csv": "135096406",
    "events_database - cfps_v2.csv": "1589739166",
}
# Zenodo's firewall can refuse (403, "unusual traffic") scripts that do not say who they are
USER_AGENT = "IntelArchive-Publisher/1.0 (+https://github.com/yusufaliozkan/zotero-intelligence-bibliography)"
SMALLEST_ALLOWED = 0.8          # compared with the same file in the last version
# Without this, Zenodo describes a record in its old format. Saving that back empties the
# resource type, creators and other fields, and the record then cannot be published.
RDM = {"Accept": "application/vnd.inveniordm.v1+json"}


class Stop(Exception):
    pass


def call(method, url, token=None, expect=(200, 201, 202, 204), **kwargs):
    headers = {"User-Agent": USER_AGENT, **kwargs.pop("headers", {})}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    for attempt in range(1, 4):
        try:
            r = requests.request(method, url, headers=headers, timeout=180, **kwargs)
        except requests.exceptions.RequestException as e:
            if attempt == 3:
                raise Stop(f"{method} {url} failed: {e}")
        else:
            if r.status_code in expect:
                return r
            if r.status_code < 500 and r.status_code != 429 or attempt == 3:
                raise Stop(f"{method} {url} gave {r.status_code}: {r.text[:300]}")
        time.sleep(10 * attempt)


def notify(subject, text):
    """Email NOTIFY_EMAIL about the run. A mail problem never fails the run itself."""
    env = {k: os.environ.get(k, "").strip() for k in
           ("NOTIFY_EMAIL", "SMTP_SERVER", "SMTP_PORT", "SMTP_USER", "SMTP_PASSWORD", "DIGEST_FROM")}
    missing = [k for k, v in env.items() if not v and k != "DIGEST_FROM"]
    if missing:
        print(f"No email sent: {', '.join(missing)} not set.")
        return
    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = f"IntelArchive <{env['DIGEST_FROM'] or env['SMTP_USER']}>"
    message["To"] = env["NOTIFY_EMAIL"]
    message.set_content(text)
    try:
        with smtplib.SMTP(env["SMTP_SERVER"], int(env["SMTP_PORT"]), timeout=60) as server:
            server.starttls()
            server.login(env["SMTP_USER"], env["SMTP_PASSWORD"])
            server.send_message(message)
        print("Email notification sent.")
    except Exception as e:
        print(f"The email could not be sent: {e}")


def collect():
    """Every file to be published, as {name: bytes}."""
    files = {}
    for name in REPO_FILES:
        if not os.path.exists(name):
            raise Stop(f"{name} is not in the repository.")
        with open(name, "rb") as f:
            files[name] = f.read()
    for name, gid in SHEETS.items():
        url = f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/export?format=csv&gid={gid}"
        files[name] = call("GET", url).content
    return files


def check(files, previous, force):
    problems = []
    for name, data in files.items():
        if data.lstrip()[:1] == b"<":
            problems.append(f"{name}: got a web page instead of a CSV (is the sheet still shared by link?)")
            continue
        try:
            rows = len(pd.read_csv(io.BytesIO(data), dtype=str))
        except Exception as e:
            problems.append(f"{name}: cannot be read as a CSV ({e})")
            continue
        old = previous.get(name, {}).get("size", 0)
        print(f"  {name}: {rows:,} rows, {len(data) / 1024:,.0f} kB (last version {old / 1024:,.0f} kB)")
        if rows == 0:
            problems.append(f"{name}: has no rows")
        elif len(data) < old * SMALLEST_ALLOWED and not force:
            problems.append(f"{name}: is much smaller than in the last version. "
                            "If that is intended, run again with 'force' ticked.")
    if problems:
        raise Stop("Nothing was sent to Zenodo:\n- " + "\n- ".join(problems))


def next_version(old):
    """The number after `old`, or None if the record has no number of its own."""
    match = re.fullmatch(r"(v?)(\d+)", str(old or "").strip())
    return f"{match[1]}{int(match[2]) + 1}" if match else None


# Entries picked from Zenodo's lists. It adds titles, icons and so on when it shows them,
# but accepts only the id back.
LIST_ENTRIES = {"resource_type", "relation_type", "role", "type", "languages", "rights",
                "affiliations", "subjects", "funder", "award"}


def ids_only(value, key=None):
    """A copy of a record's description without the display details Zenodo adds to it."""
    if isinstance(value, list):
        return [ids_only(v, key) for v in value]
    if not isinstance(value, dict):
        return value
    if key in LIST_ENTRIES and value.get("id"):
        return {"id": value["id"]}
    return {k: ids_only(v, k) for k, v in value.items()}


def send_file(base, name, data, token):
    """Put one file into the draft, replacing whatever is there under that name."""
    there = [e["key"] for e in call("GET", f"{base}/files", token).json().get("entries", [])]
    if name in there:
        call("DELETE", f"{base}/files/{quote(name)}", token)
    call("POST", f"{base}/files", token, json=[{"key": name}])
    call("PUT", f"{base}/files/{quote(name)}/content", token, data=data,
         headers={"Content-Type": "application/octet-stream"})
    done = call("POST", f"{base}/files/{quote(name)}/commit", token).json()
    if done.get("checksum") not in (None, "md5:" + hashlib.md5(data).hexdigest()):
        raise Stop(f"{name} did not arrive intact.")


def upload(latest_id, files, token, publish):
    api = f"{ZENODO}/api/records"
    # Zenodo hands back the same draft if one is already waiting, so reruns are safe
    draft = call("POST", f"{api}/{latest_id}/versions", token).json()
    base = f"{api}/{draft['id']}/draft"

    def draft_files():
        return [e["key"] for e in call("GET", f"{base}/files", token).json().get("entries", [])]

    if not draft_files():       # keep any other files you added to the record by hand
        call("POST", f"{base}/actions/files-import", token)
    for name, data in files.items():
        for attempt in range(1, 5):
            try:
                send_file(base, name, data, token)
                break
            except Stop as e:
                if attempt == 4:
                    raise
                print(f"  {name} did not go through (attempt {attempt}), trying again: {e}")
                time.sleep(15 * attempt)
        print(f"  uploaded {name}")

    # Look at the whole draft once more before going any further
    stored = {e["key"]: e.get("checksum") for e in call("GET", f"{base}/files", token).json().get("entries", [])}
    wrong = [n for n, d in files.items() if stored.get(n) != "md5:" + hashlib.md5(d).hexdigest()]
    if wrong:
        raise Stop(f"Not published. These files are missing or incomplete in the draft: {', '.join(wrong)}. Run again.")

    # Copy the description from the last published version, changing only the date and version
    # number. Taking it from there (not from the draft) also repairs a draft that lost fields.
    last = call("GET", f"{api}/{latest_id}", token, headers=RDM).json()
    current = call("GET", base, token, headers=RDM).json()
    body = {"metadata": ids_only(last["metadata"]), "custom_fields": last.get("custom_fields", {}),
            "access": {k: v for k, v in last.get("access", {}).items() if k in ("record", "files", "embargo")},
            "pids": current.get("pids", {}),      # keeps a DOI already reserved for the draft
            "files": {"enabled": True}}
    body["metadata"]["publication_date"] = datetime.date.today().isoformat()
    version = next_version(body["metadata"].get("version"))
    if version:
        body["metadata"]["version"] = version
    edit_by_hand = (f"All the files are in the draft, but its description could not be saved. Open "
                    f"{ZENODO}/uploads/{draft['id']}, fill in what is missing and press Publish.")
    try:
        saved = call("PUT", base, token, json=body, headers=RDM).json()
    except Stop as e:
        raise Stop(f"{edit_by_hand}\n{e}")
    if saved.get("errors"):       # Zenodo saves a faulty draft without complaint, and lists the faults
        raise Stop(f"{edit_by_hand}\n{saved['errors']}")

    if not publish:
        print(f"\nThe draft is ready. Review it and press Publish:\n"
              f"{ZENODO}/uploads/{draft['id']}")
        notify("IntelArchive: a Zenodo draft is waiting for you",
               f"Review it and press Publish:\n{ZENODO}/uploads/{draft['id']}")
        return
    published = call("POST", f"{base}/actions/publish", token).json()
    doi = published.get("pids", {}).get("doi", {}).get("identifier", "")
    print(f"\nPublished: {ZENODO}/records/{published['id']} {doi}")
    notify("IntelArchive: a new dataset version is on Zenodo",
           f"It is now available:\n{ZENODO}/records/{published['id']}\n"
           + (f"https://doi.org/{doi}\n" if doi else "")
           + "\nFiles:\n" + "\n".join(f"- {name}" for name in files))


def main():
    mode = os.environ.get("MODE", "check")
    force = os.environ.get("FORCE", "").lower() == "true"
    token = os.environ.get("ZENODO_TOKEN", "").strip()
    if mode not in ("check", "draft", "publish"):
        raise Stop(f"Unknown MODE '{mode}'.")
    if mode != "check" and not token:
        raise Stop("The ZENODO_TOKEN secret is missing.")

    latest = call("GET", f"{ZENODO}/api/records/{RECORD_ID}/versions/latest").json()
    entries = call("GET", f"{ZENODO}/api/records/{latest['id']}/files").json()["entries"]
    previous = {e["key"]: e for e in entries}
    print(f"Latest version on Zenodo: record {latest['id']}")

    files = collect()
    check(files, previous, force)
    changed = [n for n, d in files.items()
               if previous.get(n, {}).get("checksum") != "md5:" + hashlib.md5(d).hexdigest()]
    if not changed:
        print("\nNothing has changed since the last version, so no new one is needed.")
        return
    print(f"\nChanged since the last version: {', '.join(changed)}")
    if mode == "check":
        print("Check only: nothing was sent to Zenodo.")
        return
    upload(latest["id"], files, token, publish=mode == "publish")


if __name__ == "__main__":
    try:
        main()
    except Stop as e:
        if os.environ.get("MODE") == "publish":
            notify("IntelArchive: the Zenodo update failed", str(e))
        sys.exit(str(e))
