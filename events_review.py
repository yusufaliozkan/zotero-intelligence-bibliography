"""The Events tab of Item monitoring: check what was found, then add it to the
Google Sheet that the Events page reads, or dismiss it.

Needs a Google service account in the app's secrets as [gcp_service_account],
with edit access to the sheet. (Not under [connections.gsheets]: that would change
how every page reads the sheet.)
"""
import base64
import io
from datetime import date, datetime
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import streamlit as st

import events_search as es
import zotero_add as za

DISMISSED = "dismissed_events.csv"
VENUES = ["In person event", "Online event", "Hybrid event"]


def secret(name):
    try:
        return st.secrets.get(name)
    except Exception:
        return None


# ── Writing to the Google Sheet ──────────────────────────────────────────────
def us_date(d: date) -> str:
    return f"{d.month}/{d.day}/{d.year}"


def sheet_values(entry, now) -> dict:
    """Column heading -> value, for the form tab of this kind of entry."""
    stamp = f"{us_date(now)} {now.hour}:{now:%M:%S}"
    common = {"Timestamp": stamp, "details": entry["details"], "Details": entry["details"]}
    if entry["kind"] == "Event":
        return {**common, "Event name": entry["name"], "Event organiser": entry["organiser"],
                "Link to the event": entry["link"], "Date of event": us_date(entry["date"]),
                "Event venue": entry["venue"]}
    if entry["kind"] == "Conference":
        return {**common, "conference_name": entry["name"], "organiser": entry["organiser"],
                "link": entry["link"], "date": us_date(entry["date"]),
                "date_end": us_date(entry["date_end"]), "venue": entry["venue"],
                "location": entry["location"]}
    return {**common, "name": entry["name"], "organiser": entry["organiser"], "link": entry["link"],
            "deadline": us_date(entry["date"])}


def as_text(value) -> str:
    """Stop text from a web page being run as a spreadsheet formula."""
    return "'" + value if value.startswith(("=", "+", "-", "@")) else value


def open_tab(kind):
    import gspread
    account = gspread.service_account_from_dict(dict(st.secrets["gcp_service_account"]))
    return account.open_by_key(es.SHEET_ID).get_worksheet_by_id(int(es.SHEET_TABS[kind][0]))


def add_to_sheet(*entries):
    """Add entries of one kind to its tab, in a single request."""
    tab = open_tab(entries[0]["kind"])
    headings = [h.strip() for h in tab.row_values(1)]
    now = datetime.now(ZoneInfo("Europe/London"))
    rows = [sheet_values(entry, now) for entry in entries]
    values = rows[0]
    missing = [h for h in values if h not in headings and h.lower() != "details"]
    if missing:
        raise ValueError(f"The sheet tab has no column called: {', '.join(missing)}")
    tab.append_rows([[as_text(str(row.get(h, ""))) for h in headings] for row in rows], table_range="A1",
                    value_input_option="USER_ENTERED", insert_data_option="INSERT_ROWS")


def problem(entry) -> str:
    """Why this entry cannot be added yet, or nothing."""
    if not entry["name"].strip() or not entry["date"] or not entry["link"].strip():
        return "the name, link and date are needed"
    if entry["kind"] == "Conference" and (not entry["date_end"] or entry["date_end"] < entry["date"]):
        return "the last day cannot be before the first day"
    return ""


def add_all(entries):
    """Add every complete entry that is not in the sheet by now. entries: [(key, entry)]."""
    try:
        known = es.sheet_rows()                  # a fresh read, not the cached one
        ready, skipped, there = [], [], []
        for key, entry in entries:
            if problem(entry):
                skipped.append(f"{entry['name']} ({problem(entry)})")
            elif es.is_known({**entry, "date": entry["date"].isoformat()}, known):
                there.append(key)
            else:
                ready.append((key, entry))
        if ready:
            add_to_sheet(*(entry for _, entry in ready))
    except Exception as e:
        st.error(f"Could not add to the sheet: {type(e).__name__} {e}")
        return
    st.session_state.setdefault("ev_added", set()).update([k for k, _ in ready] + there)
    st.session_state["ev_round"] = st.session_state.get("ev_round", 0) + 1     # unticks the boxes
    sheet_rows.clear()
    message = f"Added {len(ready)} to the sheet. The Events page shows them within an hour."
    if there:
        message += f" Already in the sheet: {len(there)}."
    if skipped:
        message += " Not added: " + "; ".join(skipped) + "."
    finish("warning" if skipped else "success", message)


# ── Dismissed entries (kept in the repository) ───────────────────────────────
def change_dismissed(change):
    token, repo = str(secret("github_token") or "").strip(), str(secret("github_repo") or "").strip()
    if not token or not repo:
        raise ValueError("The app's secrets need `github_token` and `github_repo` to save this.")
    url = f"https://api.github.com/repos/{repo}/contents/{DISMISSED}"
    headers = {**za.HEADERS, "Authorization": f"token {token}"}
    for _ in range(3):
        r = requests.get(url, headers=headers, timeout=za.TIMEOUT)
        if r.status_code not in (200, 404):
            raise ValueError(f"Could not read {DISMISSED} from GitHub ({r.status_code}).")
        sha = r.json().get("sha") if r.status_code == 200 else None
        text = base64.b64decode(r.json()["content"]).decode("utf-8") if sha else ""
        table = pd.read_csv(io.StringIO(text), dtype=str) if text.strip() else \
            pd.DataFrame(columns=["key", "name", "dismissed_at"])
        table = change(table)
        body = {"message": f"Update {DISMISSED} from Item monitoring",
                "content": base64.b64encode(table.to_csv(index=False).encode("utf-8")).decode("ascii")}
        if sha:
            body["sha"] = sha
        saved = requests.put(url, headers=headers, json=body, timeout=za.TIMEOUT)
        if saved.status_code in (200, 201):
            st.session_state["ev_dismissed"] = table
            return
        if saved.status_code != 409:
            raise ValueError(f"GitHub did not save the change ({saved.status_code}).")
    raise ValueError("GitHub is busy. Please try again.")


def dismissed_table() -> pd.DataFrame:
    if "ev_dismissed" not in st.session_state:
        table = za.read_repo_csv(DISMISSED)
        st.session_state["ev_dismissed"] = table if "key" in table else \
            pd.DataFrame(columns=["key", "name", "dismissed_at"])
    return st.session_state["ev_dismissed"]


@st.cache_data(ttl=600, show_spinner=False)
def sheet_rows():
    return es.sheet_rows()


# ── The screen ───────────────────────────────────────────────────────────────
def finish(kind, message):
    st.session_state["ev_message"] = (kind, message)
    st.rerun(scope="fragment")


def day(value):
    when = pd.to_datetime(value or None, errors="coerce")
    return None if pd.isna(when) else when.date()


def entry_form(row, key, can_write):
    kind = row["kind"]
    entry = {"kind": kind}
    entry["name"] = st.text_input("Name", row["name"], key=f"ev_name_{key}")
    entry["organiser"] = st.text_input("Organiser", row["organiser"], key=f"ev_org_{key}")
    entry["link"] = st.text_input("Link", row["link"], key=f"ev_link_{key}")
    if row["link"].startswith("http"):
        st.markdown(f"[Open the page]({row['link']})")
    left, right = st.columns(2)
    label = {"Event": "Date", "Conference": "First day", "Call for papers": "Deadline"}[kind]
    entry["date"] = left.date_input(label, day(row["date"]), format="DD/MM/YYYY", key=f"ev_date_{key}")
    if kind == "Conference":
        entry["date_end"] = right.date_input("Last day", day(row["date_end"]) or day(row["date"]),
                                             format="DD/MM/YYYY", key=f"ev_end_{key}")
    if kind != "Call for papers":
        entry["venue"] = st.selectbox("Venue", VENUES,
                                      index=VENUES.index(row["venue"]) if row["venue"] in VENUES else 0,
                                      key=f"ev_venue_{key}")
    if kind == "Conference":
        entry["location"] = st.text_input("Location", row["location"], key=f"ev_place_{key}")
    elif kind == "Event" and row["location"]:
        st.caption(f"Place given by the source: {row['location']}")
    entry["details"] = st.text_area("Details", row["details"], height=220, key=f"ev_details_{key}").strip()

    add, dismiss = st.columns(2)
    if add.button("Add to the Events page", type="primary", key=f"ev_add_{key}", disabled=not can_write):
        if problem(entry):
            st.error(f"Not added: {problem(entry)}.")
        else:
            try:
                add_to_sheet(entry)
            except Exception as e:
                st.error(f"Could not add to the sheet: {type(e).__name__} {e}")
            else:
                st.session_state.setdefault("ev_added", set()).add(key)
                sheet_rows.clear()
                finish("success", f"Added “{entry['name']}” to the sheet. "
                                  "The Events page shows it within an hour.")
    if dismiss.button("Dismiss", key=f"ev_dismiss_{key}"):
        new = {"key": key, "name": row["name"], "dismissed_at": datetime.now().isoformat()}
        try:
            change_dismissed(lambda t: pd.concat([t[t["key"] != key], pd.DataFrame([new])],
                                                 ignore_index=True))
        except Exception as e:
            st.error(f"Could not dismiss: {e}")
        else:
            st.session_state["ev_undo"] = key
            finish("success", f"Dismissed “{row['name']}”.")
    return entry


@st.fragment
def render():
    st.subheader("Events, conferences and calls for papers", anchor=False)
    can_write = secret("gcp_service_account") is not None
    if not can_write:
        st.warning("To add entries, put the Google service account in the app's secrets as "
                   "`[gcp_service_account]`. You can still review and dismiss.")
    with st.container():                    # fixed place, so open items do not snap shut
        message = st.session_state.pop("ev_message", None)
        if message:
            getattr(st, message[0])(message[1])
        if st.session_state.get("ev_undo") and st.button("Undo last dismissal", key="ev_undo_button"):
            undo = st.session_state.pop("ev_undo")
            try:
                change_dismissed(lambda t: t[t["key"] != undo])
            except Exception as e:
                st.error(f"Could not undo: {e}")
            else:
                st.rerun(scope="fragment")

    table = za.read_repo_csv(es.RESULTS)
    if table.empty:
        st.info("Nothing found yet. Run the “Events search” workflow on GitHub.")
        return
    table = table.fillna("")
    try:
        known = sheet_rows()
    except Exception as e:
        known = []
        st.warning(f"Could not check the sheet for entries already there: {e}")

    today = date.today()
    hidden = set(dismissed_table()["key"]) | st.session_state.get("ev_added", set())
    rows = [r for r in table.to_dict("records")
            if es.key_of(r) not in hidden and (r.get("past") or not es.is_over(r, today))
            and not es.is_known(r, known)]
    st.caption(f"{len(rows)} to review. Dismissed entries, ones already in the sheet and ones "
               "that are over (unless you asked for a past month) are left out. Check the details before adding: they are copied from the organiser's page.")

    for kind, heading in (("Event", "Events"), ("Conference", "Conferences"),
                          ("Call for papers", "Calls for papers")):
        these = sorted((r for r in rows if r["kind"] == kind), key=lambda r: r["date"])
        if not these:
            continue
        st.markdown(f"**{heading} ({len(these)})**")
        if kind == "Call for papers":
            st.caption("Calls added here are also shared automatically on Bluesky and LinkedIn.")
        entries = []
        for row in these:
            when = day(row["date"])
            label = f"{when:%d %b %Y} · {row['name']}" if when else f"Date to check · {row['name']}"
            if es.is_over(row, today):
                label += " (past)"
            with st.expander(label.replace("[", "(").replace("]", ")")):
                st.caption(f"From: {row['source']}")
                if not when:
                    st.caption("The source's date could not be read. Please set it from the page.")
                key = es.key_of(row)
                entries.append((key, entry_form(row, key, can_write)))
        noun = heading.lower()
        sure = st.checkbox(f"I have checked the {noun} and want to add them all",
                           key=f"ev_sure_{kind}_{st.session_state.get('ev_round', 0)}", disabled=not can_write)
        if st.button(f"Add all {noun} ({len(entries)})", key=f"ev_all_{kind}", disabled=not (can_write and sure)):
            add_all(entries)
