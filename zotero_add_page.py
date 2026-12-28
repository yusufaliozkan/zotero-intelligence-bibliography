"""The "Add to Zotero" screen of the Item monitoring admin page."""
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import streamlit as st

import collection_suggest
import zotero_add as za

MAX_AT_ONCE = 20
MAIN_FIELDS = ("title", "thesisType", "creators", "date", "url", "abstractNote")
HIDDEN = ("itemType", "tags", "collections", "relations")


@st.cache_data(ttl=600, show_spinner=False)
def cached_collections():
    return za.collections()


def secret(name):
    try:
        return st.secrets[name]
    except Exception:
        return ""


def authors_to_text(creators):
    lines = []
    for c in creators:
        name = c.get("name") or ", ".join(x for x in (c.get("lastName"), c.get("firstName")) if x)
        role = c.get("creatorType")
        lines.append(f"{name} [{role}]" if role not in ("author", "podcaster") else name)
    return "\n".join(lines)


def text_to_authors(text, item_type):
    default = "podcaster" if item_type == "podcast" else "author"
    creators = []
    for line in str(text).splitlines():
        line, role = line.strip(), default
        if not line:
            continue
        if line.endswith("]") and "[" in line:
            line, role = line[:-1].rsplit("[", 1)
            line, role = line.strip(), role.strip()
        if "," in line:
            creators.append(za.person(line, role))
        else:
            parts = line.split()
            creators.append(za.person(line, role) if len(parts) > 1 else {"creatorType": role, "name": line})
    return creators


def prepare(row):
    """Look up one item. Runs in the background, so no Streamlit calls here."""
    try:
        item, used = za.build_item(row)
    except Exception as e:
        return None, f"Could not prepare “{row['Title'] or row['Link']}”: {e}"
    warning = ""
    try:
        duplicates = za.find_duplicates(item)
    except Exception as e:
        duplicates, warning = [], f"Could not check for duplicates of “{item['title']}”: {e}"
    return {"id": za.new_write_token(), "item": item, "used": used, "duplicates": duplicates,
            "title_in_list": row["Title"], "doi_in_list": row["DOI"]}, warning


def fetch_details(selected):
    rows = [row for _, row in selected.iterrows()]
    results = [None] * len(rows)
    bar = st.progress(0.0, text=f"Looking up {len(rows)} item(s)…")
    with ThreadPoolExecutor(5) as pool:
        waiting = {pool.submit(prepare, row): n for n, row in enumerate(rows)}
        for done, future in enumerate(as_completed(waiting), start=1):
            results[waiting[future]] = future.result()
            bar.progress(done / len(rows), text=f"Looked up {done} of {len(rows)}…")
    bar.empty()
    drafts = []
    for draft, problem in results:
        if problem:
            st.warning(problem)
        if draft:
            drafts.append(draft)
    return drafts


def dismiss_rows(rows):
    """Dismiss the candidates, then redraw without them."""
    try:
        done = za.dismiss(rows, secret("github_token"), secret("github_repo"))
    except za.DismissError as e:
        st.error(str(e))
        return
    except Exception as e:
        st.error(f"Could not dismiss: {e}")
        return
    if not done:
        st.info("Only items from the monitor's list can be dismissed.")
        return
    gone = {za.normalise(d["Title"]) for d in done}
    st.session_state["za_drafts"] = [d for d in st.session_state.get("za_drafts", [])
                                     if za.normalise(d["title_in_list"]) not in gone]
    st.session_state["za_undo"] = done
    st.session_state["za_round"] = st.session_state.get("za_round", 0) + 1     # clears the ticks
    st.session_state["za_messages"] = [("success", f"Dismissed {len(done)} item(s).")]
    st.rerun(scope="fragment")


def edit_draft(draft, names, default_collections):
    """Show one draft; return the edited item, or None if it is left out."""
    item, key = dict(draft["item"]), draft["id"]
    flag = "⚠️ " if draft["duplicates"] else ""
    with st.expander(f"{flag}{item['title'] or item.get('url', 'Untitled')}", expanded=bool(draft["duplicates"])):
        st.caption(f"{item['itemType']} · details from {', '.join(draft['used'])}")
        if draft["duplicates"]:
            st.warning("Possibly already in the library: " + "; ".join(draft["duplicates"]))
        include = st.checkbox("Add this item", value=not draft["duplicates"], key=f"inc_{key}")
        if draft["title_in_list"] and st.button("Dismiss for good", key=f"dis_{key}"):
            dismiss_rows([{"Title": draft["title_in_list"], "DOI": draft["doi_in_list"]}])

        item["title"] = st.text_input("Title", item.get("title", ""), key=f"title_{key}")
        if "thesisType" in item:
            item["thesisType"] = st.text_input("Type", item["thesisType"], key=f"type_{key}")
        if "suggested" not in draft:
            draft["suggested"] = collection_suggest.suggest(item.get("title"), item.get("abstractNote"), names)
        chosen = st.multiselect("Collections", list(names), default=[k for k in draft["suggested"] if k in names],
                                format_func=names.get, key=f"col_{key}")
        if draft["suggested"]:
            st.caption(":material/auto_awesome: Suggested from similar items in your library. "
                       "Remove any that don't fit, or add others.")
        else:
            st.caption("No confident suggestion for this item. Please choose.")
        item["creators"] = text_to_authors(
            st.text_area("Authors, one per line: Last, First", authors_to_text(item.get("creators", [])),
                         key=f"au_{key}"), item["itemType"])
        if "date" in item:
            item["date"] = st.text_input("Date", item["date"], key=f"date_{key}")
        if "url" in item:
            item["url"] = st.text_input("Link", item["url"], key=f"url_{key}")
        if "abstractNote" in item:
            item["abstractNote"] = st.text_area("Abstract", item["abstractNote"], height=150, key=f"abs_{key}")

        other = [f for f in item if f not in MAIN_FIELDS + HIDDEN]
        table = pd.DataFrame({"Field": other, "Value": [str(item[f] or "") for f in other]})
        table = table.sort_values("Value", key=lambda v: v == "", kind="stable")   # filled first
        st.write("Other fields")
        edited = st.data_editor(table, key=f"fld_{key}", hide_index=True, disabled=["Field"],
                                use_container_width=True)
        for _, row in edited.iterrows():
            item[row["Field"]] = "" if pd.isna(row["Value"]) else str(row["Value"])

        item["collections"] = list(dict.fromkeys([*chosen, *default_collections]))
    return item if include else None


def add_screen():
    st.subheader("Add items to the Zotero library", anchor=False)
    api_key = secret("zotero_api_key")
    if not api_key:
        st.warning("To add items, put a Zotero API key with write access to the group in the app's "
                   "secrets as `zotero_api_key`. You can still look items up and preview them.")

    # Messages that come and go stay inside fixed containers. Without them, everything
    # further down shifts when one disappears, and open items snap shut.
    with st.container():
        for kind, message in st.session_state.pop("za_messages", []):
            getattr(st, kind)(message)
        if st.session_state.get("za_undo") and st.button("Undo last dismissal"):
            try:
                za.restore(st.session_state["za_undo"], secret("github_token"), secret("github_repo"))
            except Exception as e:
                st.error(f"Could not undo: {e}")
            else:
                st.session_state.pop("za_undo")
                st.rerun(scope="fragment")

    # 1. Choose ---------------------------------------------------------------
    st.write("**1. Choose items**")
    dismissed = za.dismissed_list(secret("github_token"), secret("github_repo"))
    titles = dismissed["Title"].dropna() if "Title" in dismissed else []
    dois = dismissed["DOI"].dropna() if "DOI" in dismissed else []
    candidates = za.load_candidates(titles, dois)
    added_links = st.session_state.setdefault("za_added", set())
    candidates = candidates[~candidates["Title"].map(za.normalise).isin(added_links)]

    kinds = sorted(candidates["Type"].unique())
    picked_kinds = st.multiselect("Show", kinds, default=kinds, key="za_kinds")
    shown = candidates[candidates["Type"].isin(picked_kinds)].reset_index(drop=True)
    shown.insert(0, "Select", False)
    generated = za.results_time()
    st.caption(f"{len(shown):,} item(s) not in the library yet."
               + (f" Monitor last ran {generated}." if generated else ""))
    edited = st.data_editor(
        shown, key=f"za_table_{'_'.join(picked_kinds)}_{len(shown)}_{st.session_state.get('za_round', 0)}",
        hide_index=True,
        use_container_width=True, disabled=[c for c in shown.columns if c != "Select"],
        column_config={"Link": st.column_config.LinkColumn("Link"), "DOI": None})
    manual = st.text_area("Or paste DOIs or links, one per line", key="za_manual")

    selected = edited[edited["Select"]].drop(columns="Select")
    ticked = selected.to_dict("records")
    by_hand = za.candidates_from_text(manual)
    if not by_hand.empty:
        selected = pd.concat([selected, by_hand], ignore_index=True)

    get_col, dismiss_col = st.columns([1, 3])
    get = get_col.button(f"Get details ({len(selected)})", disabled=selected.empty)
    if dismiss_col.button(f"Dismiss ticked ({len(ticked)})", disabled=not ticked,
                          help="Removes them from this list and from future monitor emails."):
        dismiss_rows(ticked)
    with st.container():        # progress bar and warnings (see above)
        if get:
            if len(selected) > MAX_AT_ONCE:
                st.error(f"Please choose no more than {MAX_AT_ONCE} at a time.")
            else:
                st.session_state["za_drafts"] = fetch_details(selected)
                st.session_state["za_token"] = za.new_write_token()

    drafts = st.session_state.get("za_drafts", [])
    if not drafts:
        return

    # 2. Check ----------------------------------------------------------------
    st.write("**2. Check the details**")
    try:
        names = cached_collections()
    except Exception as e:
        st.error(f"Could not load the collections from Zotero: {e}")
        return
    default_collections = st.multiselect("Also add every item below to", list(names),
                                         format_func=names.get, key="za_default_col")
    ready = []
    for draft in drafts:
        item = edit_draft(draft, names, default_collections)
        if item is not None:
            ready.append(item)

    # 3. Add ------------------------------------------------------------------
    st.write("**3. Add to Zotero**")
    no_collection = [i["title"] for i in ready if not i["collections"]]
    no_title = [i for i in ready if not i["title"].strip()]
    if no_collection:
        st.info(f"Choose a collection for {len(no_collection)} item(s) before adding.")
    if no_title:
        st.info("Every item needs a title.")

    blocked = not api_key or not ready or bool(no_collection) or bool(no_title)
    add, cancel = st.columns([2, 1])
    if cancel.button("Clear without adding"):
        st.session_state.pop("za_drafts", None)
        st.rerun(scope="fragment")
    if not add.button(f"Add {len(ready)} item(s) to Zotero", type="primary", disabled=blocked):
        return

    try:
        added, failed = za.add_items(ready, api_key, st.session_state["za_token"])
    except za.ZoteroError as e:
        st.session_state["za_token"] = za.new_write_token()
        st.error(str(e))
        return
    except Exception as e:      # no answer: keep the token so a retry can't add twice
        st.error(f"No reply from Zotero ({e}). Check the library before trying again.")
        return

    messages = []
    for index, zotero_key in added.items():
        title = ready[index]["title"]
        added_links.add(za.normalise(title))
        link = f"https://www.zotero.org/groups/{za.GROUP_ID}/items/{zotero_key}"
        messages.append(("success", f"Added: [{title}]({link})"))
    for index, reason in failed.items():
        messages.append(("error", f"Not added: {ready[index]['title']} ({reason})"))

    failed_titles = {ready[i]["title"] for i in failed}
    st.session_state["za_messages"] = messages
    st.session_state["za_drafts"] = [d for d in drafts if d["item"]["title"] in failed_titles]
    st.session_state["za_token"] = za.new_write_token()
    st.rerun(scope="fragment")


def change_list(action, message):
    try:
        action(secret("github_token"), secret("github_repo"))
    except Exception as e:
        st.error(f"Could not save the change: {e}")
        return
    st.session_state.pop("za_undo", None)
    st.session_state["za_round"] = st.session_state.get("za_round", 0) + 1
    st.session_state["za_messages"] = [("success", message)]
    st.rerun(scope="fragment")


def dismissed_panel():
    if not st.toggle("View / manage dismissed items", key="za_show_dismissed"):
        return
    with st.container(border=True):
        table = za.dismissed_list(secret("github_token"), secret("github_repo"))
        if table.empty:
            st.write("No dismissed items.")
            return
        st.caption(f"{len(table):,} dismissed item(s), newest first. They are left out of this list "
                   "and of the monitor emails.")
        shown = table.sort_values("dismissed_at", ascending=False, na_position="last").reset_index(drop=True)
        shown.insert(0, "Select", False)
        edited = st.data_editor(shown, hide_index=True, key=f"za_dismissed_{st.session_state.get('za_round', 0)}_{len(shown)}",
                                disabled=[c for c in shown.columns if c != "Select"])
        ticked = edited.loc[edited["Select"], "Title"].dropna().tolist()
        if st.button(f"Bring back selected ({len(ticked)})", disabled=not ticked):
            change_list(lambda t, r: za.bring_back(ticked, t, r), f"Brought back {len(ticked)} item(s).")
        sure = st.checkbox("I want to clear dismissed items", key="za_sure")
        old_col, all_col = st.columns([2, 3])
        if old_col.button("Clear those over 30 days old", disabled=not sure):
            change_list(lambda t, r: za.clear_dismissed(t, r, 30), "Cleared items dismissed over 30 days ago.")
        if all_col.button("Clear all", disabled=not sure):
            change_list(za.clear_dismissed, "Cleared the dismissed list.")


@st.fragment
def render():
    add_screen()
    dismissed_panel()
