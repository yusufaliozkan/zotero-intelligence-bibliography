"""The row of controls above a list of results: its Download menu and Copy button."""
import datetime
import html
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from bibliography_pdf import MOST, build_pdf, file_name

CITATIONS = Path(__file__).parent / "zotero_citation_format.csv"
CSV_COLUMNS = ["Publication type", "Title", "FirstName2", "Abstract", "Date published",
               "Publisher", "Journal", "Link to publication", "Zotero link", "Citation"]


def toolbar(buttons):
    """[place for the headline number, then one place per button]: the number on top, the
    buttons in one row underneath (it wraps on narrow screens)."""
    number = st.container()
    row = st.container(horizontal=True, vertical_alignment="center")
    return [number] + [row.container(width="content") for _ in range(buttons)]


def in_order(df, sort_by):
    """The order shown on screen for the given 'Sort by' choice."""
    column, ascending = {"Publication type": ("Publication type", True), "Citation": ("Citation", False),
                         "Date added :arrow_down:": ("Date added", False)}.get(sort_by, ("Date published", False))
    return df.sort_values(column, ascending=ascending) if column in df else df


def as_csv(df) -> bytes:
    table = df[[c for c in CSV_COLUMNS if c in df]].rename(columns={"FirstName2": "Author(s)"})
    if "Abstract" in table:
        table = table.assign(Abstract=table["Abstract"].astype("string").str.replace("\n", " "))
    return table.to_csv(index=False).encode("utf-8-sig")      # the BOM keeps accents right in Excel


MOST_COPIED = 500      # the text travels with the page, so keep it small

# A button that puts text on the clipboard. It runs in the browser: copying must happen on the
# click itself, without a round trip to the server.
_copy_button = st.components.v2.component(
    "copy_references",
    html='<button type="button"></button>',
    css="""
button { font: inherit; font-family: var(--st-font); font-size: 0.875rem; line-height: 1.6;
  color: var(--st-text-color); background: transparent; cursor: pointer; white-space: nowrap;
  padding: 0.25rem 0.75rem; min-height: 2.5rem; border: 1px solid var(--st-border-color);
  border-radius: var(--st-button-radius, 0.5rem); }
button:hover, button:focus-visible { border-color: var(--st-primary-color); color: var(--st-primary-color); }
""",
    js="""
export default function ({ data, parentElement }) {
  const button = parentElement.querySelector("button");
  button.textContent = data.label;
  let timer;
  const say = (words) => {
    button.textContent = words;
    clearTimeout(timer);
    timer = setTimeout(() => { button.textContent = data.label; }, 2500);
  };
  button.onclick = async () => {
    try {
      // formatted (italics, links) for Word and Google Docs, plain for everything else
      await navigator.clipboard.write([new ClipboardItem({
        "text/html": new Blob([data.html], { type: "text/html" }),
        "text/plain": new Blob([data.text], { type: "text/plain" }),
      })]);
      say("Copied \u2713");
    } catch (error) {
      try { await navigator.clipboard.writeText(data.text); say("Copied as plain text"); }
      catch (again) { say("Could not copy"); }
    }
  };
  return () => clearTimeout(timer);
}
""",
)


def clipboard_content(refs, link=None) -> dict:
    """The references as formatted HTML and as plain text, headed by where they came from."""
    rich, plain = [], []
    for ref in refs:
        if not isinstance(ref, str):
            continue
        inner = re.sub(r"</?div[^>]*>", "", ref).strip()
        rich.append(f'<p style="margin-left:36pt;text-indent:-36pt">{inner}</p>')
        plain.append(" ".join(html.unescape(re.sub(r"<[^>]+>", "", inner)).split()))
    count = len(rich)
    if link and count:
        address = html.escape(link)
        rich.insert(0, f'<p>Results from IntelArchive: <a href="{address}">{address}</a></p>')
        plain.insert(0, f"Results from IntelArchive: {link}")
    return {"html": '<meta charset="utf-8">' + "".join(rich), "text": "\n\n".join(plain), "count": count}


def copy_button(df, key, link=None):
    content = clipboard_content(references(df.head(MOST_COPIED)), link)
    if not content["count"]:
        return
    label = f"Copy first {MOST_COPIED}" if len(df) > MOST_COPIED else "Copy references"
    _copy_button(data={**content, "label": label}, key=f"{key}_copy", width="content")


@st.cache_data(show_spinner=False)
def _citations(changed: float) -> dict:
    table = pd.read_csv(CITATIONS, usecols=["zotero_item_key", "bibliography"])
    return dict(zip(table["zotero_item_key"], table["bibliography"]))


def references(df) -> list:
    """The formatted reference of each row (None where there is none yet), in the same order."""
    lookup = _citations(CITATIONS.stat().st_mtime)
    return [lookup.get(str(link).rstrip("/").split("/")[-1]) for link in df["Zotero link"]]


def download_menu(df, title, key, link=None):
    """A "Download" button (CSV or PDF, only made on click) and a "Copy references" button.
    link: the address of this list in the app, added to the PDF and the copied references."""
    title = re.sub(r"^\d+(\.\d+)*\s+", "", title)      # Zotero's numbering, e.g. '03 '
    with st.container(horizontal=True, width="content", vertical_alignment="center"):
        with st.popover("Download", icon=":material/download:", disabled=df.empty):
            data = df.copy()
            st.download_button("CSV (spreadsheet)", data=lambda: as_csv(data),
                               file_name=file_name(title).replace(".pdf", ".csv"), mime="text/csv",
                               key=f"{key}_csv", on_click="ignore", icon=":material/table:")
            st.download_button("PDF (bibliography)", data=lambda: build_pdf(references(data), title, link),
                               file_name=file_name(title), mime="application/pdf",
                               key=f"{key}_pdf", on_click="ignore", icon=":material/picture_as_pdf:")
            if len(data) > MOST:
                st.caption(f"The PDF holds the first {MOST:,} of {len(data):,} references. The CSV holds all of them.")
        copy_button(df, key, link)
