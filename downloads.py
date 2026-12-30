"""The row of controls above a list of results, and its Download menu (CSV or PDF)."""
import datetime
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


def references(df) -> list:
    """The formatted reference of each row (None where there is none yet), in the same order."""
    table = pd.read_csv(CITATIONS, usecols=["zotero_item_key", "bibliography"])
    lookup = dict(zip(table["zotero_item_key"], table["bibliography"]))
    return [lookup.get(str(link).rstrip("/").split("/")[-1]) for link in df["Zotero link"]]


def download_menu(df, title, key, link=None):
    """A "Download" button that opens the CSV and PDF choices. Files are only made on click.
    link: the address of this list in the app, printed at the top of the PDF."""
    title = re.sub(r"^\d+(\.\d+)*\s+", "", title)      # Zotero's numbering, e.g. '03 '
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
