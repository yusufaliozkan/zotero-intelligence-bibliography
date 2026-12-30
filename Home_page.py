from pyzotero import zotero
import pandas as pd
import streamlit as st
from dashboard_pdf import dashboard_pdf, file_name as pdf_name
from shared_utils import _generate_wordcloud_image
import numpy as np
import os
import altair as alt
from datetime import date
import datetime
from streamlit_extras.switch_page_button import switch_page
import plotly.express as px
import plotly.graph_objs as go
import re
import matplotlib.pyplot as plt
import nltk
@st.cache_resource
def download_nltk():
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)
    nltk.download("punkt", quiet=True)
    nltk.download("averaged_perceptron_tagger", quiet=True)
    nltk.download("omw-1.4", quiet=True)
download_nltk()  # only runs once across all sessions
import pydeck as pdk
from country_map import render_country_map, clicked_country
from countryinfo import CountryInfo
from st_keyup import st_keyup
from urllib.parse import urlencode
import json
import uuid
from authors_dict import get_df_authors, name_replacements
from copyright import display_custom_license
from sidebar_content import sidebar_content, set_page_config
from format_entry import format_entry, library_search_link
from smart_search import smart_search
from events import evens_conferences
from format_entry import _resolve_author

from shared_utils import (
    flexible_pattern,
    contains_text,
    parse_date_column,
    sort_by_date,
    load_reviews_map,
    read_data_csv,
    load_recent_reviews,
    format_review_entry,
    render_wordcloud,
    split_and_expand,
    remove_numbers,
    convert_df_to_csv,
    render_metrics,
    render_report_charts,
    display_bibliographies,
    sort_radio,
    render_paginated_list,
    author_to_slug,      # ← add
    slug_to_author,      # ← add
)

BASE_URL = "https://intelligence.streamlit.app"

def journal_to_guid(name: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, name))

def guid_to_journal(guid: str, journal_list: list) -> str:
    return next((j for j in journal_list if journal_to_guid(j) == guid), "")
    
# ── Zotero connection ───────────────────────────────────────────────────────
library_id = "2514686"
library_type = "group"
api_key = ""

set_page_config()
pd.set_option("display.max_colwidth", None)
zot = zotero.Zotero(library_id, library_type)

# ── Theme-aware logo ────────────────────────────────────────────────────────
# Streamlit reports the light/dark theme itself: no extra page run, unlike the old theme add-on
theme = {"base": st.context.theme.type}
image_path = (
    "images/01_logo/IntelArchive_Digital_Logo_Colour-Negative.svg"
    if theme and theme.get("base") == "dark"
    else "images/01_logo/IntelArchive_Digital_Logo_Colour-Positive.svg"
)
with open(image_path) as f:
    st.image(f.read(), width=200)

st.subheader("Intelligence Studies Database", anchor=False)

cite_today = datetime.date.today().strftime("%d %B %Y")
intro = f"""
Welcome to **IntelArchive**.
The IntelArchive is one of the most comprehensive databases listing sources on intelligence studies and history.

Join our Google Groups to get updates and learn new features about the website and the database.
You can also ask questions or make suggestions. (https://groups.google.com/g/intelarchive)

Resources about the website:

Ozkan, Yusuf A. "'Intelligence Studies Network': A Human-Curated Database for Indexing Resources with Open-Source Tools." arXiv, August 7, 2024. https://doi.org/10.48550/arXiv.2408.03868.

Ozkan, Yusuf A. 'Intelligence Studies Network Dataset'. Zenodo, 15 August 2024. https://doi.org/10.5281/zenodo.13325699.

**Cite this page:** IntelArchive. '*Intelligence Studies Network*', Created 1 June 2020, Accessed {cite_today}. https://intelligence.streamlit.app/.
"""

# ── Collection hierarchy ─────────────────────────────────────────────────────
COLLECTION_HIERARCHY = {
    # Top-level containers (no direct items, show subcollections as radio)
    "01": {
        "label": "Intelligence history",
        "key": None,  # no key — doesn't exist as collection in data
        "children_prefix": "01.",
        "exclude": ["01 Intelligence history"],
    },
    "07": {
        "label": "Intelligence collection",
        "key": None,
        "children_prefix": "07.",
        "exclude": [],
    },
    # All collection keys mapped to their prefix for child detection
}

# Full key → name mapping
COLLECTION_KEY_MAP = {
    "CN9F5URY": "00 Intelligence bibliographies",
    "DS3WDJUS": "01.1 Ancient, medieval, and early modern",
    "8XA7D88D": "01.2 Napoleonic Wars (1789-1815)",
    "9DTPTK46": "01.3 The Nineteenth Century (1815-1914)",
    "BNPYHVD4": "01.4 WW1 (First World War)",
    "MP7FJ9UA": "01.5 Inter-war period",
    "SCCGXHMZ": "01.6 WW2 (Second World War)",
    "CZT6L9T7": "01.7 Cold War",
    "DHLN8GE4": "01.7.1 Arab-Israeli Conflict",
    "9I86L884": "01.7.2 Falklands War",
    "6XBG92FJ": "01.7.3 Suez Crisis",
    "V7KUA58M": "01.7.4 The Troubles",
    "BHVIFBRH": "01.7.5 Vietnam War",
    "WHBCJ8GW": "01.8 Post-Cold War",
    "TLFN4NAL": "01.9 Terrorism, insurgency, crime",
    "KGU8VLSW": "01.99 Intelligence archives and methodology",
    "HCN8YFI8": "02 Intelligence studies",
    "D67KFVND": "02.1 Intelligence and strategy",
    "NWAKWPT7": "02.2 Intelligence and culture",
    "H28QZ8XV": "02.3 Intelligence research and education",
    "B4CCZ7Y8": "02.4 Policy and intelligence",
    "2Y7S43YJ": "02.5 Intelligence and media",
    "TDUVX2TF": "02.98 Methodology",
    "7R9UG9WU": "02.99 Miscellaneous",
    "CZJ36V8L": "03 Intelligence analysis",
    "CK5MNYPQ": "04 Intelligence organisations",
    "D7XFV7JL": "05 Intelligence failures",
    "9YPHGMBS": "05.1 Intelligence, warning, and surprise",
    "CGAXYI88": "05.2 Politicization of intelligence",
    "DVEM4H4W": "06 Accountability, oversight, and ethics",
    "ZMVDB8A2": "07.1 HUMINT",
    "T92JK7A5": "07.2 SIGINT",
    "PBHFUE8W": "07.3 IMINT - GEOINT",
    "LXMU5UXP": "07.4 OSINT - SOCMINT",
    "N8VR3BYE": "07.5 Medical Intelligence",
    "TEMXY72R": "07.6 Intelligence Collection (other)",
    "RHJFPRAI": "08 Counterintelligence",
    "B6RJNLTK": "09 Covert action",
    "8XXD789V": "10 Intelligence and cybersphere",
    "AZ3BZ9BR": "14 Global intelligence",
    "EJW4BLAR": "16 Non-State Actors",
    "E5UVWK8S": "98.0 AI and intelligence studies",
    "UVSM9U3L": "98.1 Intelligence and Law",
    "Y959U28A": "98.2 War in Ukraine",
    "AWQSU6V5": "98.3 War in Gaza",
    "AKVWM8BZ": "98.4 Middle East conflict",
    "9YH9YSYQ": "98.5 Intelligence in literature and popular culture",
    "MQMHZUFD": "98.6 Disinformation",
    "28B8SB3Y": "98.7 Surveillance",
    "VHKQZA5S": "98.8 Current affairs",
    "R2V36RN8": "98.9 Private-sector intelligence",
    "9H865NIL": "99 Archival sources and reports",
    "FIXZQSS9": "Academic programs on intelligence",
    "Y4YJ2AWB": "Websites",
}

COLLECTION_KEY_MAP["01_CONTAINER"] = "01 Intelligence history"
COLLECTION_KEY_MAP["07_CONTAINER"] = "07 Intelligence collection"
COLLECTION_KEY_MAP["98_CONTAINER"] = "98 Special collections"

# Reverse map: name → key
COLLECTION_NAME_KEY_MAP = {v: k for k, v in COLLECTION_KEY_MAP.items()}

def get_collection_prefix(collection_name):
    """Extract numeric prefix from collection name e.g. '01.7' from '01.7 Cold War'"""
    import re
    match = re.match(r'^(\d+(?:\.\d+)*)', collection_name)
    return match.group(1) if match else None

def get_children(collection_name, df_duplicated):
    prefix = get_collection_prefix(collection_name)
    if not prefix:
        return []
    all_collections = df_duplicated[["Collection_Name", "Collection_Key"]].drop_duplicates()
    children = []
    for _, row in all_collections.iterrows():
        name = row["Collection_Name"]
        child_prefix = get_collection_prefix(name)
        if not child_prefix:
            continue
        if name == collection_name:
            continue
        if child_prefix.startswith(prefix + "."):
            remainder = child_prefix[len(prefix + "."):]
            # Direct child: no further dots in the remainder
            if "." not in remainder:
                children.append({
                    "name": name,
                    "key": row["Collection_Key"],
                    "clean_name": re.sub(r'^\d+[\.\d]*\s*', '', name).strip(),
                })
    return sorted(children, key=lambda x: x["name"])

def render_collection_profile(collection_key, df_dedup, df_duplicated):
    import numpy as np
    from wordcloud import WordCloud
    import matplotlib.pyplot as plt

    reviews_map = load_reviews_map()

    collection_name = COLLECTION_KEY_MAP.get(collection_key, "")
    if not collection_name:
        st.warning("Collection not found.")
        return

    clean_name = re.sub(r'^\d+[\.\d]*\s*', '', collection_name).strip()
   
    # ── Header ───────────────────────────────────────────────────────────────
    st.title(clean_name, anchor=False)
    st.divider()

    # ── Special case for Global Intelligence ─────────────────────────────────
    if collection_key == "AZ3BZ9BR":
        st.info("For the full Global Intelligence experience including country-level filtering and maps, visit the [Global Intelligence page](/Global_intelligence).")
        st.page_link("pages/11_Global intelligence.py", label="Go to Global Intelligence →")
        st.divider()

    # ── Container collections ─────────────────────────────────────────────────
    if collection_key.endswith("_CONTAINER"):
        prefix_map = {
            "01_CONTAINER": "01.",
            "07_CONTAINER": "07.",
            "98_CONTAINER": "98.",
        }
        prefix = prefix_map.get(collection_key, "")
        all_cols = df_duplicated[["Collection_Name", "Collection_Key"]].drop_duplicates()
        subcols = all_cols[
            all_cols["Collection_Name"].str.startswith(prefix) &
            ~all_cols["Collection_Name"].str.contains(r'\d+\.\d+\.\d+')
        ].sort_values("Collection_Name")

        st.markdown("### Subcollections")
        for _, row in subcols.iterrows():
            child_clean = re.sub(r'^\d+[\.\d]*\s*', '', row["Collection_Name"]).strip()
            child_link  = f"{BASE_URL}/?collection={row['Collection_Key']}"
            count = len(df_duplicated[df_duplicated["Collection_Key"] == row["Collection_Key"]])
            st.markdown(f"- [{child_clean}]({child_link}) · {count} items")
        return

    # ── Check for children (e.g. 01.7 Cold War) ──────────────────────────────
    children = get_children(collection_name, df_duplicated)

    selected_child_key = collection_key
    display_name = clean_name  # ← default, overridden below if children exist
    selected_child_name = None  # ← default
    if children:
        child_options = {
            re.sub(r'^\d+[\.\d]*\s*', '', c["name"]).strip(): c["key"]
            for c in children
        }
        child_names = ["All (including subcollections)"] + list(child_options.keys())

        url_child = st.query_params.get("subcollection", "")
        default_idx = 0
        if url_child and url_child in child_options.values():
            default_idx = next(
                (i for i, c in enumerate(children) if c["key"] == url_child), 0
            )

        if "col_profile_child" not in st.session_state:
            st.session_state["col_profile_child"] = child_names[default_idx + 1 if default_idx > 0 else 0]

        selected_child_name = st.radio(
            "Select a subcollection",
            child_names,
            horizontal=True,
            key="col_profile_child",
        )
        if selected_child_name == "All (including subcollections)":
            selected_child_key = collection_key
            display_name = clean_name
            if st.query_params.get("subcollection"):
                st.query_params.from_dict({"collection": collection_key})
        else:
            selected_child_key = child_options[selected_child_name]
            display_name = selected_child_name
            if selected_child_key != url_child:
                st.query_params.from_dict({
                    "collection": collection_key,
                    "subcollection": selected_child_key,
                })



    # ── Filter data ───────────────────────────────────────────────────────────
# ── Filter data ───────────────────────────────────────────────────────────
    if children and selected_child_name == "All (including subcollections)":
        all_keys = [collection_key] + [c["key"] for c in children]
        df_col = df_duplicated[df_duplicated["Collection_Key"].isin(all_keys)].copy()
        df_col = df_col.drop_duplicates(subset=["Zotero link"])
    else:
        df_col = df_duplicated[df_duplicated["Collection_Key"] == selected_child_key].copy()
    df_col["Collection_Name"] = df_col["Collection_Name"].apply(remove_numbers)
    df_col["Date published"] = (
        df_col["Date published"]
        .str.strip()
        .apply(lambda x: pd.to_datetime(x, utc=True, errors="coerce"))
    )
    df_col["Date published"] = df_col["Date published"].dt.strftime("%Y-%m-%d")
    df_col["Date published"] = df_col["Date published"].fillna("")
    df_col["No date flag"] = df_col["Date published"].isnull().astype(np.uint8)
    df_col = df_col.sort_values(["No date flag", "Date published"], ascending=[True, True])
    df_col = df_col.sort_values("Date published", ascending=False)
    df_col = df_col.reset_index(drop=True)

    collection_link = df_col["Collection_Link"].iloc[0] if not df_col.empty else ""

    st.markdown(f"#### Collection theme: {display_name}")

    # ── Keyword search ────────────────────────────────────────────────────────
    name = st_keyup(
        "Enter keywords to search in title",
        key="col_profile_search",
        placeholder="Search keyword(s)",
        debounce=500,
    )
    if name:
        df_col = df_col[contains_text(df_col["Title"], name)]

    # ── Metrics row ───────────────────────────────────────────────────────────
    col1, col2, col3 = st.columns([1, 2, 4])
    with col1:
        container_metric = st.container()
    with col2:
        with st.popover("More metrics"):
            container_citation        = st.container()
            container_citation_avg    = st.container()
            container_oa              = st.container()
            container_type            = st.container()
            container_author_no       = st.container()
            container_author_pub      = st.container()
            container_collab          = st.container()
    with col3:
        with st.popover("Filters and more"):
            st.write(f"View the collection in [Zotero]({collection_link})")
            col_a, col_b = st.columns(2)
            with col_a:
                display2 = st.checkbox("Display abstracts", key="col_profile_abstracts")
            with col_b:
                only_citation = st.checkbox("Show cited items only", key="col_profile_cited")
                if only_citation:
                    df_col = df_col[
                        (df_col["Citation"].notna()) & (df_col["Citation"] != 0)
                    ]
            view = st.radio(
                "View as:", ("Basic list", "Table", "Bibliography"),
                horizontal=True, key="col_profile_view",
            )
            types = st.multiselect(
                "Publication type",
                df_col["Publication type"].unique(),
                df_col["Publication type"].unique(),
                key="col_profile_types",
            )
            df_col = df_col[df_col["Publication type"].isin(types)].reset_index(drop=True)

            csv = convert_df_to_csv(
                df_col[["Publication type", "Title", "FirstName2", "Abstract",
                         "Date published", "Publisher", "Journal",
                         "Link to publication", "Zotero link"]]
                .assign(Abstract=lambda d: d["Abstract"].str.replace("\n", " "))
                .reset_index(drop=True)
            )
            st.download_button(
                "⬇ Download collection", csv,
                f"{display_name}_{datetime.date.today().isoformat()}.csv",
                mime="text/csv", key="dl-col-profile", icon=":material/download:",
            )

    # ── Compute metrics ───────────────────────────────────────────────────────
    num_items = len(df_col)
    publications_by_type = df_col["Publication type"].value_counts()
    breakdown_string = ", ".join([f"{k}: {v}" for k, v in publications_by_type.items()])
    item_type_no = df_col["Publication type"].nunique()
    citation_count = df_col["Citation"].sum()

    if num_items == 0:
        author_no, author_pub_ratio, collaboration_ratio = 0, 0.0, 0
    else:
        expanded_authors = df_col["FirstName2"].apply(
            lambda x: pd.Series([a.strip() for a in x.split(",")]) if isinstance(x, str) else pd.Series([x])
        ).stack().reset_index(level=1, drop=True)
        author_no = len(expanded_authors)
        author_pub_ratio = round(author_no / num_items, 2)
        df_col["multiple_authors"] = df_col["FirstName2"].astype(str).apply(lambda x: "," in x)
        collaboration_ratio = round(df_col["multiple_authors"].sum() / num_items * 100, 1)

    ja = df_col[df_col["Publication type"] == "Journal article"]
    oa_ratio = (ja["OA status"].sum() / len(ja) * 100) if len(ja) else 0.0

    outlier_detector = (df_col["Citation"] > 1000).any()
    if outlier_detector:
        outlier_count = int((df_col["Citation"] > 1000).sum())
        citation_avg  = round(df_col[df_col["Citation"] < 1000]["Citation"].mean(), 2)
        citation_avg_with = round(df_col["Citation"].mean(), 2)
        container_citation_avg.metric(
            "Average citation", citation_avg,
            help=f"**{outlier_count}** item(s) >1000 citations. With outliers: **{citation_avg_with}**."
        )
    else:
        container_citation_avg.metric("Average citation", round(df_col["Citation"].mean(), 2))

    container_metric.metric("Items found", num_items, help=breakdown_string)
    container_citation.metric("Number of citations", int(citation_count))
    container_oa.metric("Open access coverage", f"{int(oa_ratio)}%", help="Journal articles only")
    container_type.metric("Number of publication types", int(item_type_no))
    container_author_no.metric("Number of authors", int(author_no))
    container_author_pub.metric("Author/publication ratio", author_pub_ratio)
    container_collab.metric("Collaboration ratio", f"{collaboration_ratio}%")

    # ── Report toggle + shareable link ────────────────────────────────────────
    if "col_profile_report" not in st.session_state:
        st.session_state["col_profile_report"] = st.query_params.get("report", "0") == "1"

    on_report = st.toggle(
        ":material/monitoring: Generate report",
        key="col_profile_report",
    )
    current_url_report = st.query_params.get("report", "0") == "1"
    if on_report != current_url_report:
        params = {"collection": collection_key}
        if children and selected_child_key != collection_key:
            params["subcollection"] = selected_child_key
        if on_report:
            params["report"] = "1"
        st.query_params.from_dict(params)

    link = (
        f"{BASE_URL}/?collection={collection_key}"
        f"{'&subcollection=' + selected_child_key if children and selected_child_key != collection_key else ''}"
        f"{'&report=1' if on_report else ''}"
    )
    st.caption(f"🔗 Shareable link: [{link}]({link})")

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab1, tab2 = st.tabs(["📑 Publications", "📊 Dashboard"])

    with tab1:
        if on_report:
            st.info(f"Report for {display_name}")
            render_report_charts(df_col, display_name, name_replacements)
        else:
            sort_by = st.radio(
                "Sort by:",
                ("Publication date :arrow_down:", "Publication type", "Citation", "Date added :arrow_down:"),
                horizontal=True, key="col_profile_sort",
            )
            if sort_by == "Publication date :arrow_down:":
                df_col = df_col.sort_values("Date published", ascending=False).reset_index(drop=True)
            elif sort_by == "Publication type":
                df_col = df_col.sort_values("Publication type", ascending=True).reset_index(drop=True)
            elif sort_by == "Citation":
                df_col = df_col.sort_values("Citation", ascending=False).reset_index(drop=True)
            else:
                df_col = df_col.sort_values("Date added", ascending=False).reset_index(drop=True)

            if view == "Basic list":
                with st.expander("**Basic list view**", expanded=True):
                    if sort_by == "Publication type":
                        current_type = None
                        count_by_type = {}
                        for _, row in df_col.iterrows():
                            if row["Publication type"] != current_type:
                                current_type = row["Publication type"]
                                st.subheader(current_type)
                                count_by_type[current_type] = 1
                            st.write(f"{count_by_type[current_type]}) {format_entry(row, include_citation=True, reviews_map=reviews_map, base_url=BASE_URL)}")
                            count_by_type[current_type] += 1
                            if display2:
                                st.caption(row["Abstract"])
                    else:
                        for count, (_, row) in enumerate(df_col.iterrows(), 1):
                            st.write(f"{count}) {format_entry(row, include_citation=True, reviews_map=reviews_map, base_url=BASE_URL)}")
                            if display2:
                                st.caption(row["Abstract"])

            elif view == "Table":
                with st.expander("**Table view**", expanded=True):
                    st.dataframe(
                        df_col[["Publication type", "Title", "Date published", "FirstName2",
                                "Abstract", "Publisher", "Journal", "Citation",
                                "Collection_Name", "Link to publication", "Zotero link"]]
                        .rename(columns={
                            "FirstName2": "Author(s)",
                            "Collection_Name": "Collection",
                            "Link to publication": "Publication link",
                        })
                    )
            else:
                with st.expander("**Bibliographic listing**", expanded=True):
                    df_col["zotero_item_key"] = df_col["Zotero link"].str.replace(
                        "https://www.zotero.org/groups/intelarchive_intelligence_studies_database/items/", ""
                    )
                    df_zot = read_data_csv("zotero_citation_format.csv")
                    df_zot.drop(columns=["Unnamed: 0"], errors="ignore", inplace=True)
                    df_col = pd.merge(df_col, df_zot, on="zotero_item_key", how="left")
                    display_bibliographies(df_col, display_name)

    with tab2:
        st.header("Dashboard")
        on_dash = st.toggle("Display dashboard", key="col_profile_dash")
        if on_dash and num_items > 0:
            col1, col2 = st.columns(2)
            with col1:
                df_plot = df_col["Publication type"].value_counts().reset_index()
                df_plot.columns = ["Publication type", "Count"]
                fig = px.pie(df_plot, values="Count", names="Publication type",
                             title=f"Publications: {display_name}")
                st.plotly_chart(fig, use_container_width=True)
            with col2:
                fig = px.bar(df_plot, x="Publication type", y="Count",
                             color="Publication type",
                             title=f"Publications: {display_name}")
                st.plotly_chart(fig, use_container_width=True)

            df_year = df_col.copy()
            df_year["Date year"] = pd.to_datetime(
                df_year["Date published"], utc=True, errors="coerce"
            ).dt.strftime("%Y").fillna("No date")
            df_year_count = df_year["Date year"].value_counts().reset_index()
            df_year_count.columns = ["Publication year", "Count"]
            df_year_count = df_year_count[df_year_count["Publication year"] != "No date"]
            df_year_count = df_year_count.sort_values("Publication year")

            col1, col2 = st.columns(2)
            with col1:
                fig = px.bar(df_year_count, x="Publication year", y="Count",
                             title=f"Publications by year: {display_name}")
                fig.update_xaxes(tickangle=-70)
                st.plotly_chart(fig, use_container_width=True)
            with col2:
                df_auth = df_col.copy()
                df_auth["Author_name"] = df_auth["FirstName2"].apply(
                    lambda x: x.split(", ") if isinstance(x, str) and x else []
                )
                df_auth = df_auth.explode("Author_name")
                df_auth["Author_name"] = df_auth["Author_name"].map(
                    name_replacements
                ).fillna(df_auth["Author_name"])
                max_authors = max(len(df_auth["Author_name"].unique()), 1)
                num_authors = st.slider(
                    "Select number of authors to display:",
                    1, min(50, max_authors), 20,
                    key="col_profile_authors_slider",
                )
                pub_by_author = df_auth["Author_name"].value_counts().head(num_authors)
                fig = px.bar(
                    pub_by_author, x=pub_by_author.index, y=pub_by_author.values,
                    title=f"Top {num_authors} authors ({display_name})",
                    labels={"x": "Author", "y": "Publications"},
                )
                fig.update_layout(xaxis_tickangle=-45)
                st.plotly_chart(fig, use_container_width=True)

            col1, col2 = st.columns(2)
            with col1:
                number = st.select_slider(
                    "Select a number of publishers",
                    options=[5, 10, 15, 20, 25, 30], value=10,
                    key="col_profile_pub_slider",
                )
                df_pub = df_col.loc[df_col["Publication type"] != "Podcast", "Publisher"].value_counts().head(number).reset_index()
                df_pub.columns = ["Publisher", "Count"]
                fig = px.bar(df_pub, x="Publisher", y="Count", color="Publisher",
                             title=f"Top {number} publishers")
                fig.update_xaxes(tickangle=-70)
                st.plotly_chart(fig, use_container_width=True)
            with col2:
                number2 = st.select_slider(
                    "Select a number of journals",
                    options=[5, 10, 15, 20, 25, 30], value=10,
                    key="col_profile_jour_slider",
                )
                df_jour = df_col[df_col["Publication type"] == "Journal article"][
                    "Journal"
                ].value_counts().head(number2).reset_index()
                df_jour.columns = ["Journal", "Count"]
                fig = px.bar(df_jour, x="Journal", y="Count", color="Journal",
                             title=f"Top {number2} journals")
                fig.update_xaxes(tickangle=-70)
                st.plotly_chart(fig, use_container_width=True)

            # ── Wordcloud ─────────────────────────────────────────────────────
            st.write("---")
            render_wordcloud(df_col, title=f"Top words in titles ({display_name})")

        elif on_dash and num_items == 0:
            st.warning("No data to visualise.")
        else:
            st.info("Toggle to see the dashboard!")

@st.cache_data(ttl=3600)
def compute_author_similarity(df_authors):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np

    # Build one text blob per author
    author_texts = (
        df_authors.groupby("Author_name")
        .apply(lambda g: " ".join(
            (g["Title"].fillna("") + " " + g["Abstract"].fillna("")).str.strip()
        ))
        .reset_index()
    )
    author_texts.columns = ["Author_name", "text"]
    author_texts = author_texts[author_texts["text"].str.len() > 10].reset_index(drop=True)

    # TF-IDF vectorisation
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=10000,
        ngram_range=(1, 2),
    )
    tfidf_matrix = vectorizer.fit_transform(author_texts["text"])

    # Cosine similarity matrix
    similarity_matrix = cosine_similarity(tfidf_matrix)

    return author_texts, similarity_matrix


def get_similar_authors(author_name, df_authors, top_n=5):
    import numpy as np

    author_texts, similarity_matrix = compute_author_similarity(df_authors)

    if author_name not in author_texts["Author_name"].values:
        return []

    idx = author_texts[author_texts["Author_name"] == author_name].index[0]
    scores = similarity_matrix[idx]

    # Exclude self
    scores[idx] = 0

    top_indices = np.argsort(scores)[::-1][:top_n]
    results = []
    for i in top_indices:
        if scores[i] > 0:
            results.append({
                "author": author_texts.iloc[i]["Author_name"],
                "score": round(float(scores[i]), 3),
            })
    return results

def render_author_profile(author_name, df_dedup, df_duplicated, df_authors):
    reviews_map = load_reviews_map()

    # ── Header ──────────────────────────────────────────────────────────────
    author_slug = author_to_slug(author_name)
    preview_link = f"{BASE_URL}/?author_preview={author_slug}"
    st.markdown(f"## 👤 {author_name}")
    st.caption("Full publication profile · IntelArchive")
    st.divider()

    # ── Build author dataframe ───────────────────────────────────────────────
    adf = df_authors[df_authors["Author_name"] == author_name].copy()
    adf["Date published"] = parse_date_column(adf["Date published"])
    adf["Date published"] = adf["Date published"].fillna("")
    adf = sort_by_date(adf).sort_values(
        ["No date flag", "Date published"], ascending=[True, True]
    )

    # ── Themes dataframe (built once, used in popover + report) ─────────────
    fdc = pd.merge(df_duplicated, adf[["Zotero link"]], on="Zotero link")
    fdc = fdc[["Zotero link", "Collection_Key", "Collection_Name", "Collection_Link"]]
    fdc2 = fdc["Collection_Name"].value_counts().reset_index().head(10)
    fdc2.columns = ["Collection_Name", "Number_of_Items"]
    fdc2 = fdc2[fdc2["Collection_Name"] != "01 Intelligence history"]
    fdc = pd.merge(fdc2, fdc, on="Collection_Name", how="left") \
            .drop_duplicates("Collection_Name").reset_index(drop=True)
    fdc["Collection_Name"] = fdc["Collection_Name"].apply(remove_numbers)

    # ── Three-column metrics row ─────────────────────────────────────────────
    ca1, ca2, ca3, ca4 = st.columns(4)

    with ca1:
        c_m = st.container()

    with ca2:
        with st.popover("More metrics"):
            c_cit     = st.container()
            c_cit_avg = st.container()
            c_oa      = st.container()
            c_type    = st.container()
            c_collab  = st.container()

    with ca3:
        with st.popover("Relevant themes"):
            st.markdown("##### Top 5 relevant themes")
            for i, row in fdc.iterrows():
                col_key = str(row.get("Collection_Key", "")).strip()
                app_link = f"{BASE_URL}/?collection={col_key}" if col_key else row['Collection_Link']
                st.caption(
                    f"{i+1}) [{row['Collection_Name']}]({app_link}) "
                    f"· {row['Number_of_Items']} items"
                )

    with ca4:
        with st.popover("Similar authors"):
            st.markdown("##### Top 5 similar authors")
            with st.spinner("Finding similar authors..."):
                similar = get_similar_authors(author_name, df_authors)
            if similar:
                for s in similar:
                    s_slug = author_to_slug(s["author"])
                    profile_url = f"{BASE_URL}/?author_profile={s_slug}"
                    st.caption(f"[{s['author']}]({profile_url}) · {round(s['score'] * 100)}% match")
            else:
                st.caption("No similar authors found.")

    st.write("*This database **may not show** all research outputs of the author.*")

    # ── Metrics ──────────────────────────────────────────────────────────────
    render_metrics(
        adf,
        container_metric=c_m,
        container_citation=c_cit,
        container_citation_average=c_cit_avg,
        container_oa=c_oa,
        container_type=c_type,
        container_publication_ratio=c_collab,
    )

    # ── Report toggle + shareable link ───────────────────────────────────────
    slug = author_to_slug(author_name)
    default_report = st.query_params.get("report", "0") == "1"

    if "ap_report_state" not in st.session_state:
        st.session_state["ap_report_state"] = default_report

    if "ap_report" not in st.session_state:
        st.session_state["ap_report"] = st.query_params.get("report", "0") == "1"

    st.toggle(
        ":material/monitoring: Generate report",
        key="ap_report",
    )
    on = st.session_state["ap_report"]

    # Sync URL
    current_url_report = st.query_params.get("report", "0") == "1"
    if on != current_url_report:
        params = {"author_profile": slug}   # ← was "author_preview", fix to "author_profile"
        if on:
            params["report"] = "1"
        current_url_report = st.query_params.get("report", "0") == "1"
        if on != current_url_report or st.query_params.get("author_profile", "") != slug:
            st.query_params.from_dict(params)

        link = f"{BASE_URL}/?author_profile={slug}{'&report=1' if on else ''}"
        st.caption(f"🔗 Shareable link: [{link}]({link})")

    # ── Filters + download each in their own column ──────────────────────────
    col_types, col_view = st.columns([3,2])

    with col_types:
        types = st.multiselect(
            "Publication type",
            adf["Publication type"].unique(),
            default=[],
            key="ap_types",
        )
        if types:
            adf = adf[adf["Publication type"].isin(types)].reset_index(drop=True)

    with col_view:
        view = st.radio(
            "View as:", ("Basic list", "Table", "Bibliography"),
            horizontal=True, key="ap_view",
        )


    csv = convert_df_to_csv(
        adf[["Publication type", "Title", "Abstract", "Date published",
                "Publisher", "Journal", "Link to publication", "Zotero link", "Citation"]]
        .assign(Abstract=lambda d: d["Abstract"].str.replace("\n", " "))
    )
    st.download_button(
        "⬇ Download publications", csv,
        f"{author_name}_{datetime.date.today().isoformat()}.csv",
        mime="text/csv", key="dl-ap",
    )

    # ── Report or publications list ──────────────────────────────────────────
    if on and len(adf):
        st.info(f"Report for {author_name}")
        render_report_charts(
            adf, author_name, name_replacements,
            show_themes=True, themes_df=fdc,
        )
    elif not on:
        adf = sort_radio(adf, key="ap_sort")
        if view == "Basic list":
            for i, row in adf.iterrows():
                st.write(
                    f"{i+1}) {format_entry(row, include_citation=True, reviews_map=reviews_map, base_url=BASE_URL)}"
                )
        elif view == "Table":
            st.dataframe(
                adf[["Publication type", "Title", "Date published", "FirstName2",
                     "Abstract", "Publisher", "Journal", "Citation",
                     "Link to publication", "Zotero link"]]
                .rename(columns={
                    "FirstName2": "Author(s)",
                    "Link to publication": "Publication link",
                })
            )
        elif view == "Bibliography":
            adf["zotero_item_key"] = adf["Zotero link"].str.replace(
                "https://www.zotero.org/groups/"
                "intelarchive_intelligence_studies_database/items/", ""
            )
            df_zot = read_data_csv("zotero_citation_format.csv")
            display_bibliographies(
                pd.merge(adf, df_zot, on="zotero_item_key", how="left"), f"Publications by {author_name}"
            )
    else:
        st.write("No publication type selected.")



# ── Load data ───────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def load_data():
    df_dedup        = read_data_csv("all_items.csv")
    df_dedup["parentKey"] = df_dedup["Zotero link"].str.split("/").str[-1]
    df_duplicated   = read_data_csv("all_items_duplicated.csv")
    df_authors      = get_df_authors()
    df_book_reviews = read_data_csv("book_reviews.csv")
    return df_dedup, df_duplicated, df_authors, df_book_reviews
    
# ── Similar publications (item details page) ───────────────────────────────
@st.cache_resource(show_spinner=False)
def similar_publications_index(data_version):
    """Word-frequency (TF-IDF) model of every title and abstract, built once and shared by all visitors.
    data_version is the data file's modification time, so new data triggers a rebuild."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    df = pd.read_csv("all_items.csv")   # read directly: the version in memory must match data_version
    df["_text"] = (df["Title"].fillna("") + " " + df["Abstract"].fillna("")).str.strip()
    df = df[df["_text"].str.len() > 10].drop_duplicates("Zotero link").reset_index(drop=True)
    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000, ngram_range=(1, 2))
    return df, vectorizer, vectorizer.fit_transform(df["_text"])


def get_related_publications(row, top_n=5):
    """The top_n items whose title and abstract are most similar to this one."""
    from sklearn.metrics.pairwise import cosine_similarity
    current_text = f"{row.get('Title', '')} {row.get('Abstract', '')}".strip()
    if not current_text:
        return pd.DataFrame()
    df, vectorizer, matrix = similar_publications_index(os.path.getmtime("all_items.csv"))
    if df.empty:
        return pd.DataFrame()
    scores = cosine_similarity(vectorizer.transform([current_text]), matrix).flatten()
    scores[(df["Zotero link"] == row.get("Zotero link", "")).to_numpy()] = -1   # never suggest the item itself
    top = np.argsort(scores)[::-1][:top_n]
    top_df = df.iloc[top].copy()
    top_df["_score"] = scores[top]
    return top_df[top_df["_score"] > 0]


# ── Collection profile page ──────────────────────────────────────────────────
collection_profile_key = st.query_params.get("collection", "")

# Only trigger early-exit if it's a known collection key
# (prevents conflict with search_collection() which also uses ?collection=)
if collection_profile_key and collection_profile_key in COLLECTION_KEY_MAP:
    df_dedup_cp, df_duplicated_cp, _, _ = load_data()

    if st.button("← Back to search"):
        st.query_params.clear()
        st.rerun()

    render_collection_profile(
        collection_profile_key,
        df_dedup_cp,
        df_duplicated_cp,
    )

    st.write("---")
    display_custom_license()
    st.stop()


item_key = st.query_params.get("item", "")

if item_key:
    if st.button("← Back to home"):
        st.query_params.clear()
        st.rerun()

    # Load only what's needed — no spinner, no full load_data()
    df_dedup = read_data_csv("all_items.csv")
    df_dedup["parentKey"] = df_dedup["Zotero link"].str.split("/").str[-1]

    item = df_dedup[df_dedup["parentKey"] == item_key]
    if not item.empty:
        row = item.iloc[0]

        st.subheader(row["Title"], anchor=False)
        st.divider()

        def _safe(val):
            return "" if pd.isna(val) or str(val).strip() in ("", "nan", "NaN") else str(val).strip()

        col1, col2 = st.columns(2)
        with col1:
            authors_raw = _safe(row.get('FirstName2'))
            if authors_raw:
                author_list = [a.strip() for a in authors_raw.split(",")]
                author_links = " · ".join(
                    f"[{a}]({BASE_URL}/?author_profile={author_to_slug(_resolve_author(a))})"
                    for a in author_list if a
                )
                st.markdown(f"**Authors:** {author_links}")
            else:
                st.markdown("**Authors:** N/A")

            st.markdown(f"**Publication type:** {_safe(row.get('Publication type')) or 'N/A'}")
            date_published = _safe(row.get('Date published'))
            if date_published:
                try:
                    date_published_fmt = pd.to_datetime(date_published, utc=True).strftime("%d %B %Y")
                except Exception:
                    date_published_fmt = date_published
            else:
                date_published_fmt = 'N/A'
            st.markdown(f"**Date published:** {date_published_fmt}")
            date_added = _safe(row.get('Date added'))
            if date_added:
                try:
                    date_added_fmt = pd.to_datetime(date_added).strftime("%d %B %Y")
                except Exception:
                    date_added_fmt = date_added
                st.markdown(f"**Date added to IntelArchive:** {date_added_fmt}")
            pub_type = _safe(row.get('Publication type'))

            if pub_type == "Book chapter":
                book_title = _safe(row.get('Book_title'))
                if book_title:
                    st.markdown(f"**Book title:** {book_title}")

            if pub_type == "Thesis":
                thesis_type = _safe(row.get('Thesis_type'))
                university  = _safe(row.get('University'))
                if thesis_type:
                    st.markdown(f"**Thesis type:** {thesis_type}")
                if university:
                    st.markdown(f"**University:** {university}")

            publisher = _safe(row.get('Publisher'))
            journal   = _safe(row.get('Journal'))
            if journal:
                st.markdown(f"**Journal:** {journal}")
            elif publisher:
                st.markdown(f"**Publisher:** {publisher}")

        with col2:
            citation_val = row.get('Citation', 0)
            citation_int = 0 if pd.isna(citation_val) else int(float(citation_val))
            st.markdown(f"**Citations:** {citation_int}")
            st.markdown(f"**OA status:** {'Open Access' if row.get('OA status') else 'Not OA'}")

            # Load duplicated df to get all collections for this item
            df_dup_item = read_data_csv("all_items_duplicated.csv")
            df_dup_item["parentKey"] = df_dup_item["Zotero link"].str.split("/").str[-1]
            item_collections = df_dup_item[df_dup_item["parentKey"] == item_key][
                ["Collection_Name", "Collection_Link", "Collection_Key"]
            ].drop_duplicates()

            if not item_collections.empty:
                collection_links = []
                for _, col_row in item_collections.iterrows():
                    col_name = str(col_row.get("Collection_Name", "")).strip()
                    col_link = str(col_row.get("Collection_Link", "")).strip()
                    col_key  = str(col_row.get("Collection_Key", "")).strip()
                    if col_name and col_name not in ("nan", ""):
                        clean_name = re.sub(r"^\d+[\.\d]*\s*", "", col_name).strip()
                        app_link   = f"{BASE_URL}/?collection={col_key}"
                        collection_links.append(f"[{clean_name}]({app_link})")
                
                st.markdown(f"**Collections:** {' | '.join(collection_links)}")
            else:
                st.markdown("**Collections:** N/A")

            # ── External links ──────────────────────────────────────────────────
            st.markdown("**External links:**")

            links_md = []

            zotero_link = _safe(row.get('Zotero link'))
            if zotero_link:
                links_md.append(f"[:red-badge[Zotero link]]({zotero_link})")

            pub_link = _safe(row.get('Link to publication'))
            if pub_link:
                links_md.append(f"[:blue-badge[Publication link]]({pub_link})")
            elif library_search_link(row):          # a book with no link: search library catalogues
                links_md.append(f"[:gray-badge[Find in a library]]({library_search_link(row)})")

            oa_link = _safe(row.get('OA_link')).replace(" ", "%20")
            if oa_link:
                links_md.append(f"[:green-badge[OA version]]({oa_link})")

            citation_link = _safe(row.get('Citation_list'))
            if citation_link and citation_int > 0:
                links_md.append(f"[:orange-badge[Cited by {citation_int}]]({citation_link})")

            reviews_map = load_reviews_map()
            parent_key  = _safe(row.get('parentKey'))
            if not parent_key:
                parent_key = zotero_link.rstrip("/").split("/")[-1] if zotero_link else ""

            if reviews_map and parent_key:
                review_links = reviews_map.get(parent_key, [])
                if len(review_links) == 1:
                    links_md.append(f"[:violet-badge[Book review]]({review_links[0]})")
                else:
                    for i, link in enumerate(review_links, 1):
                        links_md.append(f"[:violet-badge[Book review {i}]]({link})")

            st.markdown(" ".join(links_md))

        st.divider()
        st.markdown("**Abstract:**")
        st.info(row.get("Abstract", "No abstract available"))

        st.divider()
        st.markdown("**Cite this publication:**")

        # Get the zotero item key and look up citation format
        zotero_item_key = _safe(row.get('Zotero link')).replace(
            "https://www.zotero.org/groups/intelarchive_intelligence_studies_database/items/", ""
        )

        df_zot = read_data_csv("zotero_citation_format.csv")
        citation_row = df_zot[df_zot["zotero_item_key"] == zotero_item_key]

        if not citation_row.empty:
            display_bibliographies(citation_row)
        else:
            st.info("Citation format not available for this item.")

    else:
        st.warning("Publication not found.")

    st.divider()
    st.markdown("**Similar publications:**")

    with st.spinner("Finding related publications..."):
        related = get_related_publications(row, top_n=5)

    if not related.empty:
        reviews_map_rel = load_reviews_map()
        for i, (_, rel_row) in enumerate(related.iterrows(), 1):
            st.write(
                f"{i}) {format_entry(rel_row, include_citation=True, reviews_map=reviews_map_rel, base_url=BASE_URL)}"
            )
    else:
        st.info("No related publications found.")

    st.write("---")
    display_custom_license()
    
    st.stop()

# ── Author profile page ─────────────────────────────────────────────────────
author_profile_slug = st.query_params.get("author_profile", "")

if author_profile_slug:
    df_dedup_ap, df_duplicated_ap, df_authors_ap, _ = load_data()

    matched_author = slug_to_author(
        author_profile_slug,
        df_authors_ap["Author_name"].unique().tolist()
    )

    if st.button("← Back to search"):
        st.query_params.clear()
        st.rerun()

    if not matched_author:
        st.warning("Author not found.")
        st.stop()

    render_author_profile(
        matched_author,
        df_dedup_ap,
        df_duplicated_ap,
        df_authors_ap,
    )

    st.write("---")
    display_custom_license()
    st.stop()



with st.spinner("Retrieving data..."):
    df_dedup, df_duplicated, df_authors, df_book_reviews = load_data()

# ── Everything below is OUTSIDE the spinner ─────────────────────────────────
col1, col2, col3 = st.columns([3, 5, 8])
with col3:
    with st.expander("Introduction"):
        st.info(intro)

df_intro = df_dedup.copy()
df_intro["Date added"] = pd.to_datetime(df_intro["Date added"])
current_date = pd.to_datetime("now", utc=True)
items_this_month = df_intro[
    (df_intro["Date added"].dt.year  == current_date.year) &
    (df_intro["Date added"].dt.month == current_date.month)
]
with col1:
    st.metric(
        label="Number of items in the library", 
        value=f"{len(df_intro):,}",
        delta=len(items_this_month),
        help=f"**{len(items_this_month)}** items added in {current_date.strftime('%B %Y')}",
    )

latest_added = df_intro["Date added"].max()
st.write("The library last updated on **" + latest_added.strftime("%d/%m/%Y, %H:%M") + "**")

with col2:
    with st.popover("More metrics"):
        citation_count  = df_dedup["Citation"].sum()
        non_nan_cited   = df_dedup.dropna(subset=["Citation_list"])
        citation_mean   = non_nan_cited["Citation"].mean()
        citation_median = non_nan_cited["Citation"].median()
        outlier_count   = int((df_dedup["Citation"] > 1000).sum())
        avg_wo_outliers = round(df_dedup.loc[df_dedup["Citation"] < 1000, "Citation"].mean(), 2)

        st.metric(label="Number of citations", value=int(citation_count),
                    help="Citations from [OpenAlex](https://openalex.org/).")
        st.metric(label="Average citation",
                    value=round(df_dedup["Citation"].mean(), 2),
                    help=f"**{outlier_count}** outliers >1000. Without outliers: **{avg_wo_outliers}**. Median: **{round(citation_median,1)}**.")

        ja = df_dedup[df_dedup["Publication type"] == "Journal article"]
        oa_ratio = (ja["OA status"].sum() / len(ja) * 100) if len(ja) else 0
        st.metric(label="Open access coverage", value=f"{int(oa_ratio)}%", help="Journal articles only")
        st.metric(label="Number of publication types", value=int(df_dedup["Publication type"].nunique()))

        df_no_thesis = df_dedup[df_dedup["Publication type"] != "Thesis"]
        expanded      = split_and_expand(df_no_thesis["FirstName2"])
        author_no     = len(expanded)
        item_count    = len(df_no_thesis)
        st.metric(label="Number of authors", value=int(author_no))
        st.metric(label="Author/publication ratio", value=round(author_no / item_count, 2))
        multi = df_no_thesis["FirstName2"].astype(str).apply(lambda x: "," in x).sum()
        st.metric(label="Collaboration ratio", value=f"{round(multi/item_count*100,1)}%")


sidebar_content()

# ─────────────────────────────────────────────────────────────────────────────
# Smart search (beta): shown under "Search" when the Smart search toggle is on
# ─────────────────────────────────────────────────────────────────────────────
@st.fragment
def render_smart_search():
    reviews_map = load_reviews_map()
    st.caption(
        "Experimental. Describe what you're looking for in plain language. Smart search finds "
        "items by meaning, so results don't need to contain your exact words. It points you to "
        "sources; it doesn't write answers. For exact words or names, turn Smart search off."
    )
    if "smart_query" not in st.session_state:
        st.session_state["smart_query"] = st.query_params.get("smart_query", "")

    def sync_smart_url():
        params = {"mode": "smart"}
        if st.session_state.get("smart_query", "").strip():
            params["smart_query"] = st.session_state["smart_query"].strip()
        st.query_params.from_dict(params)

    query = st.text_input(
        "What are you looking for?",
        key="smart_query",
        placeholder="Why intelligence agencies fail to warn of surprise attacks",
        on_change=sync_smart_url,
    )
    st.caption("Try: *spying on allies* · *recruiting human sources* · "
               "*oversight of intelligence agencies after 9/11*")

    if not query.strip():
        return

    c1, c2 = st.columns([1, 3])
    with c1:
        n_results = st.selectbox("Results", [20, 50, 100], key="smart_n")
    with c2:
        sm_types = st.multiselect("Publication type", sorted(df_dedup["Publication type"].dropna().unique()),
                                  key="smart_types", placeholder="Any type")

    items = df_dedup.copy()
    items["key"] = items["Zotero link"].astype(str).str.rstrip("/").str.split("/").str[-1].str.upper()
    items = items.drop_duplicates("key")
    try:
        with st.spinner("Searching by meaning..."):
            hits, rare_words = smart_search(query.strip(), items, top_k=max(300, n_results * 3))
    except Exception as e:
        st.error("Smart search isn't available right now. Please try again later, or turn Smart search off.")
        print(f"Smart search error: {e}")
        return

    results = hits.merge(items, on="key", how="inner")
    if sm_types:
        results = results[results["Publication type"].isin(sm_types)]
    results = results.head(n_results)

    if results.empty:
        st.info("No matching items found. Try describing the topic differently.")
        return

    summary = f"**{len(results)}** closest matches, most relevant first."
    if rare_words:
        summary += " Extra weight given to: " + ", ".join(f"*{w.capitalize()}*" for w in rare_words) + "."
    st.write(summary)
    for i, (_, row) in enumerate(results.iterrows(), 1):
        st.markdown(f"{i}) {format_entry(row, include_citation=True, reviews_map=reviews_map, base_url=BASE_URL)}",
                    unsafe_allow_html=True)
        if isinstance(row.get("mentions"), list):
            st.caption("Mentions: " + ", ".join(w.capitalize() for w in row["mentions"]))


# The open tab is kept in the address bar (?tab=Dashboard), so the Dashboard can be linked to.
# Labels are plain words because the link uses them as they are.
LINKED_WIDGET_PARAMS = {"tab", "section"}   # kept in the address by Streamlit itself


def publications_open():
    return st.session_state.get("tab", "Publications") == "Publications"


def set_search_link(params):
    """Put a search in the address, but only while the Publications tab is open."""
    if publications_open():
        st.query_params.from_dict(params)


def clear_search_link():
    if publications_open():
        st.query_params.clear()


def on_tab_change():
    """Moving to the Dashboard sets the search part of the address aside; coming back restores it."""
    if st.session_state.get("tab") == "Dashboard":
        saved = {k: st.query_params.get_all(k) for k in list(st.query_params.keys())
                 if k not in LINKED_WIDGET_PARAMS}
        st.session_state["search_link_saved"] = saved
        for k in saved:
            del st.query_params[k]
    else:
        for k, v in st.session_state.pop("search_link_saved", {}).items():
            st.query_params[k] = v if len(v) > 1 else v[0]


tab1, tab2 = st.tabs(["Publications", "Dashboard"], key="tab", bind="query-params",
                     on_change=on_tab_change)

# A dashboard section only belongs in the address while the Dashboard is open: remove any leftover
# (e.g. from a refresh, a bookmark or the browser's history) while Publications is showing.
if publications_open() and "section" in st.query_params:
    try:
        del st.query_params["section"]
    except Exception:
        pass

# ════════════════════════════════════════════════════════════════════════
# TAB 1
# ════════════════════════════════════════════════════════════════════════
with tab1:
    col1, col2 = st.columns([6, 2])
    with col1:

        @st.fragment
        def search_options_main_menu():
            def parse_search_terms(search_term):
                """Tokenise search input into a flat list for the recursive parser."""
                tokens = []
                for tok in re.findall(r'(?:"[^"]*"|\S+)', search_term):
                    if tok.startswith("(") and len(tok) > 1:
                        tokens.append("(")
                        tokens.append(tok[1:])
                    elif tok.endswith(")") and len(tok) > 1:
                        tokens.append(tok[:-1])
                        tokens.append(")")
                    else:
                        tokens.append(tok)
                return [t for t in tokens if t]


            def apply_boolean_search(df, tokens, search_in):
                if not tokens:
                    return df

                def term_mask(df, term):
                    """Return a boolean Series: does this term match each row?"""
                    if "*" in term:
                        pattern = flexible_pattern(term).replace(r"\*", r"\w*")   # any dash/apostrophe matches any
                        regex = rf"(?i)\b{pattern}"
                    else:
                        escaped = flexible_pattern(term)   # literal, but any dash/apostrophe matches any
                        # Only use word boundaries if term starts/ends with word characters
                        prefix = r"\b" if re.match(r"\w", term[0]) else ""
                        suffix = r"\b" if re.match(r"\w", term[-1]) else ""
                        regex = rf"(?i){prefix}{escaped}{suffix}"

                    title_match = df["Title"].str.contains(regex, na=False, regex=True)
                    if search_in == "Title and abstract":
                        abs_match = df["Abstract"].str.contains(regex, na=False, regex=True)
                        return title_match | abs_match
                    return title_match

                def near_mask(df, term1, term2, n):
                    """Return a boolean Series: do term1 and term2 appear within n words?"""
                    cols = ["Title", "Abstract"] if search_in == "Title and abstract" else ["Title"]
                    def check(text):
                        if not isinstance(text, str):
                            return False
                        words = text.lower().split()
                        p1 = [i for i, w in enumerate(words) if re.search(rf"\b{flexible_pattern(term1.lower())}\b", w)]
                        p2 = [i for i, w in enumerate(words) if re.search(rf"\b{flexible_pattern(term2.lower())}\b", w)]
                        return any(abs(a - b) <= n for a in p1 for b in p2)
                    mask = df[cols[0]].apply(check)
                    for col in cols[1:]:
                        mask = mask | df[col].apply(check)
                    return mask

                import pandas as pd

                # ── Recursive descent parser ────────────────────────────────────────────
                pos = [0]  # use list so nested functions can mutate it

                def peek():
                    while pos[0] < len(tokens) and tokens[pos[0]] == "":
                        pos[0] += 1
                    return tokens[pos[0]] if pos[0] < len(tokens) else None

                def consume():
                    tok = peek()
                    pos[0] += 1
                    return tok

                def parse_expr():
                    return parse_or()

                def parse_or():
                    left = parse_and()
                    while peek() == "OR":
                        consume()
                        right = parse_and()
                        left = left | right
                    return left

                def parse_and():
                    left = parse_not()
                    while peek() not in (None, "OR", ")"):
                        if peek() == "AND":
                            consume()
                        right = parse_not()
                        left = left & right
                    return left

                def parse_not():
                    if peek() == "NOT":
                        consume()
                        operand = parse_atom()
                        return ~operand
                    return parse_atom()
                def parse_atom():
                    tok = peek()
                    if tok is None:
                        return pd.Series([False] * len(df), index=df.index)
                    if tok == "(":
                        consume()  # eat "("
                        result = parse_expr()
                        if peek() == ")":
                            consume()  # eat ")"
                        return result
                    # Check for NEAR: term1 NEAR/N term2
                    if pos[0] + 1 < len(tokens) and re.match(r"^NEAR/\d+$", tokens[pos[0] + 1] or "", re.I):
                        term1 = consume()
                        near_tok = consume()
                        n = int(re.search(r"\d+", near_tok).group())
                        term2 = consume()
                        return near_mask(df, term1, term2, n)
                    # Plain term or quoted phrase
                    consume()
                    term = tok.strip('"')
                    return term_mask(df, term)

                try:
                    mask = parse_expr()
                    return df[mask]
                except Exception:
                    return pd.DataFrame()


            st.header("Search in database", anchor=False)
            st.write('<style>div.row-widget.stRadio > div{flex-direction:row;}</style>', unsafe_allow_html=True)

            OPTION_MAP = {
                0: "Search",
                1: "Search author",
                2: "Search collection",
                3: "Publication types",
                4: "Search journal",
                5: "Publication year",
                6: "Cited papers",
            }
            qp = st.query_params

            if qp.get("author_preview"):
                default_pill = 1
            elif qp.get("collection_preview"):
                default_pill = 2
            elif qp.get("type"):
                default_pill = 3
            elif qp.get("journal"):
                default_pill = 4
            elif qp.get("year_from") or qp.get("year_to"):
                default_pill = 5
            elif qp.get("query") or qp.get("mode") == "smart":
                default_pill = 0
            else:
                default_pill = 0

            if "search_pills" not in st.session_state:
                st.session_state["search_pills"] = default_pill

            search_option = st.pills(
                "Select search option",
                options=list(OPTION_MAP.keys()),
                format_func=lambda o: OPTION_MAP[o],
                selection_mode="single",
                key="search_pills",  # starting value comes from session state, set just above
            )

            # ================================================================
            # 0 – KEYWORD SEARCH
            # ================================================================
            if search_option == 0:
                # Clear any non-keyword params when switching to keyword search
                non_keyword_params = {"author", "collection", "type", "journal", "year_from", "year_to"}
                if any(k in st.query_params for k in non_keyword_params):
                    clear_search_link()
                # Clear stale session state
                for key in ["auth_types", "auth_sort", "report_author_state",
                            "col_types", "col_sort", "type_sort",
                            "journal_sort", "year_sort", "cited_sort"]:
                    st.session_state.pop(key, None)
                st.subheader("Search", anchor=False, divider="blue")

                def on_smart_toggle():
                    # Each mode keeps its own link: smart search uses mode=smart&smart_query=...
                    if st.session_state.get("smart_mode"):
                        params = {"mode": "smart"}
                        if st.session_state.get("smart_query", "").strip():
                            params["smart_query"] = st.session_state["smart_query"].strip()
                        set_search_link(params)
                    else:
                        clear_search_link()
                        for k in ("search_term", "search_term_input", "search_in"):
                            st.session_state.pop(k, None)

                if "smart_mode" not in st.session_state:
                    st.session_state["smart_mode"] = qp.get("mode") == "smart"
                smart_mode = st.toggle(
                    "Smart search (beta)",
                    key="smart_mode",
                    on_change=on_smart_toggle,
                    help="Off: search for exact keywords. On: describe what you're looking for "
                         "in plain language and find items by meaning.",
                )


                @st.fragment
                def search_keyword():
                    reviews_map = load_reviews_map()

                    @st.dialog("Search guide")
                    def guide(_):
                        st.write("""
                            **Operators:** AND, OR, NOT  
                            **Grouping:** (cia OR mi6) AND humint  
                            **Exact phrase:** "covert action"  
                            **Wildcard:** intel* (matches intelligence, intelligent...)  
                            **Proximity:** cia NEAR/5 humint (within 5 words)  
                            **Example:** (cia OR mi6) AND NOT "cold war"
                        """)

                    if "guide" not in st.session_state:
                        if st.button("Search guide"):
                            guide("Search guide")

                    # ── Result filters (kept in the URL so filtered searches can be shared) ──
                    KW_FILTER_KEYS = ["kw_types", "kw_years", "kw_journals", "kw_collections", "kw_cited", "kw_oa"]

                    def keyword_params():
                        """Search words, report toggle and active filters, as URL parameters."""
                        params = {
                            "search_in": st.session_state.search_in,
                            "query":     st.session_state.search_term,
                        }
                        if st.session_state.get("report_keyword_state", False):
                            params["report"] = "1"
                        if st.session_state.get("kw_types"):
                            params["f_type"] = list(st.session_state["kw_types"])
                        if st.session_state.get("kw_journals"):
                            params["f_journal"] = list(st.session_state["kw_journals"])
                        if st.session_state.get("kw_collections"):
                            params["f_col"] = list(st.session_state["kw_collections"])
                        yr = st.session_state.get("kw_years")
                        yr_full = st.session_state.get("kw_years_full")
                        if yr and yr_full and tuple(yr) != tuple(yr_full):
                            params["f_from"], params["f_to"] = str(yr[0]), str(yr[1])
                        if st.session_state.get("kw_cited"):
                            params["f_cited"] = "1"
                        if st.session_state.get("kw_oa"):
                            params["f_oa"] = "1"
                        return params

                    def sync_filter_params():
                        set_search_link(keyword_params())

                    def clear_kw_filters():
                        for k in KW_FILTER_KEYS:
                            st.session_state.pop(k, None)

                    def reset_keyword_search():
                        """Reset button: clear the search words and every filter, back to an empty search."""
                        st.session_state.search_term = ""
                        st.session_state.search_term_input = ""
                        clear_kw_filters()
                        for k in ("kw_filters_for", "kw_years_full", "report_keyword_state"):
                            st.session_state.pop(k, None)
                        clear_search_link()

                    def update_search_params():
                        st.session_state.search_term = st.session_state.search_term_input
                        clear_kw_filters()   # a new search starts without filters
                        st.session_state.pop("kw_filters_for", None)
                        set_search_link(keyword_params())

                    for k, default in [("search_term",       qp.get("query",     "")),
                                        ("search_in",         qp.get("search_in", "Title")),
                                        ("search_term_input", qp.get("query",     ""))]:
                        if k not in st.session_state:
                            st.session_state[k] = default

                    search_options = ["Title", "Title and abstract"]
                    try:
                        si_index = search_options.index(qp.get("search_in", "Title"))
                    except ValueError:
                        si_index = 0

                    cols, cola = st.columns([2, 6])
                    with cols:
                        st.session_state.search_in = st.selectbox(
                            "Search in", search_options, index=si_index,
                            on_change=update_search_params,
                        )
                    with cola:
                        st.text_input(
                            "Search keywords in titles or abstracts",
                            st.session_state.search_term_input,
                            key="search_term_input",
                            placeholder="Type your keyword(s)",
                            on_change=update_search_params,
                        )

                    search_term = st.session_state.search_term.strip()
                    filter_area = st.container()   # filter row, filled in once results are known
                    chip_area   = st.container()   # active filters

                    if not search_term:
                        st.session_state.pop("report_keyword_state", None)  # ← reset on clear
                        st.info("Please enter a keyword to search in title or abstract.")
                        return

                    with st.status(f"Searching publications for '**{search_term}**'...", expanded=True) as status:
                        tokens      = parse_search_terms(search_term)
                        df_csv      = df_duplicated.copy()
                        filtered_df = apply_boolean_search(df_csv, tokens, st.session_state.search_in)
                        filtered_df_for_collections = filtered_df.copy()
                        filtered_df = filtered_df.drop_duplicates()

                        if not filtered_df.empty and "Date published" in filtered_df.columns:
                            filtered_df["Date published"] = parse_date_column(filtered_df["Date published"])
                            filtered_df["Date published"] = filtered_df["Date published"].fillna("")
                            filtered_df = sort_by_date(filtered_df).sort_values(
                                ["No date flag", "Date published"], ascending=[True, True])

                        # ── Filter options come from the keyword results ──────────────
                        types       = sorted(filtered_df["Publication type"].dropna().unique())
                        collections = sorted(filtered_df["Collection_Name"].dropna().unique())
                        journals    = sorted({j.strip() for j in filtered_df["Journal"].dropna().astype(str) if j.strip()})
                        pub_years   = pd.to_numeric(filtered_df["Date published"].astype(str).str[:4], errors="coerce")
                        min_y = int(pub_years.min()) if pub_years.notna().any() else None
                        max_y = int(pub_years.max()) if pub_years.notna().any() else None
                        has_year_range = min_y is not None and min_y < max_y

                        # Set filters from the URL once per search (e.g. a shared link)
                        if st.session_state.get("kw_filters_for") != search_term:
                            st.session_state["kw_filters_for"] = search_term
                            st.session_state["kw_types"]       = [v for v in qp.get_all("f_type") if v in types]
                            st.session_state["kw_journals"]    = [v for v in qp.get_all("f_journal") if v in journals]
                            st.session_state["kw_collections"] = [v for v in qp.get_all("f_col") if v in collections]
                            st.session_state["kw_cited"]       = qp.get("f_cited") == "1"
                            st.session_state["kw_oa"]          = qp.get("f_oa") == "1"
                            if has_year_range:
                                try:
                                    lo = max(min_y, min(max_y, int(qp.get("f_from", min_y))))
                                    hi = max(min_y, min(max_y, int(qp.get("f_to", max_y))))
                                except ValueError:
                                    lo, hi = min_y, max_y
                                st.session_state["kw_years"] = (min(lo, hi), max(lo, hi))
                        if has_year_range:
                            st.session_state["kw_years_full"] = (min_y, max_y)
                            yr = st.session_state.get("kw_years")
                            if not yr or yr[0] < min_y or yr[1] > max_y:
                                st.session_state["kw_years"] = (min_y, max_y)
                        else:
                            st.session_state.pop("kw_years", None)
                            st.session_state.pop("kw_years_full", None)

                        with filter_area:
                            f1, f2, f3, f4 = st.columns(4)
                            with f1:
                                st.multiselect("Publication type", types, key="kw_types",
                                               placeholder="Any type", on_change=sync_filter_params)
                            with f2:
                                if has_year_range:
                                    st.slider("Published", min_y, max_y, key="kw_years",
                                              on_change=sync_filter_params)
                                else:
                                    st.caption("Published")
                                    st.caption(str(min_y) if min_y else "No dates")
                            with f3:
                                st.multiselect("Journal", journals, key="kw_journals",
                                               placeholder="Any journal", on_change=sync_filter_params)
                            with f4:
                                st.multiselect("Collection", collections, key="kw_collections",
                                               format_func=remove_numbers, placeholder="Any collection",
                                               on_change=sync_filter_params)
                            g1, g2, g3, _ = st.columns([1.5, 1.7, 1.1, 1.7], vertical_alignment="center")
                            with g1:
                                st.checkbox("Cited items only", key="kw_cited", on_change=sync_filter_params)
                            with g2:
                                st.checkbox("Open access only", key="kw_oa", on_change=sync_filter_params,
                                            help="Items with a DOI that OpenAlex lists as open access")
                            with g3:
                                st.button("Reset", key="kw_reset_search", on_click=reset_keyword_search,
                                          icon=":material/restart_alt:",
                                          help="Clear the search words and all filters, and start a new search")

                        cs1, cs2, cs3, cs4 = st.columns(4)
                        with cs1:
                            c_metric = st.container()
                        with cs2:
                            with st.popover("More metrics"):
                                c_cit      = st.container()
                                c_cit_avg  = st.container()
                                c_oa       = st.container()
                                c_type     = st.container()
                                c_auth_no  = st.container()
                                c_auth_rat = st.container()
                                c_collab   = st.container()
                        with cs3:
                            with st.popover("Relevant themes"):
                                st.markdown("##### Top relevant publication themes")
                                fdc = filtered_df_for_collections[
                                    ["Zotero link","Collection_Key","Collection_Name","Collection_Link"]
                                ].copy()
                                fdc2 = fdc["Collection_Name"].value_counts().reset_index().head(5)
                                fdc2.columns = ["Collection_Name","Number_of_Items"]
                                fdc  = pd.merge(fdc2, fdc, on="Collection_Name", how="left").drop_duplicates("Collection_Name").reset_index(drop=True)
                                fdc["Collection_Name"] = fdc["Collection_Name"].apply(remove_numbers)
                                for i, row in fdc.iterrows():
                                    st.caption(f"{i+1}) [{row['Collection_Name']}]({row['Collection_Link']}) {row['Number_of_Items']} items")
                        with cs4:
                            with st.popover("Sort and view"):
                                c_dl         = st.container()
                                display_abstracts = st.checkbox("Display abstracts")
                                view         = st.radio("View as:", ("Basic list","Table","Bibliography"), horizontal=True)

                        # ── Apply the filters ────────────────────────────────────────
                        sel_types = st.session_state.get("kw_types") or []
                        sel_jour  = st.session_state.get("kw_journals") or []
                        sel_cols  = st.session_state.get("kw_collections") or []
                        sel_years = st.session_state.get("kw_years")
                        if sel_types:
                            filtered_df = filtered_df[filtered_df["Publication type"].isin(sel_types)]
                        if sel_jour:
                            filtered_df = filtered_df[filtered_df["Journal"].astype(str).str.strip().isin(sel_jour)]
                        if sel_cols:
                            filtered_df = filtered_df[filtered_df["Collection_Name"].isin(sel_cols)]
                        years_narrowed = has_year_range and sel_years and tuple(sel_years) != (min_y, max_y)
                        if years_narrowed:
                            yrs = pd.to_numeric(filtered_df["Date published"].astype(str).str[:4], errors="coerce")
                            filtered_df = filtered_df[yrs.between(sel_years[0], sel_years[1])]
                        if st.session_state.get("kw_cited"):
                            filtered_df = filtered_df[(filtered_df["Citation"].notna()) & (filtered_df["Citation"] != 0)]
                        if st.session_state.get("kw_oa"):
                            filtered_df = filtered_df[filtered_df["OA status"] == True]
                        filtered_df = filtered_df.drop_duplicates(subset=["Zotero link"], keep="first")
                        num_items   = len(filtered_df)

                        # ── Active filters as chips (click one to remove it) ─────────
                        chips = {}
                        for v in sel_types:
                            chips[v] = ("kw_types", v)
                        if years_narrowed:
                            chips[f"{sel_years[0]}–{sel_years[1]}"] = ("kw_years", None)
                        for v in sel_jour:
                            chips[v] = ("kw_journals", v)
                        for v in sel_cols:
                            chips[remove_numbers(v)] = ("kw_collections", v)
                        if st.session_state.get("kw_cited"):
                            chips["Cited only"] = ("kw_cited", None)
                        if st.session_state.get("kw_oa"):
                            chips["Open access only"] = ("kw_oa", None)

                        def remove_chips(chip_key, chip_map):
                            still_on = set(st.session_state.get(chip_key) or [])
                            for label, (key, value) in chip_map.items():
                                if label in still_on:
                                    continue
                                if key == "kw_years":
                                    st.session_state["kw_years"] = tuple(st.session_state["kw_years_full"])
                                elif value is None:
                                    st.session_state[key] = False
                                else:
                                    st.session_state[key] = [x for x in st.session_state.get(key, []) if x != value]
                            sync_filter_params()

                        def clear_all_filters():
                            for key in ("kw_types", "kw_journals", "kw_collections"):
                                st.session_state[key] = []
                            st.session_state["kw_cited"] = st.session_state["kw_oa"] = False
                            if st.session_state.get("kw_years_full"):
                                st.session_state["kw_years"] = tuple(st.session_state["kw_years_full"])
                            sync_filter_params()

                        if chips:
                            with chip_area:
                                chip_key = "kw_chips_" + str(abs(hash(tuple(chips))))
                                ch1, ch2 = st.columns([6, 1])
                                with ch1:
                                    st.pills(
                                        f"{num_items} {'result' if num_items == 1 else 'results'} · active filters (click to remove)",
                                        options=list(chips), default=list(chips), selection_mode="multi",
                                        key=chip_key, on_change=remove_chips, args=(chip_key, chips),
                                    )
                                with ch2:
                                    st.button("Clear filters", type="tertiary", on_click=clear_all_filters,
                                              key="kw_clear_filters")

                        if num_items:
                            render_metrics(
                                filtered_df,
                                container_metric=c_metric,
                                container_citation=c_cit,
                                container_citation_average=c_cit_avg,
                                container_oa=c_oa,
                                container_type=c_type,
                                container_author_no=c_auth_no,
                                container_author_pub_ratio=c_auth_rat,
                                container_publication_ratio=c_collab,
                            )
                            csv = convert_df_to_csv(
                                filtered_df[["Publication type","Title","Abstract","Date published",
                                            "Publisher","Journal","Link to publication","Zotero link","Citation"]]
                                .assign(Abstract=lambda d: d["Abstract"].str.replace("\n"," "))
                                .reset_index(drop=True)
                            )
                            c_dl.download_button(
                                "Download search", csv,
                                f"search-result-{datetime.date.today().isoformat()}.csv",
                                mime="text/csv", key="dl-kw", icon=":material/download:",
                            )
                            if "report_keyword" not in st.session_state:
                                st.session_state["report_keyword"] = st.query_params.get("report", "0") == "1"

                            st.toggle(
                                ":material/monitoring: Generate report",
                                key="report_keyword",
                            )

                            on = st.session_state["report_keyword"]

                            # Sync session state tracker
                            st.session_state["report_keyword_state"] = on

                            # Update URL without triggering extra rerun by checking against URL directly
                            current_url_report = st.query_params.get("report", "0") == "1"
                            if on != current_url_report:
                                set_search_link(keyword_params())

                            link = "https://intelligence.streamlit.app/?" + urlencode(keyword_params(), doseq=True)
                            st.caption(f"🔗 Shareable link: [{link}]({link})")

                            if on:
                                st.info(f"Dashboard for: {search_term}")
                                render_report_charts(filtered_df, search_term, name_replacements,
                                                    show_themes=True, themes_df=fdc)
                            else:
                                filtered_df = sort_radio(filtered_df, key="kw_sort")
                                if view == "Basic list":
                                    articles = [format_entry(row, include_citation=True, reviews_map=reviews_map, base_url=BASE_URL) for _, row in filtered_df.iterrows()]
                                    abstracts = [row["Abstract"] if pd.notnull(row["Abstract"]) else "N/A" for _, row in filtered_df.iterrows()]
                                    render_paginated_list(filtered_df, articles, abstracts,
                                                        display_abstracts=display_abstracts,
                                                        search_tokens=tokens,
                                                        search_in=st.session_state.search_in)
                                elif view == "Table":
                                    st.dataframe(
                                        filtered_df[["Publication type","Title","Date published","FirstName2",
                                                    "Abstract","Publisher","Journal","Collection_Name",
                                                    "Link to publication","Zotero link"]]
                                        .rename(columns={"FirstName2":"Author(s)","Collection_Name":"Collection",
                                                        "Link to publication":"Publication link"})
                                    )
                                elif view == "Bibliography":
                                    filtered_df["zotero_item_key"] = filtered_df["Zotero link"].str.replace(
                                        "https://www.zotero.org/groups/intelarchive_intelligence_studies_database/items/","")
                                    df_zot = read_data_csv("zotero_citation_format.csv")
                                    display_bibliographies(pd.merge(filtered_df, df_zot, on="zotero_item_key", how="left"), f"Search: {search_term}")
                        else:
                            c_metric.metric(label="Number of items found", value=0)
                            st.write("No articles found with the given keyword/phrase.")

                        status.update(
                            label=f"Search found **{num_items}** {'matching source' if num_items == 1 else 'matching sources'} for '**{search_term}**'.",
                            state="complete", expanded=True,
                        )

                if smart_mode:
                    render_smart_search()
                else:
                    search_keyword()

            # ================================================================
            # 1 – AUTHOR SEARCH
            # ================================================================

            elif search_option == 1:
                st.subheader("Search author", anchor=False, divider="blue")

                # Clear stale params when switching to author search
                for key in ["search_term", "search_term_input", "search_in", "report_keyword_state",
                            "col_types", "col_sort", "type_sort",
                            "journal_sort", "year_sort", "cited_sort"]:
                    st.session_state.pop(key, None)
                    
                @st.fragment
                def search_author():
                    reviews_map    = load_reviews_map()
                    pub_counts     = df_authors["Author_name"].value_counts().to_dict()
                    sorted_authors = sorted(df_authors["Author_name"].unique(),
                                            key=lambda a: pub_counts.get(a, 0), reverse=True)
                    options = [""] + [f"{a} ({pub_counts.get(a,0)})" for a in sorted_authors]

                    # ── Only read from URL on first load ──────────────────────────
                    if "author_selectbox" not in st.session_state:
                        default_slug  = st.query_params.get("author_preview", "")
                        default_index = 0
                        if default_slug:
                            matched = slug_to_author(default_slug, [o.split(" (")[0] for o in options if o])
                            if matched:
                                default_index = next(
                                    (i for i, o in enumerate(options) if o.startswith(matched + " (")), 0
                                )
                        st.session_state["author_selectbox"] = options[default_index]

                    selected_display = st.selectbox(
                        "Select author", options,
                        key="author_selectbox",
                    )
                    selected_author = selected_display.split(" (")[0] if selected_display else None

                    if not selected_author:
                        st.write("Select an author to see items")
                        return

                    slug = author_to_slug(selected_author)

                    if "report_author_state" not in st.session_state:
                        st.session_state["report_author_state"] = st.query_params.get("report", "0") == "1"

                    # ── Only update URL if slug has changed ───────────────────────
                    if st.query_params.get("author_preview", "") != slug:
                        set_search_link({"author_preview": slug})

                    preview_link = f"{BASE_URL}/?author_preview={slug}"
                    st.caption(f"🔗 Shareable link: [{preview_link}]({preview_link})")

                    adf = df_authors[df_authors["Author_name"] == selected_author].copy()
                    adf["Date published"] = parse_date_column(adf["Date published"])
                    adf["Date published"] = adf["Date published"].fillna("")
                    adf = sort_by_date(adf).sort_values(["No date flag","Date published"], ascending=[True,True])

                    with st.expander("Click to expand", expanded=True):
                        st.subheader(f"Publications by {selected_author}", anchor=False, divider="blue")
                        st.write("*This database **may not show** all research outputs of the author.*")

                        profile_link = f"{BASE_URL}/?author_profile={slug}"
                        st.link_button("👤 View full profile", profile_link)

                        # ── Quick stats ──────────────────────────────────────────────────────
                        total_pubs   = len(adf)
                        total_cit    = int(adf["Citation"].sum()) if "Citation" in adf.columns else 0
                        top_type     = adf["Publication type"].value_counts().idxmax() if total_pubs else "N/A"

                        qs1, qs2, qs3 = st.columns(3)
                        qs1.metric("Publications", total_pubs)
                        qs2.metric("Total citations", total_cit)
                        qs3.metric("Most common type", top_type)

                        # ── Top 3 themes ─────────────────────────────────────────────────────
                        st.markdown("**Top themes:**")
                        fdc  = pd.merge(df_duplicated, adf[["Zotero link"]], on="Zotero link")
                        fdc  = fdc[["Zotero link", "Collection_Key", "Collection_Name", "Collection_Link"]]
                        fdc2 = fdc["Collection_Name"].value_counts().reset_index().head(4)
                        fdc2.columns = ["Collection_Name", "Number_of_Items"]
                        fdc2 = fdc2[fdc2["Collection_Name"] != "01 Intelligence history"].head(3)
                        fdc  = pd.merge(fdc2, fdc, on="Collection_Name", how="left") \
                                .drop_duplicates("Collection_Name").reset_index(drop=True)
                        fdc["Collection_Name"] = fdc["Collection_Name"].apply(remove_numbers)
                        theme_links = []
                        for _, row in fdc.iterrows():
                            col_key = str(row.get("Collection_Key", "")).strip()
                            app_link = f"{BASE_URL}/?collection={col_key}" if col_key else row['Collection_Link']
                            theme_links.append(f"[{row['Collection_Name']}]({app_link})")
                        st.caption(" | ".join(theme_links))

                        # ── 5 most recent publications ───────────────────────────────────────
                        st.markdown("**5 most recent publications:**")
                        recent = adf.copy()
                        recent["_sort_date"] = pd.to_datetime(
                            recent["Date published"], errors="coerce", utc=True
                        )
                        recent = recent.sort_values("_sort_date", ascending=False) \
                                    .drop(columns=["_sort_date"]).head(5)
                        for i, (_, row) in enumerate(recent.iterrows(), 1):
                            st.write(
                                f"{i}) {format_entry(row, include_citation=True, reviews_map=reviews_map, base_url=BASE_URL)}"
                            )

                        st.divider()

                search_author()

            # ================================================================
            # 2 – COLLECTION SEARCH
            # ================================================================
            elif search_option == 2:

                for key in ["search_term", "search_term_input", "search_in"]:
                    if key in st.session_state:
                        del st.session_state[key]
                st.subheader("Search collection", anchor=False, divider="blue")

                @st.fragment
                def search_collection():
                    reviews_map  = load_reviews_map()
                    df_csv_col   = df_duplicated.copy()
                    df_csv_col["Collection_Name"] = df_csv_col["Collection_Name"].apply(remove_numbers)
                    excluded     = {"KCL intelligence","Events","Journals",""}
                    col_counts   = df_csv_col["Collection_Name"].value_counts()
                    sorted_cols  = [c for c in col_counts.index if c not in excluded]
                    options      = [""] + [f"{c} [{col_counts[c]} items]" for c in sorted_cols]

                    key_to_option = {}
                    for c in sorted_cols:
                        # Find the collection key for this collection name
                        match = df_csv_col[df_csv_col["Collection_Name"] == c]["Collection_Key"].iloc[0] if len(df_csv_col[df_csv_col["Collection_Name"] == c]) > 0 else None
                        if match:
                            key_to_option[match] = f"{c} [{col_counts[c]} items]"

                    if "collection_selectbox" not in st.session_state:
                        default_key = st.query_params.get("collection_preview", "")
                        default_col_index = 0
                        if default_key and default_key in key_to_option:
                            target_option = key_to_option[default_key]
                            default_col_index = next(
                                (i for i, o in enumerate(options) if o == target_option), 0
                            )
                        st.session_state["collection_selectbox"] = options[default_col_index]

                    sel_display  = st.selectbox(
                        "Select a collection", options,
                        key="collection_selectbox",
                    )
                    selected_col = sel_display.rsplit(" [", 1)[0] if sel_display else None

                    if selected_col:
                        col_key = df_csv_col[df_csv_col["Collection_Name"] == selected_col]["Collection_Key"].iloc[0]
                        if st.query_params.get("collection_preview", "") != col_key:
                            set_search_link({"collection_preview": col_key})
                    else:
                        clear_search_link()

                    if not selected_col:
                        st.write("Pick a collection to see items")
                        return

                    cdf = df_csv_col[df_csv_col["Collection_Name"] == selected_col].copy()
                    cdf["Date published"] = parse_date_column(cdf["Date published"])
                    cdf["Date published"] = cdf["Date published"].fillna("")
                    cdf = sort_by_date(cdf).sort_values(["No date flag","Date published"], ascending=[True,True])
                    collection_link = cdf["Collection_Link"].iloc[0]

                    with st.expander("Click to expand", expanded=True):
                        st.markdown(f"#### Collection theme: {selected_col}")
                        st.write(f"*See the collection in [Zotero]({collection_link})*")

                        # ── Link to full profile ──────────────────────────────
                        profile_link = f"{BASE_URL}/?collection={col_key}"
                        st.link_button("📁 View full collection profile", profile_link)

                        # ── Quick stats ───────────────────────────────────────
                        total_items  = len(cdf)
                        total_cit    = int(cdf["Citation"].sum()) if "Citation" in cdf.columns else 0
                        top_type     = cdf["Publication type"].value_counts().idxmax() if total_items else "N/A"

                        qs1, qs2, qs3 = st.columns(3)
                        qs1.metric("Items", total_items)
                        qs2.metric("Total citations", total_cit)
                        qs3.metric("Most common type", top_type)

                        # ── Top 3 authors ──────────────────────────────────────
                        st.markdown("**Top authors:**")
                        top_authors = (
                            cdf["FirstName2"].str.split(", ")
                            .explode().str.strip()
                            .apply(_resolve_author)  # ← resolve canonical name
                            .value_counts().head(3)
                        )
                        author_links = []
                        for author, count in top_authors.items():
                            slug = author_to_slug(author)
                            author_links.append(f"[{author}]({BASE_URL}/?author_profile={slug}) ({count})")
                        st.caption(" | ".join(author_links))

                        # ── 5 most recent publications ────────────────────────
                        st.markdown("**5 most recent publications:**")
                        recent = cdf.copy()
                        recent["_sort_date"] = pd.to_datetime(
                            recent["Date published"], errors="coerce", utc=True
                        )
                        recent = recent.sort_values("_sort_date", ascending=False) \
                                       .drop(columns=["_sort_date"]).head(5)
                        reviews_map_col = load_reviews_map()
                        for i, (_, row) in enumerate(recent.iterrows(), 1):
                            st.write(
                                f"{i}) {format_entry(row, include_citation=True, reviews_map=reviews_map_col, base_url=BASE_URL)}"
                            )

                        st.divider()
                        st.caption(f"🔗 Shareable link: [{BASE_URL}/?collection_preview={col_key}]({BASE_URL}/?collection_preview={col_key})")

                search_collection()

            # ================================================================
            # 3 – PUBLICATION TYPES
            # ================================================================
            elif search_option == 3:
                for key in ["type_selectbox"]:
                    st.session_state.pop(key, None)
                st.subheader("Publication types", anchor=False, divider="blue")

                @st.fragment
                def type_selection():
                    reviews_map  = load_reviews_map()
                    unique_types = [""] + list(df_authors["Publication type"].unique())

                    # Pre-select from URL if ?type= is present
                    if "type_selectbox" not in st.session_state:
                        default_type       = st.query_params.get("type", "").replace("+", " ")
                        default_type_index = 0
                        if default_type and default_type in unique_types:
                            default_type_index = unique_types.index(default_type)
                        st.session_state["type_selectbox"] = unique_types[default_type_index]

                    selected_type = st.selectbox(
                        "Select a publication type", unique_types,
                        key="type_selectbox",
                    )

                    if selected_type:
                        set_search_link({"type": selected_type})
                        encoded = selected_type.replace(" ", "+")
                        link    = f"https://intelligence.streamlit.app/?type={encoded}"
                        st.caption(f"🔗 Shareable link: [{link}]({link})")
                    else:
                        clear_search_link()

                    if not selected_type:
                        st.write("Pick a publication type to see items")
                        return

                    # Only runs after selected_type is confirmed
                    tdf = df_dedup[df_dedup["Publication type"] == selected_type].copy()
                    tdf["Date published"] = parse_date_column(tdf["Date published"])
                    tdf["Date published"] = tdf["Date published"].fillna("")
                    tdf = sort_by_date(tdf).sort_values(["No date flag","Date published"], ascending=[True,True])

                    with st.expander("Click to expand", expanded=True):
                        st.subheader(f"Publication type: {selected_type}", anchor=False, divider="blue")
                        if selected_type == "Thesis":
                            st.warning("Links to PhD theses may not work due to the [British Library cyber incident](https://www.bl.uk/cyber-incident/).")

                        ct1, ct2, ct3, ct4 = st.columns(4)
                        with ct1: c_m = st.container()
                        with ct2:
                            with st.popover("More metrics"):
                                c_cit      = st.container()
                                c_oa       = st.container()
                                c_collab   = st.container()
                                c_auth_no  = st.container()
                                c_auth_rat = st.container()
                        with ct3:
                            with st.popover("Relevant themes"):
                                st.markdown("##### Top relevant publication themes")
                                fdc  = pd.merge(df_duplicated, tdf[["Zotero link"]], on="Zotero link")
                                fdc  = fdc[["Zotero link","Collection_Key","Collection_Name","Collection_Link"]]
                                fdc2 = fdc["Collection_Name"].value_counts().reset_index().head(10)
                                fdc2.columns = ["Collection_Name","Number_of_Items"]
                                fdc  = pd.merge(fdc2, fdc, on="Collection_Name", how="left").drop_duplicates("Collection_Name").reset_index(drop=True)
                                fdc["Collection_Name"] = fdc["Collection_Name"].apply(remove_numbers)
                                for i, row in fdc.iterrows():
                                    st.caption(f"{i+1}) [{row['Collection_Name']}]({row['Collection_Link']}) {row['Number_of_Items']} items")
                        with ct4:
                            with st.popover("Filters and more"):
                                c_dl = st.container()
                                if selected_type == "Thesis":
                                    thesis_types = [""] + list(tdf["Thesis_type"].unique())
                                    sel_thesis   = st.selectbox("Select a thesis type", thesis_types)
                                    if sel_thesis:
                                        tdf = tdf[tdf["Thesis_type"] == sel_thesis]
                                    unis    = [""] + sorted(tdf["University"].astype(str).unique().tolist())
                                    sel_uni = st.selectbox("Select a university", unis)
                                    if sel_uni:
                                        tdf = tdf[tdf["University"] == sel_uni]
                                view = st.radio("View as:", ("Basic list","Table","Bibliography"), horizontal=True)

                        render_metrics(tdf, container_metric=c_m, container_citation=c_cit,
                                        container_citation_average=st.container(),
                                        container_oa=c_oa, container_author_no=c_auth_no,
                                        container_author_pub_ratio=c_auth_rat,
                                        container_publication_ratio=c_collab)

                        csv = convert_df_to_csv(
                            tdf[["Publication type","Title","Abstract","Date published",
                                    "Publisher","Journal","Link to publication","Zotero link","Citation"]]
                            .assign(Abstract=lambda d: d["Abstract"].str.replace("\n"," "))
                            .reset_index(drop=True)
                        )
                        c_dl.download_button(
                            "Download", csv,
                            f"{selected_type}_{datetime.date.today().isoformat()}.csv",
                            mime="text/csv", key="dl-type", icon=":material/download:",
                        )

                        on = st.toggle(":material/monitoring: Generate report")
                        if on and len(tdf):
                            st.info(f"Report for {selected_type}")
                            render_report_charts(tdf, selected_type, name_replacements,
                                                    show_themes=True, themes_df=fdc)
                        else:
                            tdf = sort_radio(tdf, key="type_sort")
                            if len(tdf) > 20 and st.checkbox("Show only first 20 items (untick to see all)", value=True):
                                tdf = tdf.head(20)
                            if view == "Basic list":
                                for i, row in tdf.iterrows():
                                    st.write(f"{i+1}) {format_entry(row, include_citation=True, reviews_map=reviews_map)}")
                            elif view == "Table":
                                st.dataframe(
                                    tdf[["Publication type","Title","Date published","FirstName2",
                                            "Abstract","Link to publication","Zotero link"]]
                                    .rename(columns={"FirstName2":"Author(s)","Link to publication":"Publication link"})
                                )
                            elif view == "Bibliography":
                                tdf["zotero_item_key"] = tdf["Zotero link"].str.replace(
                                    "https://www.zotero.org/groups/intelarchive_intelligence_studies_database/items/","")
                                df_zot = read_data_csv("zotero_citation_format.csv")
                                display_bibliographies(pd.merge(tdf, df_zot, on="zotero_item_key", how="left"), f"Publication type: {selected_type}")

                type_selection()

            # ================================================================
            # 4 – f"Publications in {', '.join(journals)}" SEARCH
            # ================================================================
            elif search_option == 4:
                st.subheader("Search journal", anchor=False, divider="blue")

                @st.fragment
                def search_journal():
                    df_ja   = df_dedup[df_dedup["Publication type"] == "Journal article"].copy()
                    jcounts = df_ja["Journal"].value_counts()
                    all_journals = jcounts.index.tolist()

                    # Pre-select from URL if ?journal= GUID is present
                    if "journal_selectbox" not in st.session_state:
                        default_guid = st.query_params.get("journal", "")
                        default_journal = guid_to_journal(default_guid, all_journals) if default_guid else ""
                        default_idx = (all_journals.index(default_journal) + 1) if default_journal in all_journals else 0
                        st.session_state["journal_selectbox"] = ([""] + all_journals)[default_idx]

                    selected_journal = st.selectbox(
                        "Select a journal",
                        [""] + all_journals,
                        key="journal_selectbox",
                    )

                    if selected_journal:
                        guid = journal_to_guid(selected_journal)
                        if st.query_params.get("journal", "") != guid:
                            set_search_link({"journal": guid})
                        link = f"{BASE_URL}/?journal={guid}"
                        st.caption(f"🔗 Shareable link: [{link}]({link})")
                    else:
                        clear_search_link()

                    if not selected_journal:
                        st.write("Pick a journal name to see items")
                        return

                    journals = [selected_journal]

                    jdf = df_ja[df_ja["Journal"].isin(journals)].copy()
                    jdf["Date published"] = parse_date_column(jdf["Date published"])
                    jdf["Date published"] = jdf["Date published"].fillna("")
                    jdf = sort_by_date(jdf).sort_values(["No date flag","Date published"], ascending=[True,True])

                    with st.expander("Click to expand", expanded=True):
                        if len(journals) == 1:
                            st.markdown(f"#### Selected Journal: {journals[0]}")
                        else:
                            st.markdown("#### Selected Journals: " + ", ".join(journals))

                        cj1, cj2, cj3, cj4 = st.columns(4)
                        with cj1: c_m = st.container()
                        with cj2:
                            with st.popover("More metrics"):
                                c_cit      = st.container()
                                c_oa       = st.container()
                                c_collab   = st.container()
                                c_auth_no  = st.container()
                                c_auth_rat = st.container()
                                c_jcit_df  = st.container()
                        with cj3:
                            with st.popover("Relevant themes"):
                                st.markdown("##### Top 5 relevant themes")
                                fdc  = pd.merge(df_duplicated, jdf[["Zotero link"]], on="Zotero link")
                                fdc  = fdc[["Zotero link","Collection_Key","Collection_Name","Collection_Link"]]
                                fdc2 = fdc["Collection_Name"].value_counts().reset_index().head(10)
                                fdc2.columns = ["Collection_Name","Number_of_Items"]
                                fdc2 = fdc2[fdc2["Collection_Name"] != "01 Intelligence history"]
                                fdc  = pd.merge(fdc2, fdc, on="Collection_Name", how="left").drop_duplicates("Collection_Name").reset_index(drop=True)
                                fdc["Collection_Name"] = fdc["Collection_Name"].apply(remove_numbers)
                                for i, row in fdc.iterrows():
                                    st.caption(f"{i+1}) [{row['Collection_Name']}]({row['Collection_Link']}) {row['Number_of_Items']} items")
                        with cj4:
                            with st.popover("Filters and more"):
                                c_dl = st.container()
                                view = st.radio("View as:", ("Basic list","Table","Bibliography"), horizontal=True)

                        render_metrics(jdf, container_metric=c_m, container_citation=c_cit,
                                        container_citation_average=st.container(),
                                        container_oa=c_oa, container_author_no=c_auth_no,
                                        container_author_pub_ratio=c_auth_rat,
                                        container_publication_ratio=c_collab)

                        if len(journals) > 1:
                            c_jcit_df.dataframe(jdf.groupby("Journal")["Citation"].sum())

                        csv = convert_df_to_csv(
                            jdf[["Publication type","Title","Abstract","Date published",
                                    "Publisher","Journal","Link to publication","Zotero link","Citation"]]
                            .assign(Abstract=lambda d: d["Abstract"].str.replace("\n"," "))
                            .reset_index(drop=True)
                        )
                        c_dl.download_button(
                            "Download", csv,
                            f"selected_journal_{datetime.date.today().isoformat()}.csv",
                            mime="text/csv", key="dl-journal", icon=":material/download:",
                        )

                        on = st.toggle(":material/monitoring: Generate report")
                        if on and len(jdf):
                            st.info(f"Report for {journals}")
                            non_nan_id = jdf["ID"].count()
                            if non_nan_id != 0:
                                citation_count = jdf["Citation"].sum()
                                num_items      = len(jdf)
                                colcite1, colcite2, colcite3 = st.columns(3)
                                with colcite1:
                                    st.metric(label="Citation average", value=round(citation_count / num_items))
                                with colcite2:
                                    st.metric(label="Citation median", value=round(jdf["Citation"].median()))
                                with colcite3:
                                    year_diff_mean = jdf["Year_difference"].mean()
                                    st.metric(label="First citation occurence (avg year)",
                                                value=round(year_diff_mean) if not pd.isna(year_diff_mean) else "N/A")
                            render_report_charts(jdf, str(journals), name_replacements,
                                                    show_themes=True, themes_df=fdc)
                            jdf_copy = jdf.copy()
                            jdf_copy["Year"] = pd.to_datetime(jdf_copy["Date published"]).dt.year
                            pub_by_year = jdf_copy.groupby(["Year","Journal"]).size().unstack().fillna(0).cumsum()
                            st.plotly_chart(px.line(pub_by_year, x=pub_by_year.index, y=pub_by_year.columns,
                                                    title="Cumulative Publications Over Years"),
                                            use_container_width=True)
                            if len(journals) > 1:
                                jcit = jdf.groupby("Journal")["Citation"].sum().reset_index()
                                jcit = jcit[jcit["Citation"] > 0].sort_values("Citation", ascending=False)
                                st.plotly_chart(px.bar(jcit, x="Journal", y="Citation",
                                                        title="Citations per Journal"), use_container_width=True)
                        else:
                            jdf = sort_radio(jdf, key="journal_sort")
                            if len(jdf) > 20 and st.checkbox("Show only first 20 items (untick to see all)", value=True):
                                jdf = jdf.head(20)
                            if view == "Basic list":
                                for i, row in jdf.iterrows():
                                    st.write(f"{i+1}) {format_entry(row)}")
                            elif view == "Table":
                                st.dataframe(
                                    jdf[["Publication type","Title","Journal","Date published","FirstName2",
                                            "Abstract","Link to publication","Zotero link"]]
                                    .rename(columns={"FirstName2":"Author(s)","Link to publication":"Publication link"})
                                )
                            elif view == "Bibliography":
                                jdf["zotero_item_key"] = jdf["Zotero link"].str.replace(
                                    "https://www.zotero.org/groups/intelarchive_intelligence_studies_database/items/","")
                                df_zot = read_data_csv("zotero_citation_format.csv")
                                display_bibliographies(pd.merge(jdf, df_zot, on="zotero_item_key", how="left"), f"Publications in {', '.join(journals)}")

                search_journal()

            # ================================================================
            # 5 – PUBLICATION YEAR
            # ================================================================
            elif search_option == 5:
                st.subheader("Items by publication year", anchor=False, divider="blue")

                @st.fragment
                def search_pub_year():
                    reviews_map = load_reviews_map()
                    with st.expander("Click to expand", expanded=True):
                        df_all = df_dedup.copy()
                        df_all["Date published"] = parse_date_column(df_all["Date published"])
                        df_all["Date year"]      = pd.to_numeric(df_all["Date published"].str[:4], errors="coerce")
                        numeric_years = df_all["Date year"].dropna()
                        min_y, max_y  = int(numeric_years.min()), int(numeric_years.max())
                        df_all["Date published"] = df_all["Date published"].fillna("")
                        df_all = sort_by_date(df_all).sort_values("Date published", ascending=False)

                        if "year_slider" not in st.session_state:
                            current_year = date.today().year
                            default_from = int(st.query_params.get("year_from", current_year))
                            default_to   = int(st.query_params.get("year_to",   current_year + 1))
                            default_from = max(min_y, min(default_from, max_y))
                            default_to   = max(min_y, min(default_to,   max_y))
                            st.session_state["year_slider"] = (default_from, default_to)

                        years = st.slider(
                            "Publication years between:", min_y, max_y,
                            key="year_slider",
                        )
                        set_search_link({"year_from": str(years[0]), "year_to": str(years[1])})
                        link = f"https://intelligence.streamlit.app/?year_from={years[0]}&year_to={years[1]}"
                        st.caption(f"🔗 Shareable link: [{link}]({link})")
                        df_all = df_all[(df_all["Date year"] >= years[0]) & (df_all["Date year"] <= years[1])]

                        cy1, cy2, cy3, cy4 = st.columns(4)
                        with cy1: c_m = st.container()
                        with cy2:
                            with st.popover("More metrics"):
                                c_cit      = st.container()
                                c_cit_avg  = st.container()
                                c_oa       = st.container()
                                c_type     = st.container()
                                c_auth_no  = st.container()
                                c_auth_rat = st.container()
                                c_collab   = st.container()
                        with cy3:
                            with st.popover("Relevant themes"):
                                st.markdown("##### Top relevant themes")
                                c_themes = st.container()
                        with cy4:
                            with st.popover("Filters and more"):
                                st.warning("Items without a publication date are not listed here!")
                                sel_types = st.multiselect("Filter by publication type:", df_all["Publication type"].unique())
                                if sel_types:
                                    df_all = df_all[df_all["Publication type"].isin(sel_types)]
                                df_all = df_all.reset_index(drop=True)
                                c_dl = st.container()
                                view = st.radio("View as:", ("Basic list","Table","Bibliography"), horizontal=True)

                        render_metrics(df_all, container_metric=c_m, container_citation=c_cit,
                                        container_citation_average=c_cit_avg, container_oa=c_oa,
                                        container_type=c_type, container_author_no=c_auth_no,
                                        container_author_pub_ratio=c_auth_rat,
                                        container_publication_ratio=c_collab,
                                        label=f"#Sources {years[0]}-{years[1]}")

                        fdc  = pd.merge(df_duplicated, df_all[["Zotero link"]], on="Zotero link")
                        fdc  = fdc[["Zotero link","Collection_Key","Collection_Name","Collection_Link"]]
                        fdc2 = fdc["Collection_Name"].value_counts().reset_index().head(10)
                        fdc2.columns = ["Collection_Name","Number_of_Items"]
                        fdc2 = fdc2[fdc2["Collection_Name"] != "01 Intelligence history"]
                        fdc  = pd.merge(fdc2, fdc, on="Collection_Name", how="left").drop_duplicates("Collection_Name").reset_index(drop=True)
                        fdc["Collection_Name"] = fdc["Collection_Name"].apply(remove_numbers)
                        for i, row in fdc.iterrows():
                            c_themes.caption(f"{i+1}) [{row['Collection_Name']}]({row['Collection_Link']}) {row['Number_of_Items']} items")

                        csv = convert_df_to_csv(
                            df_all[["Publication type","Title","Abstract","FirstName2",
                                    "Link to publication","Zotero link","Date published","Citation"]]
                            .rename(columns={"FirstName2":"Author(s)"})
                            .assign(Abstract=lambda d: d["Abstract"].str.replace("\n"," "))
                        )
                        label_str = f"{years[0]}-{years[1]}"
                        c_dl.download_button(
                            "Download selected items", csv,
                            f"intelligence-bibliography-items-between-{label_str}.csv",
                            mime="text/csv", key="dl-year", icon=":material/download:",
                        )

                        on = st.toggle(":material/monitoring: Generate report", key="year_report")

                        current_url_report = st.query_params.get("report", "0") == "1"
                        if on != current_url_report:
                            params = {"year_from": str(years[0]), "year_to": str(years[1])}
                            if on:
                                params["report"] = "1"
                            set_search_link(params)

                        link = f"https://intelligence.streamlit.app/?year_from={years[0]}&year_to={years[1]}{'&report=1' if on else ''}"
                        st.caption(f"🔗 Shareable link: [{link}]({link})")

                        if on and len(df_all):
                            st.info(f"Report for {label_str}")
                            render_report_charts(df_all, label_str, name_replacements,
                                                    show_themes=True, themes_df=fdc)
                        else:
                            df_all = sort_radio(df_all, key="year_sort")
                            if len(df_all) > 20 and st.checkbox("Show only first 20 items (untick to see all)", value=True, key="all_items"):
                                df_all = df_all.head(20)
                            if view == "Basic list":
                                articles  = [format_entry(row, include_citation=True, reviews_map=reviews_map) for _, row in df_all.iterrows()]
                                abstracts = [row["Abstract"] if pd.notnull(row["Abstract"]) else "N/A" for _, row in df_all.iterrows()]
                                render_paginated_list(df_all, articles, abstracts)
                            elif view == "Table":
                                st.dataframe(
                                    df_all[["Publication type","Title","Date published","FirstName2",
                                            "Abstract","Link to publication","Zotero link"]]
                                    .rename(columns={"FirstName2":"Author(s)","Link to publication":"Publication link"})
                                )
                            elif view == "Bibliography":
                                df_all["zotero_item_key"] = df_all["Zotero link"].str.replace(
                                    "https://www.zotero.org/groups/intelarchive_intelligence_studies_database/items/","")
                                df_zot = read_data_csv("zotero_citation_format.csv")
                                display_bibliographies(pd.merge(df_all, df_zot, on="zotero_item_key", how="left"), f"Publications, {label_str}")

                search_pub_year()

            # ================================================================
            # 6 – CITED PAPERS
            # ================================================================
            elif search_option == 6:
                clear_search_link()
                st.subheader("Cited items in the library", anchor=False, divider="blue")

                @st.fragment
                def search_cited_papers():
                    reviews_map = load_reviews_map()
                    with st.expander("Click to expand", expanded=True):
                        c_md              = st.container()
                        df_cited          = df_dedup[df_dedup["Citation"].notna()].copy().reset_index(drop=True)
                        df_cited_for_mean = df_dedup.copy()
                        non_nan_id        = df_dedup["ID"].count()

                        cc1, cc2, cc3 = st.columns(3)
                        with cc1: c_m = st.container()
                        with cc2:
                            with st.popover("More metrics"):
                                c_cit      = st.container()
                                c_cit_avg  = st.container()
                                c_oa       = st.container()
                                c_auth_no  = st.container()
                                c_auth_rat = st.container()
                                c_collab   = st.container()
                        with cc3:
                            with st.popover("Filters and more"):
                                st.warning("Citation data from [OpenAlex](https://openalex.org/).")
                                citation_type = st.radio(
                                    "Select:", ("All citations","Trends","Citations without outliers"), horizontal=True,
                                )
                                c_slider = st.container()
                                c_dl     = st.container()
                                view     = st.radio("View as:", ("Basic list","Table","Bibliography"), horizontal=True)

                        c_md.markdown(f"#### {citation_type}")
                        current_year = datetime.datetime.now().year

                        if citation_type == "Trends":
                            df_cited = df_cited[
                                (df_cited["Last_citation_year"].isin([current_year, current_year-1])) &
                                (df_cited["Publication_year"].isin([current_year, current_year-1]))
                            ]
                        elif citation_type == "Citations without outliers":
                            df_cited          = df_cited[df_cited["Citation"] < 1000]
                            df_cited_for_mean = df_cited_for_mean[df_cited_for_mean["Citation"] < 1000]

                        max_cit   = int(df_cited["Citation"].max()) if len(df_cited) else 1
                        sel_range = c_slider.slider("Select a citation range:", 1, max_cit, (1, max_cit))
                        df_cited  = df_cited[(df_cited["Citation"] >= sel_range[0]) & (df_cited["Citation"] <= sel_range[1])]

                        df_cited["Date published"] = parse_date_column(df_cited["Date published"])
                        df_cited["Date published"] = df_cited["Date published"].fillna("")
                        df_cited = sort_by_date(df_cited).sort_values("Date published", ascending=False).reset_index(drop=True)

                        render_metrics(df_cited, container_metric=c_m, container_citation=c_cit,
                                        container_citation_average=c_cit_avg, container_oa=c_oa,
                                        container_author_no=c_auth_no, container_author_pub_ratio=c_auth_rat,
                                        container_publication_ratio=c_collab,
                                        label="Number of cited publications")

                        if citation_type == "Trends":
                            st.info(f"Shows citations in {current_year-1}-{current_year} to papers from the same period.")
                        elif citation_type == "Citations without outliers":
                            outlier_count = int((df_dedup["Citation"] > 1000).sum())
                            st.info(f"**{outlier_count}** items with >1000 citations are excluded.")

                        csv = convert_df_to_csv(
                            df_cited[["Publication type","Title","Abstract","FirstName2",
                                        "Link to publication","Zotero link","Date published","Citation"]]
                            .rename(columns={"FirstName2":"Author(s)"})
                            .assign(Abstract=lambda d: d["Abstract"].str.replace("\n"," "))
                        )
                        c_dl.download_button(
                            "Download selected items", csv, "cited-items.csv",
                            mime="text/csv", key="dl-cited", icon=":material/download:",
                        )

                        on = st.toggle(":material/monitoring: Generate report")
                        if on and len(df_cited):
                            st.markdown("#### Report for cited items in the library")
                            non_nan_c       = df_cited.dropna(subset=["Citation_list"])
                            citation_mean   = non_nan_c["Citation"].mean()
                            citation_median = non_nan_c["Citation"].median()
                            colcite1, colcite2, colcite3 = st.columns(3)
                            with colcite1:
                                st.metric(label="Citation average", value=round(citation_mean, 2))
                            with colcite2:
                                st.metric(label="Citation median", value=round(citation_median, 2))
                            with colcite3:
                                mean_first = df_cited["Year_difference"].mean()
                                st.metric(label="First citation occurence (avg year)", value=round(mean_first))

                            citation_dist = df_cited["Citation"].value_counts().sort_index().reset_index()
                            citation_dist.columns = ["Number of Citations","Number of Articles"]
                            fig = px.scatter(citation_dist, x="Number of Citations", y="Number of Articles",
                                                title="Distribution of Citations Across Articles")
                            fig.update_traces(marker=dict(color="red", size=7, opacity=0.5))
                            st.plotly_chart(fig)

                            fig2 = go.Figure(data=go.Scatter(
                                x=df_cited["Year_difference"], y=[0]*len(df_cited), mode="markers"))
                            fig2.update_layout(title="First citation occurence (years after publication)",
                                                xaxis_title="Year Difference", yaxis_title="")
                            st.plotly_chart(fig2)

                            render_report_charts(df_cited, "cited items", name_replacements)
                        else:
                            df_cited = sort_radio(df_cited, key="cited_sort")
                            if len(df_cited) > 20 and st.checkbox("Show only first 20 items (untick to see all)", value=True, key="all_items"):
                                df_cited = df_cited.head(20)
                            if view == "Basic list":
                                for i, row in df_cited.iterrows():
                                    st.markdown(f"{i+1}. {format_entry(row, include_citation=True, reviews_map=reviews_map)}", unsafe_allow_html=True)
                            elif view == "Table":
                                st.dataframe(
                                    df_cited[["Publication type","Title","Date published","FirstName2",
                                                "Abstract","Journal","Link to publication","Zotero link","Citation"]]
                                    .rename(columns={"FirstName2":"Author(s)","Link to publication":"Publication link"})
                                )
                            elif view == "Bibliography":
                                df_cited["zotero_item_key"] = df_cited["Zotero link"].str.replace(
                                    "https://www.zotero.org/groups/intelarchive_intelligence_studies_database/items/","")
                                df_zot = read_data_csv("zotero_citation_format.csv")
                                display_bibliographies(pd.merge(df_cited, df_zot, on="zotero_item_key", how="left"), "Cited items")

                search_cited_papers()

            # ── Overview ────────────────────────────────────────────────────
            st.header("Overview", anchor=False)

            @st.fragment
            def overview():
                tab11, tab12, tab13 = st.tabs(["Recently added items","Recently published items","Top cited items"])

                with tab11:
                    st.markdown("#### Recently added or updated items")
                    reviews_map = load_reviews_map()
                    df_ov = df_dedup.sort_values("Date added", ascending=False).head(10).copy()
                    df_ov["Date published"] = parse_date_column(df_ov["Date published"], fmt="%d-%m-%Y")
                    df_ov["Date published"] = df_ov["Date published"].fillna("No date")
                    df_ov["Abstract"]       = df_ov["Abstract"].fillna("No abstract")
                    display = st.checkbox("Display abstract")

                    # Merge recent items and recent book reviews into one feed, newest first
                    feed = [
                        (pd.to_datetime(row["Date added"], utc=True, errors="coerce"), "item", row)
                        for _, row in df_ov.iterrows()
                    ]
                    feed += [
                        (rev["dateAdded"], "review", rev)
                        for _, rev in load_recent_reviews(10).iterrows()
                    ]
                    feed.sort(
                        key=lambda x: x[0] if pd.notna(x[0]) else pd.Timestamp.min.tz_localize("UTC"),
                        reverse=True,
                    )

                    for i, (_, kind, row) in enumerate(feed[:10], 1):
                        if kind == "review":
                            st.markdown(f"{i}) {format_review_entry(row, base_url=BASE_URL)}", unsafe_allow_html=True)
                            continue
                        st.markdown(f"{i}) {format_entry(row, include_citation=True, reviews_map=reviews_map)}", unsafe_allow_html=True)
                        if display and row["Abstract"]:
                            st.markdown(f"**Abstract:** {row['Abstract']}")

                with tab12:
                    st.markdown("#### Recently published items")
                    display2 = st.checkbox("Display abstracts", key="recently_published")
                    df_ov2   = df_dedup.copy()
                    df_ov2["Date published"] = pd.to_datetime(df_ov2["Date published"], utc=True, errors="coerce").dt.tz_convert("Europe/London")
                    now      = datetime.datetime.now(datetime.timezone.utc).astimezone(datetime.timezone(datetime.timedelta(hours=1)))
                    df_ov2   = df_ov2[df_ov2["Date published"] <= now]
                    df_ov2["Date published"] = df_ov2["Date published"].dt.strftime("%Y-%m-%d").fillna("")
                    df_ov2   = df_ov2.sort_values("Date published", ascending=False).head(10).reset_index(drop=True)
                    for i, row in df_ov2.iterrows():
                        st.write(f"{i+1}) {format_entry(row, include_citation=True)}")
                        if display2:
                            st.caption(row["Abstract"])

                with tab13:
                    st.markdown("#### Top cited items")
                    display3 = st.checkbox("Display abstracts", key="top_cited")

                    @st.cache_resource(ttl=5000)
                    def _top_cited():
                        df_t = df_dedup.copy()
                        df_t["Date published"] = parse_date_column(df_t["Date published"])
                        return df_t.sort_values("Citation", ascending=False).reset_index(drop=True)

                    df_top = _top_cited().head(10)
                    for i, row in df_top.iterrows():
                        st.write(f"{i+1}) {format_entry(row)}")
                        if display3:
                            st.caption(row["Abstract"])

            overview()

            # ── All items ───────────────────────────────────────────────────
            st.header("All items in database", anchor=False)
            with st.expander("Click to expand", expanded=False):
                st.write("""
                The entire dataset is available on Zenodo (updated quarterly):

                Ozkan, Yusuf A. 'Intelligence Studies Network Dataset'. Zenodo, 15 August 2024.
                https://doi.org/10.5281/zenodo.13325698.
                """)
                df_added = df_dedup.copy()
                df_added["Date added"]  = pd.to_datetime(df_added["Date added"])
                df_added["YearMonth"]   = df_added["Date added"].dt.to_period("M").astype(str)
                monthly    = df_added.groupby("YearMonth").size().rename("Number of items added")
                cumulative = monthly.cumsum()
                chart = (
                    alt.Chart(pd.DataFrame({"YearMonth": cumulative.index, "Total items": cumulative}))
                    .mark_bar()
                    .encode(x="YearMonth", y="Total items", tooltip=["YearMonth","Total items"])
                    .properties(width=500, height=600, title="Total Number of Items Added")
                )
                st.subheader("Growth of the library", anchor=False, divider="blue")
                st.altair_chart(chart, use_container_width=True)

        search_options_main_menu()
    # ── Right sidebar col ───────────────────────────────────────────────
    with col2:
        st.info("Join the [mailing list](https://groups.google.com/g/intelarchive)")

        @st.fragment
        def collection_buttons():
            SIDEBAR_COLLECTIONS = [
                ("Intelligence history",              "01_CONTAINER"),
                ("Intelligence studies",              "HCN8YFI8"),
                ("Intelligence analysis",             "CZJ36V8L"),
                ("Intelligence organisations",        "CK5MNYPQ"),
                ("Intelligence failures",             "D7XFV7JL"),
                ("Accountability, oversight, ethics", "DVEM4H4W"),
                ("Intelligence collection",           "07_CONTAINER"),
                ("Counterintelligence",               "RHJFPRAI"),
                ("Covert action",                     "B6RJNLTK"),
                ("Intelligence and cybersphere",      "8XXD789V"),
                ("Global intelligence",               "AZ3BZ9BR"),
                ("Special collections",               "98_CONTAINER"),
            ]
            with st.expander("Collections", expanded=True):
                for label, key in SIDEBAR_COLLECTIONS:
                    if st.button(label):
                        set_search_link({"collection": key})
                        st.rerun()

        collection_buttons()

        with st.expander("Events & conferences", expanded=True):
            for info in evens_conferences():
                st.write(info)


# ════════════════════════════════════════════════════════════════════════
# TAB 2 – DASHBOARD
# ════════════════════════════════════════════════════════════════════════
# ─────────────────────────────────────────────────────────────────────────────
# Dashboard: runs as its own fragment, so changing its filters or chart options
# refreshes only the dashboard, not the whole home page.
# ─────────────────────────────────────────────────────────────────────────────
@st.fragment
def render_dashboard():
    df_csv = df_dedup.copy().reset_index(drop=True)
    # Items whose date is only a year ("2026") have no month: kept apart in the monthly view
    df_csv["Year only"] = df_csv["Date published"].astype(str).str.strip().str.fullmatch(r"\d{4}")
    df_csv["Date published"] = parse_date_column(df_csv["Date published"])
    df_csv["Date year"]      = df_csv["Date published"].str[:4].fillna("No date")
    df_collections_2 = df_duplicated.copy()
    df_collections_2["Date published"] = parse_date_column(df_collections_2["Date published"])
    df_collections_2["Date year"]      = df_collections_2["Date published"].str[:4].fillna("No date")

    all_years = pd.to_numeric(df_csv["Date year"], errors="coerce").dropna().astype(int)
    min_y, max_y = int(all_years.min()), int(all_years.max())

    # ── Filters: chosen in a form, applied together, kept until changed ──────
    # The boxes have fixed keys, so they keep their identity between runs; Apply and
    # Reset run as callbacks, before the dashboard is drawn.
    type_options = sorted(df_csv["Publication type"].dropna().unique())
    collection_options = sorted(df_collections_2["Collection_Name"].dropna().unique())
    journal_options = (df_csv[df_csv["Publication type"] == "Journal article"]["Journal"]
                       .dropna().value_counts().index.tolist())
    saved = st.session_state.get("dash_filters", {})

    # Publication period: quick presets, or a custom range on the slider
    this_year = datetime.datetime.now().year
    def preset_range(n):
        return (max(min_y, min(this_year - n + 1, max_y)), max(min_y, min(this_year, max_y)))
    PERIODS = {"All years": (min_y, max_y), "Last 5 years": preset_range(5),
               "Last 10 years": preset_range(10), "Custom range": None}
    def period_label(p):
        r = PERIODS[p]
        return f"{p} ({r[0]}–{r[1]})" if p in ("Last 5 years", "Last 10 years") else p

    # Date added to IntelArchive: calendar or rolling presets, or two dates of your own
    def added_dates(df):
        return pd.to_datetime(df["Date added"], errors="coerce", utc=True).dt.date
    today = datetime.date.today()
    first_added = added_dates(df_csv).min()
    last_day = max(today, added_dates(df_csv).max())
    def since(start):
        return (min(max(first_added, start), last_day), last_day)
    ADDED = {"Any time": (first_added, last_day),
             "This month": since(today.replace(day=1)),
             "This year": since(today.replace(month=1, day=1)),
             "Last month": since(today - datetime.timedelta(days=30)),
             "Last year": since((pd.Timestamp(today) - pd.DateOffset(months=12)).date()),
             "Custom range": None}
    def date_text(d):
        return f"{d.day} {d:%b %Y}"

    # When the boxes are (re)created, e.g. on reopening the dashboard, start them from the applied filters
    for key, value in (("dash_types", saved.get("types", [])),
                       ("dash_journals", saved.get("journals", [])),
                       ("dash_collections", saved.get("collections", [])),
                       ("dash_years", saved.get("years") or (min_y, max_y)),
                       ("dash_period", saved.get("period", "All years")),
                       ("dash_from", (saved.get("added") or (first_added, last_day))[0]),
                       ("dash_to", (saved.get("added") or (first_added, last_day))[1]),
                       ("dash_added_period", saved.get("added_period", "Any time"))):
        if key not in st.session_state:
            st.session_state[key] = value
    y0, y1 = st.session_state["dash_years"]
    if not (min_y <= y0 <= y1 <= max_y):
        st.session_state["dash_years"] = (max(min_y, min(y0, max_y)), min(max_y, max(y1, min_y)))

    for key, fallback in (("dash_from", first_added), ("dash_to", last_day)):
        value = st.session_state[key] or fallback        # an emptied box means "no limit"
        st.session_state[key] = max(first_added, min(value, last_day))

    def apply_dashboard_filters():
        prev = st.session_state.get("dash_filters", {})
        prev_period = prev.get("period", "All years")
        prev_years = tuple(prev.get("years") or (min_y, max_y))
        period = st.session_state["dash_period"]
        slider = tuple(st.session_state["dash_years"])
        if period != prev_period and period != "Custom range":
            years = PERIODS[period]                    # a preset was picked: it wins
        elif slider != prev_years:
            period, years = "Custom range", slider     # the slider was moved: custom range
        elif period == "Custom range":
            years = slider
        else:
            years = PERIODS[period]
        if years == (min_y, max_y):
            period = "All years"
        st.session_state["dash_period"] = period
        st.session_state["dash_years"] = years

        # Date added works the same way as the publication period
        prev_added_period = prev.get("added_period", "Any time")
        prev_added = tuple(prev.get("added") or (first_added, last_day))
        added_period = st.session_state["dash_added_period"]
        start = st.session_state["dash_from"] or first_added
        end = st.session_state["dash_to"] or last_day
        picked = (min(start, end), max(start, end))      # dates entered the wrong way round still work
        if added_period != prev_added_period and added_period != "Custom range":
            added_range = ADDED[added_period]
        elif picked != prev_added:
            added_period, added_range = "Custom range", picked
        elif added_period == "Custom range":
            added_range = picked
        else:
            added_range = ADDED[added_period]
        if added_range == (first_added, last_day):
            added_period = "Any time"
        st.session_state["dash_added_period"] = added_period
        st.session_state["dash_from"], st.session_state["dash_to"] = added_range
        st.session_state["dash_filters"] = {k: v for k, v in {
            "types":       [v for v in st.session_state["dash_types"] if v in type_options],
            "journals":    [v for v in st.session_state["dash_journals"] if v in journal_options],
            "collections": [v for v in st.session_state["dash_collections"] if v in collection_options],
            "years":       years if years != (min_y, max_y) else None,
            "period":      period if period != "All years" else None,
            "added":        added_range if added_period != "Any time" else None,
            "added_period": added_period if added_period != "Any time" else None,
        }.items() if v}

    def reset_dashboard_filters():
        st.session_state.pop("dash_filters", None)
        st.session_state["dash_types"] = []
        st.session_state["dash_journals"] = []
        st.session_state["dash_collections"] = []
        st.session_state["dash_years"] = (min_y, max_y)
        st.session_state["dash_period"] = "All years"
        st.session_state["dash_from"] = first_added
        st.session_state["dash_to"] = last_day
        st.session_state["dash_added_period"] = "Any time"

    with st.expander("**Filters**", expanded=bool(saved)):
        with st.form("dashboard_filters", border=False):
            fc1, fc2 = st.columns(2)
            with fc1:
                st.multiselect("Publication type", type_options, key="dash_types", placeholder="All types")
                st.multiselect("Journal", journal_options, key="dash_journals", placeholder="All journals")
                st.radio("Date added to IntelArchive", list(ADDED), key="dash_added_period", horizontal=True,
                         help="This month and This year follow the calendar. Last month is the past "
                              "30 days and Last year the past 12 months. Changing a date below switches "
                              "to Custom range automatically.")
                d1, d2 = st.columns(2)
                with d1:
                    st.date_input("From", min_value=first_added, max_value=last_day, key="dash_from",
                                  format="DD/MM/YYYY")
                with d2:
                    st.date_input("To", min_value=first_added, max_value=last_day, key="dash_to",
                                  format="DD/MM/YYYY")
            with fc2:
                st.multiselect("Collection", collection_options, key="dash_collections",
                               format_func=remove_numbers, placeholder="All collections")
                st.radio("Publication period", list(PERIODS), key="dash_period", horizontal=True,
                         format_func=period_label,
                         help="Choose a preset, or pick Custom range and set the years on the slider below. "
                              "Moving the slider switches to Custom range automatically.")
                # Narrower than the column, so the end year label isn't cut off at the edge
                sc, _ = st.columns([5, 1])
                with sc:
                    st.slider("Custom range", min_y, max_y, key="dash_years")
            b1, b2, _ = st.columns([1, 1, 5])
            with b1:
                st.form_submit_button("Apply filters", type="primary", on_click=apply_dashboard_filters)
            with b2:
                st.form_submit_button("Reset", on_click=reset_dashboard_filters)

    f = st.session_state.get("dash_filters", {})

    def apply_filters(df, by_collection_rows):
        if f.get("types"):
            df = df[df["Publication type"].isin(f["types"])]
        if f.get("journals"):
            df = df[df["Journal"].isin(f["journals"])]
        if f.get("collections"):
            if by_collection_rows:
                df = df[df["Collection_Name"].isin(f["collections"])]
            else:
                links = df_collections_2.loc[df_collections_2["Collection_Name"].isin(f["collections"]), "Zotero link"]
                df = df[df["Zotero link"].isin(set(links))]
        if f.get("years"):
            yrs = pd.to_numeric(df["Date year"], errors="coerce")
            df = df[yrs.between(f["years"][0], f["years"][1])]
        if f.get("added"):
            # A preset is worked out afresh each day; a custom range stays as chosen
            start, end = ADDED.get(f.get("added_period")) or f["added"]
            df = df[added_dates(df).between(start, end)]
        return df

    df_csv = apply_filters(df_csv, by_collection_rows=False)
    df_collections_2 = apply_filters(df_collections_2, by_collection_rows=True)

    if f:
        parts = []
        if f.get("types"):       parts.append(", ".join(f["types"]))
        if f.get("collections"): parts.append(", ".join(remove_numbers(c) for c in f["collections"]))
        if f.get("journals"):    parts.append(", ".join(f["journals"]))
        if f.get("years"):
            label = f"{f['years'][0]}–{f['years'][1]}"
            parts.append(f"{f['period'].lower()} ({label})" if f.get("period") in ("Last 5 years", "Last 10 years") else label)
        if f.get("added"):
            start, end = ADDED.get(f.get("added_period")) or f["added"]
            span = f"{date_text(start)} to {date_text(end)}"
            words = {"This month": "added this month", "This year": "added this year",
                     "Last month": "added in the last 30 days", "Last year": "added in the last 12 months"}
            name = words.get(f.get("added_period"))
            parts.append(f"{name} ({span})" if name else f"added {span}")
        st.info(f"Showing **{len(df_csv):,}** items filtered by: " + " · ".join(parts) + ".")
    else:
        st.caption(f"Showing all **{len(df_csv):,}** items.")

    if df_csv.empty:
        st.warning("No items match these filters. Change or reset the filters above.")
        return

    # ── Shared helpers ────────────────────────────────────────────────────────
    years_num = pd.to_numeric(df_csv["Date year"], errors="coerce")

    def author_rows(df):
        """One row per (item, author), with name variants merged."""
        names = df["FirstName2"].apply(lambda x: x.split(", ") if isinstance(x, str) and x else [])
        out = df.assign(Author_name=names).explode("Author_name")
        out["Author_name"] = out["Author_name"].map(name_replacements).fillna(out["Author_name"])
        return out[out["Author_name"].notna() & (out["Author_name"] != "nan") & (out["Author_name"] != "")]

    def recent_years(df, col="Date year", n=20):
        """Keep the last n years of the selected range (charts by year stay readable)."""
        yrs = pd.to_numeric(df[col], errors="coerce")
        top = min(int(yrs.max()), this_year) if yrs.notna().any() else this_year
        return df[(yrs >= top - n + 1) & (yrs <= top)]

    def hbar(df, label_col, value_col, title, height=None):
        """Horizontal bar chart, largest at the top: long names stay readable."""
        df = df.sort_values(value_col)
        fig = px.bar(df, x=value_col, y=label_col, orientation="h", title=title,
                     height=height or max(320, 28 * len(df) + 120))
        fig.update_layout(yaxis_title=None, xaxis_title=value_col, margin=dict(l=10, r=10, t=50, b=10))
        fig.update_traces(marker_color="#1f77b4")
        return fig

    # ── Drill-through: click a bar to list the items behind it ────────────────
    def clickable(fig, key, axis="x"):
        """Draw a chart whose bars can be clicked; returns the labels of the clicked bars."""
        event = st.plotly_chart(fig, use_container_width=True, on_select="rerun",
                                selection_mode="points", key=key)
        try:
            points = event["selection"]["points"]
        except (KeyError, TypeError):
            points = []
        return list(dict.fromkeys(p[axis] for p in points if p.get(axis) is not None))

    def item_list(items, heading):
        """Bordered list of items, newest first, each linking to its IntelArchive page."""
        items = items.drop_duplicates(subset="Zotero link")
        keys = items["Zotero link"].astype(str).str.rstrip("/").str.split("/").str[-1]
        table = pd.DataFrame({
            "Title": items["Title"],
            "Author(s)": items["FirstName2"].fillna(""),
            "Type": items["Publication type"],
            "Published": items["Date published"].fillna(""),
            "Source": items["Journal"].where(items["Publication type"] == "Journal article",
                                             items["Publisher"]).fillna(""),
            "Details": "https://intelligence.streamlit.app/?item=" + keys,
        }).sort_values("Published", ascending=False)
        with st.container(border=True):
            st.markdown(f"**{heading}** · {len(table):,} item{'' if len(table) == 1 else 's'}")
            st.dataframe(table, hide_index=True, use_container_width=True,
                         height=min(420, 35 * len(table) + 38),
                         column_config={
                             "Title": st.column_config.TextColumn(width="large"),
                             "Details": st.column_config.LinkColumn("Details", display_text="Open"),
                         })
            st.caption("Click another bar to change the list. Double-click the chart to clear it.")

    def join_labels(labels):
        labels = [str(l) for l in labels]
        return labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " and " + labels[-1]

    oa_known = df_csv[df_csv["OA status"].notna()].copy()
    oa_known["is_oa"] = oa_known["OA status"].astype(str).str.lower() == "true"
    oa_known["is_cited"] = pd.to_numeric(oa_known["Citation"], errors="coerce").fillna(0) > 0

    # ── Headline figures (follow the filters) ─────────────────────────────────
    added = pd.to_datetime(df_csv["Date added"], errors="coerce", utc=True)
    n_authors = author_rows(df_csv)["Author_name"].nunique()
    n_journals = df_csv.loc[df_csv["Publication type"] == "Journal article", "Journal"].nunique()
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Items", f"{len(df_csv):,}")
    m2.metric("Authors", f"{n_authors:,}")
    m3.metric("Journals", f"{n_journals:,}")
    m4.metric("Open access", f"{oa_known['is_oa'].mean():.0%}" if len(oa_known) else "–",
              help=f"Share of the {len(oa_known):,} items found in OpenAlex that are open access.")
    m5.metric(f"Added in {this_year}", f"{(added.dt.year == this_year).sum():,}",
              help="Items added to IntelArchive this calendar year.")

    # ── Section switcher: only the chosen section is drawn ────────────────────
    sections = ["Overview", "Collections", "Authors", "Publishers & journals",
                "Open access & citations", "Topics"]
    # Kept in the address bar too (&section=Authors); Overview is the default and isn't shown
    section = st.segmented_control("Dashboard section", sections, key="section", default="Overview",
                                   required=True, bind="query-params",
                                   label_visibility="collapsed") or "Overview"
    section_link = "https://intelligence.streamlit.app/?" + urlencode(
        {"tab": "Dashboard", **({"section": section} if section != "Overview" else {})})
    st.caption(f":material/touch_app: Click a bar in a chart to list the items behind it. "
               f"· :material/link: [Link to this section]({section_link})")

    # ══ Overview ══════════════════════════════════════════════════════════════
    if section == "Overview":
        sel_years = f.get("years")
        one_year = sel_years[0] if sel_years and sel_years[0] == sel_years[1] else None

        def overview_report():
            """Built only when the button is clicked."""
            filtered = "Filtered by: " + " · ".join(parts) if f else "All items"
            found = None
            if os.path.exists("item_mentions.csv"):
                found = pd.read_csv("item_mentions.csv", dtype=str, keep_default_na=False)
                keys = df_csv["Zotero link"].astype(str).str.rstrip("/").str.split("/").str[-1]
                found = found[found["Item"].isin(set(keys))]

            def cloud():
                return _generate_wordcloud_image(tuple(df_csv["Title"].fillna("")), "Top words in titles")

            return dashboard_pdf(
                "IntelArchive dashboard", filtered,
                [("Items", f"{len(df_csv):,}"), ("Authors", f"{n_authors:,}"), ("Journals", f"{n_journals:,}"),
                 ("Open access", f"{oa_known['is_oa'].mean():.0%}" if len(oa_known) else "–"),
                 (f"Added in {this_year}", f"{(added.dt.year == this_year).sum():,}")],
                df_csv, month_of=one_year, added=added, collections=df_collections_2,
                mentions=found, wordcloud=cloud)

        st.download_button("Download dashboard (PDF)", data=overview_report,
                           file_name=pdf_name("dashboard"), mime="application/pdf",
                           on_click="ignore", icon=":material/picture_as_pdf:", key="dash_pdf")

        drills = []
        col1, col2 = st.columns([3, 2])
        with col1:
            dated = df_csv[years_num.notna()]
            with_month = dated[~dated["Year only"]]
            if sel_years and sel_years[0] == sel_years[1] and len(with_month):
                # One year selected: break it down by month
                months = pd.to_datetime(with_month["Date published"], errors="coerce").dt.month.dropna().astype(int)
                df_month = (months.value_counts().reindex(range(1, 13), fill_value=0)
                            .rename_axis("Month").reset_index(name="Items"))
                df_month["Month"] = [datetime.date(2000, m, 1).strftime("%b") for m in df_month["Month"]]
                fig = px.bar(df_month, x="Month", y="Items",
                             title=f"Items published in {sel_years[0]}, by month")
                fig.update_layout(margin=dict(t=50, b=10))
                picked = clickable(fig, "dash_click_month")
                if picked:
                    month_no = pd.to_datetime(with_month["Date published"], errors="coerce").dt.strftime("%b")
                    drills.append((with_month[month_no.isin(picked)],
                                   f"Published in {join_labels(picked)} {sel_years[0]}"))
                n_year_only = len(dated) - len(with_month)
                if n_year_only:
                    st.caption(f"{n_year_only:,} of the {len(dated):,} items have only the year as their date, "
                               f"so they aren't included in the monthly breakdown.")
            else:
                df_year = (years_num.dropna().astype(int).value_counts().sort_index()
                           .rename_axis("Publication year").reset_index(name="Items"))
                df_year = df_year[df_year["Publication year"] <= this_year + 1]
                fig = px.bar(df_year, x="Publication year", y="Items", title="Items by publication year")
                fig.update_layout(margin=dict(t=50, b=10))
                picked = clickable(fig, "dash_click_year")
                if picked:
                    drills.append((df_csv[years_num.isin([int(y) for y in picked])],
                                   f"Published in {join_labels(sorted(int(y) for y in picked))}"))
                if sel_years and sel_years[0] == sel_years[1]:
                    st.caption("None of these items have a month in their date, so a monthly breakdown isn't possible.")
        with col2:
            df_types = (df_csv["Publication type"].value_counts()
                        .rename_axis("Publication type").reset_index(name="Items"))
            picked = clickable(hbar(df_types, "Publication type", "Items", "Items by publication type", height=450),
                               "dash_click_type", axis="y")
            if picked:
                drills.append((df_csv[df_csv["Publication type"].isin(picked)], join_labels(picked)))
        for items, heading in drills:
            item_list(items, heading)

        @st.fragment
        def inclusion_history():
            st.markdown("##### Items added to IntelArchive over time")
            interval = st.radio("Interval", ["Yearly", "Monthly"], horizontal=True,
                                key="dash_added_interval", label_visibility="collapsed")
            fmt = "%Y" if interval == "Yearly" else "%Y-%m"
            counts = (added.dropna().dt.strftime(fmt).value_counts().sort_index()
                      .rename_axis("Period").reset_index(name="Items added"))
            counts["Total"] = counts["Items added"].cumsum()
            c1, c2 = st.columns(2)
            with c1:
                picked = clickable(px.bar(counts, x="Period", y="Items added",
                                          title=f"Items added per {'year' if interval == 'Yearly' else 'month'}"),
                                   f"dash_click_added_{interval}")
            with c2:
                st.plotly_chart(px.line(counts, x="Period", y="Total", markers=interval == "Yearly",
                                        title="Total items in IntelArchive"),
                                use_container_width=True)
            if picked:
                # Plotly reads "2026-11" as a date and reports the click as "2026-11-01": normalise it back
                picked_dt = [pd.to_datetime(str(p), errors="coerce") for p in picked]
                periods = [d.strftime(fmt) for d in picked_dt if pd.notna(d)]
                labels = [d.strftime("%Y" if interval == "Yearly" else "%b %Y") for d in picked_dt if pd.notna(d)]
                period = added.dt.strftime(fmt)
                item_list(df_csv[period.isin(periods)],
                          f"Added to IntelArchive in {join_labels(labels)}")
        inclusion_history()

    # ══ Collections ═══════════════════════════════════════════════════════════
    elif section == "Collections":
        @st.fragment
        def collections_section():
            df_col = df_collections_2[df_collections_2["Collection_Name"] != "01 Intelligence history"]
            counts = (df_col["Collection_Name"].value_counts().rename_axis("Collection")
                      .reset_index(name="Items"))
            if counts.empty:
                st.info("None of these items are in a collection.")
                return
            counts["Collection"] = counts["Collection"].map(remove_numbers)
            n_max = len(counts)
            number = st.slider("Number of collections to show", 1, n_max, min(10, n_max), key="dash_n_collections") \
                if n_max > 1 else 1
            col1, col2 = st.columns(2)
            with col1:
                picked = clickable(hbar(counts.head(number), "Collection", "Items",
                                        f"Top {number} collections by number of items"),
                                   "dash_click_collection", axis="y")
            with col2:
                top = df_col["Collection_Name"].value_counts().head(number).index
                growth = df_col[df_col["Collection_Name"].isin(top)].copy()
                growth["Year"] = pd.to_numeric(growth["Date year"], errors="coerce")
                growth = growth.dropna(subset=["Year"])
                growth = (growth.groupby(["Year", "Collection_Name"]).size().unstack(fill_value=0)
                          .sort_index().cumsum())
                growth.columns = [remove_numbers(c) for c in growth.columns]
                growth = growth.reset_index().melt(id_vars="Year", var_name="Collection", value_name="Items")
                fig = px.line(growth, x="Year", y="Items", color="Collection",
                              title=f"Growth of the top {number} collections (cumulative, by publication year)")
                fig.update_layout(legend=dict(orientation="h", y=-0.2), margin=dict(t=50))
                st.plotly_chart(fig, use_container_width=True)
            if picked:
                names = df_col["Collection_Name"].map(remove_numbers)
                item_list(df_col[names.isin(picked)], join_labels(picked))
        collections_section()

    # ══ Authors ═══════════════════════════════════════════════════════════════
    elif section == "Authors":
        @st.fragment
        def authors_section():
            c1, c2, c3 = st.columns([2, 3, 1])
            with c1:
                number = st.slider("Number of authors to show", 5, 30, 20, key="dash_n_authors")
            with c2:
                type_choice = st.radio("Publication type", ["All types", "Journal article", "Book", "Book chapter"],
                                       horizontal=True, key="dash_author_type")
            with c3:
                as_table = st.toggle("Show as table", key="dash_authors_table")
            df_a = df_csv if type_choice == "All types" else df_csv[df_csv["Publication type"] == type_choice]
            top = (author_rows(df_a)["Author_name"].value_counts().head(number)
                   .rename_axis("Author").reset_index(name="Publications"))
            title = f"Top {number} authors" + ("" if type_choice == "All types" else f" ({type_choice.lower()}s)")
            if top.empty:
                st.info("No authors for this selection.")
            elif as_table:
                st.markdown(f"###### {title}")
                st.dataframe(top, hide_index=True, use_container_width=True)
            else:
                picked = clickable(hbar(top, "Author", "Publications", title), "dash_click_author", axis="y")
                if picked:
                    rows = author_rows(df_a)
                    item_list(rows[rows["Author_name"].isin(picked)],
                              f"By {join_labels(picked)}" + ("" if type_choice == "All types" else f" ({type_choice.lower()}s)"))

            st.markdown("##### Single- and multi-authored publications",
                        help="Theses are left out, as they are single-authored by design.")
            df_m = df_csv[df_csv["Publication type"] != "Thesis"].copy()
            df_m["Year"] = pd.to_numeric(df_m["Date year"], errors="coerce")
            df_m = df_m.dropna(subset=["Year"])
            df_m["Multi-authored"] = df_m["FirstName2"].apply(lambda x: isinstance(x, str) and "," in x)
            if df_m.empty:
                st.info("No dated items for this selection.")
                return
            share = df_m["Multi-authored"].mean()
            k1, k2 = st.columns(2)
            k1.metric("Multi-authored", f"{share:.0%}")
            k2.metric("Single-authored", f"{1 - share:.0%}")
            by_year = recent_years(df_m, col="Year").groupby("Year")["Multi-authored"].agg(["sum", "count"])
            by_year = by_year.reset_index()
            show_counts = st.toggle("Show numbers instead of percentages", key="dash_authors_counts")
            if show_counts:
                plot = pd.DataFrame({"Year": by_year["Year"], "Multi-authored": by_year["sum"],
                                     "Single-authored": by_year["count"] - by_year["sum"]})
                y_title = "Publications"
            else:
                pct = (by_year["sum"] / by_year["count"] * 100).round(1)
                plot = pd.DataFrame({"Year": by_year["Year"], "Multi-authored": pct, "Single-authored": 100 - pct})
                y_title = "% of publications"
            plot = plot.melt(id_vars="Year", var_name="Authorship", value_name=y_title)
            fig = px.line(plot, x="Year", y=y_title, color="Authorship", markers=True,
                          color_discrete_map={"Multi-authored": "goldenrod", "Single-authored": "green"},
                          title="Single- vs multi-authored publications by year (last 20 years)")
            st.plotly_chart(fig, use_container_width=True)
        authors_section()

    # ══ Publishers & journals ═════════════════════════════════════════════════
    elif section == "Publishers & journals":
        @st.fragment
        def publishers_section():
            c1, c2 = st.columns([3, 1])
            with c1:
                number = st.slider("Number to show", 5, 30, 10, key="dash_n_publishers")
            with c2:
                as_table = st.toggle("Show as tables", key="dash_publishers_table")
            pubs = (df_csv.loc[df_csv["Publication type"] != "Podcast", "Publisher"].dropna().value_counts().head(number)
                    .rename_axis("Publisher").reset_index(name="Items"))
            jours = (df_csv.loc[df_csv["Publication type"] == "Journal article", "Journal"].dropna()
                     .value_counts().head(number).rename_axis("Journal").reset_index(name="Articles"))
            col1, col2 = st.columns(2)
            drills = []
            for col, df_p, label, value, title in (
                (col1, pubs, "Publisher", "Items", f"Top {number} publishers"),
                (col2, jours, "Journal", "Articles", f"Top {number} journals"),
            ):
                with col:
                    if df_p.empty:
                        st.info(f"No {label.lower()}s for this selection.")
                    elif as_table:
                        st.markdown(f"###### {title}")
                        st.dataframe(df_p, hide_index=True, use_container_width=True)
                    else:
                        picked = clickable(hbar(df_p, label, value, title), f"dash_click_{label.lower()}", axis="y")
                        if picked:
                            src = df_csv if label == "Publisher" else df_csv[df_csv["Publication type"] == "Journal article"]
                            drills.append((src[src[label].isin(picked)], join_labels(picked)))
            for items, heading in drills:
                item_list(items, heading)
        publishers_section()

    # ══ Open access & citations ═══════════════════════════════════════════════
    elif section == "Open access & citations":
        st.caption(f"Open access status and citation counts come from OpenAlex. They cover the "
                   f"**{len(oa_known):,}** items found there ({len(oa_known) / len(df_csv):.0%} of the items shown); "
                   f"an item counts as cited if OpenAlex lists at least one citation of it.")
        if oa_known.empty:
            st.info("None of these items were found in OpenAlex.")
        else:
            cites = pd.to_numeric(oa_known["Citation"], errors="coerce").fillna(0)
            cited_oa = cites[oa_known["is_oa"]]
            cited_closed = cites[~oa_known["is_oa"]]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Open access", f"{oa_known['is_oa'].mean():.0%}")
            k2.metric("Cited at least once", f"{oa_known['is_cited'].mean():.0%}")
            k3.metric("Median citations (OA)", f"{cited_oa.median():.0f}" if len(cited_oa) else "–",
                      help="Median, not average: a handful of very highly cited items would distort an average.")
            k4.metric("Median citations (non-OA)", f"{cited_closed.median():.0f}" if len(cited_closed) else "–")

            df_y = oa_known.assign(Year=pd.to_numeric(oa_known["Date year"], errors="coerce")).dropna(subset=["Year"])
            df_y = recent_years(df_y, col="Year")
            by_year = df_y.groupby("Year").agg(items=("is_oa", "size"), oa=("is_oa", "sum"),
                                               cited=("is_cited", "sum")).reset_index()
            by_year["Open access"] = (by_year["oa"] / by_year["items"] * 100).round(1)
            by_year["Cited"] = (by_year["cited"] / by_year["items"] * 100).round(1)

            col1, col2 = st.columns(2)
            with col1:
                fig = px.bar(by_year, x="Year", y="Open access", hover_data={"oa": True, "items": True},
                             labels={"Open access": "% open access", "oa": "Open access items", "items": "Items"},
                             title="Share of items that are open access (last 20 years)")
                fig.update_traces(marker_color="green")
                fig.update_yaxes(range=[0, 100])
                picked_oa = clickable(fig, "dash_click_oa")
            with col2:
                fig = px.bar(by_year, x="Year", y="Cited", hover_data={"cited": True, "items": True},
                             labels={"Cited": "% cited", "cited": "Cited items", "items": "Items"},
                             title="Share of items cited at least once (last 20 years)")
                fig.update_traces(marker_color="#17becf")
                fig.update_yaxes(range=[0, 100])
                picked_cited = clickable(fig, "dash_click_cited")
            st.caption("Recent items have had less time to be cited, so the cited share naturally drops in the latest years.")
            if picked_oa:
                yrs = [int(y) for y in picked_oa]
                item_list(df_y[df_y["is_oa"] & df_y["Year"].isin(yrs)],
                          f"Open access items published in {join_labels(sorted(yrs))}")
            if picked_cited:
                yrs = [int(y) for y in picked_cited]
                item_list(df_y[df_y["is_cited"] & df_y["Year"].isin(yrs)],
                          f"Cited items published in {join_labels(sorted(yrs))}")

    # ══ Topics ════════════════════════════════════════════════════════════════
    elif section == "Topics":
        # Mentions per item come from item_mentions.csv (made nightly by entity_mentions.py), so every
        # chart here simply counts the mentions of the items the filters select, instantly.
        @st.cache_data(show_spinner=False)
        def load_item_mentions(file_version):
            return pd.read_csv("item_mentions.csv", dtype=str, keep_default_na=False)

        item_keys = df_csv["Zotero link"].astype(str).str.rstrip("/").str.split("/").str[-1]

        def items_mentioning(typ, names):
            keys = set(mentions.loc[(mentions["Type"] == typ) & mentions["Name"].isin(names), "Item"])
            return df_csv[item_keys.isin(keys)]

        if os.path.exists("item_mentions.csv"):
            mentions = load_item_mentions(os.path.getmtime("item_mentions.csv"))
            mentions = mentions[mentions["Item"].isin(set(item_keys))]
        else:
            mentions = None

        # ── Countries ──
        st.markdown("##### Countries mentioned in titles",
                    help="A title counts once for each country it names, by name or adjective "
                         "(\"Turkey\", \"Türkiye\" or \"Turkish\").")
        if mentions is not None:
            countries = (mentions[mentions["Type"] == "Country"].groupby(["Name", "ISO3"]).size()
                         .reset_index(name="Mentions").rename(columns={"Name": "Country"}))
        else:   # before the first nightly run that makes item_mentions.csv
            countries = pd.read_csv("countries.csv").rename(columns={"Count": "Mentions"})
        countries["Country"] = countries["Country"].replace("UK", "United Kingdom")
        countries = countries.sort_values("Mentions", ascending=False).reset_index(drop=True)
        if countries.empty:
            st.info("None of these items' titles mention a country.")
        else:
            col1, col2 = st.columns([8, 3])
            with col1:
                not_on_map = render_country_map(countries, "Mentions", "mentions", key="home_country_map",
                                                height=450, on_click=(lambda: None) if mentions is not None else None)
                note = ":material/touch_app: Click a country to list its items." if mentions is not None else ""
                if not not_on_map.empty:
                    note += " Not on the map (no present-day country shape): " + ", ".join(
                        f"{r.Country} ({r.Mentions})" for r in not_on_map.itertuples()) + "."
                if note:
                    st.caption(note)
            with col2:
                st.dataframe(countries[["Country", "Mentions"]], height=450, hide_index=True, use_container_width=True)
            picked_country = clicked_country("home_country_map") if mentions is not None else None
            if picked_country:
                name = "UK" if picked_country == "United Kingdom" else picked_country
                item_list(items_mentioning("Country", [name]), f"Titles mentioning {picked_country}")

        # ── Agencies, people, places ──
        st.markdown("##### Intelligence agencies, people and places",
                    help="Mentions in titles and abstracts. Agencies come from a curated list that merges each "
                         "agency's names (MI6, SIS and Secret Intelligence Service count as one). People and places "
                         "are found automatically, then cleaned up; countries are left to the map above.")
        if mentions is None:
            st.info("These charts appear after the next full database update.")
        else:
            lists = []
            cols = st.columns(3)
            for col, typ, chart_title, unit in ((cols[0], "Agency", "Top 15 intelligence agencies", "Agency"),
                                                (cols[1], "Person", "Top 15 people", "Person"),
                                                (cols[2], "Place", "Top 15 places (cities and regions)", "Place")):
                with col:
                    top = (mentions.loc[mentions["Type"] == typ, "Name"].value_counts().head(15)
                           .rename_axis(unit).reset_index(name="Items"))
                    if top.empty:
                        st.info(f"No {unit.lower()} mentions for these items.")
                        continue
                    picked = clickable(hbar(top, unit, "Items", chart_title, height=520), f"dash_click_{typ.lower()}", axis="y")
                    if picked:
                        lists.append((items_mentioning(typ, picked), f"Mentioning {join_labels(picked)}"))
            for items, heading in lists:
                item_list(items, heading)

        @st.fragment
        def wordcloud_section():
            # Drawn only on request: building a word cloud is the slowest part of the dashboard.
            st.markdown("##### Word cloud")
            wordcloud_opt = st.radio(
                "Show a word cloud of:",
                ("Don't show", "Titles", "Abstracts"),
                horizontal=True,
                key="dash_wordcloud",
                help="Word clouds take a few seconds to draw, so they are off by default.",
            )
            if wordcloud_opt == "Don't show":
                st.caption("Choose Titles or Abstracts to draw a word cloud of the items shown.")
                return
            df_wc = df_csv.copy()
            if wordcloud_opt == "Abstracts":
                df_wc = df_wc.dropna(subset=["Abstract"])
                st.caption(f"Based on the {len(df_wc):,} items that have an abstract.")
                df_wc["Title"] = df_wc["Abstract"].astype(str)
            with st.spinner("Drawing the word cloud..."):
                render_wordcloud(df_wc, title=f"Top words in {wordcloud_opt.lower()}")
        wordcloud_section()


with tab2:
    # Built only while the Dashboard tab is open, so the Publications tab doesn't pay for it
    if tab2.open:
        st.header("Dashboard", anchor=False)
        render_dashboard()


st.write("---")
with st.expander("Acknowledgements"):
    st.subheader("Acknowledgements", anchor=False)
    st.write("""
    The following sources are used to collate some of the items and events in this website:
    1. [King's Centre for the Study of Intelligence (KCSI) digest](https://kcsi.uk/kcsi-digests) compiled by Kayla Berg
    2. [International Association for Intelligence Education (IAIE) digest](https://www.iafie.org/Login.aspx) compiled by Filip Kovacevic

    Contributors with comments and sources:
    1. Daniela Richterove
    2. Steven Wagner
    3. Sophie Duroy

    Proudly sponsored by the [King's Centre for the Study of Intelligence](https://kcsi.uk/)
    """)

display_custom_license()

