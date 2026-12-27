"""Dashboard shared by the collection sub-pages and Global intelligence.

One component, laid out like the home page dashboard: headline figures, a row of section
buttons (only the chosen section is drawn), sideways bar charts with readable labels, and
bars you can click to list the items behind them. It is a fragment: its own buttons and
sliders redraw only the dashboard, not the whole page.
"""
import datetime
import re

import pandas as pd
import plotly.express as px
import streamlit as st

from authors_dict import name_replacements
from dashboard_pdf import dashboard_pdf, file_name as pdf_name
from format_entry import format_entry
from shared_utils import _generate_wordcloud_image, render_wordcloud

ITEM_PAGE = "https://intelligence.streamlit.app/?item="
BAR_COLOUR = "#1f77b4"
SECTIONS = ["Overview", "Authors", "Publishers & journals", "Open access & citations", "Word cloud"]


# ── Small helpers ─────────────────────────────────────────────────────────────
def _years(series):
    """Publication year as a number (or NaN), from dates like '2024-05-01' or '2024'."""
    return pd.to_numeric(series.astype(str).str.strip().str[:4], errors="coerce")


def _author_rows(df):
    """One row per (item, author), with known name variants merged."""
    names = df["FirstName2"].apply(lambda x: [n.strip() for n in x.split(",")] if isinstance(x, str) and x.strip() else [])
    out = df.assign(Author_name=names).explode("Author_name")
    out["Author_name"] = out["Author_name"].map(name_replacements).fillna(out["Author_name"])
    return out[out["Author_name"].notna() & ~out["Author_name"].isin(["", "nan", "None"])]


def _hbar(df, label_col, value_col, title, height=None):
    """Sideways bar chart, largest at the top, so long names stay readable."""
    df = df.sort_values(value_col)
    fig = px.bar(df, x=value_col, y=label_col, orientation="h", title=title,
                 height=height or max(300, 28 * len(df) + 110))
    fig.update_layout(yaxis_title=None, xaxis_title=value_col, margin=dict(l=10, r=10, t=50, b=10))
    fig.update_traces(marker_color=BAR_COLOUR)
    return fig


def _recent(df, year_col, n=20):
    yrs = df[year_col]
    if yrs.notna().any():
        top = min(int(yrs.max()), datetime.date.today().year)
        return df[(yrs >= top - n + 1) & (yrs <= top)]
    return df


def _clickable(fig, key, axis="x"):
    """Draw a chart whose bars can be clicked; returns the clicked bar labels."""
    event = st.plotly_chart(fig, width="stretch", on_select="rerun", selection_mode="points", key=key)
    try:
        points = event["selection"]["points"]
    except (KeyError, TypeError):
        points = []
    return list(dict.fromkeys(p[axis] for p in points if p.get(axis) is not None))


def _join(labels):
    labels = [str(l) for l in labels]
    return labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " and " + labels[-1]


def _item_list(items, heading):
    """The items behind a clicked bar, newest first, each linking to its IntelArchive page."""
    items = items.drop_duplicates(subset="Zotero link")
    keys = items["Zotero link"].astype(str).str.rstrip("/").str.split("/").str[-1]
    table = pd.DataFrame({
        "Title": items["Title"],
        "Author(s)": items["FirstName2"].fillna(""),
        "Type": items["Publication type"],
        "Published": items["Date published"].fillna("").astype(str),
        "Source": items["Journal"].where(items["Publication type"] == "Journal article", items["Publisher"]).fillna(""),
        "Details": ITEM_PAGE + keys,
    }).sort_values("Published", ascending=False)
    with st.container(border=True):
        st.markdown(f"**{heading}** · {len(table):,} item{'' if len(table) == 1 else 's'}")
        st.dataframe(table, hide_index=True, width="stretch", height=min(420, 35 * len(table) + 38),
                     column_config={"Title": st.column_config.TextColumn(width="large"),
                                    "Details": st.column_config.LinkColumn("Details", display_text="Open")})
        st.caption("Click another bar to change the list. Double-click the chart to clear it.")


# ── The dashboard ─────────────────────────────────────────────────────────────
@st.fragment
def render_collection_dashboard(df, title, key):
    """df: the items currently shown on the page (after its filters); title: e.g. the collection
    or country name; key: a short unique prefix for this page's widgets."""
    k = lambda name: f"{key}_{name}"
    title = re.sub(r"^[\d.]+\s*", "", str(title))          # "01.3 1800-1914" -> "1800-1914"
    df = df.drop_duplicates(subset="Zotero link").copy()
    st.subheader(f"Dashboard: {title}", anchor=False)
    if df.empty:
        st.info("No items match the current filters.")
        return

    df["_year"] = _years(df["Date published"])
    oa_known = df[df["OA status"].notna()].copy()
    oa_known["_oa"] = oa_known["OA status"].astype(str).str.lower() == "true"
    oa_known["_cited"] = pd.to_numeric(oa_known["Citation"], errors="coerce").fillna(0) > 0
    authors = _author_rows(df)

    # Headline figures
    years = df["_year"].dropna()
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Items", f"{len(df):,}")
    m2.metric("Authors", f"{authors['Author_name'].nunique():,}")
    m3.metric("Journals", f"{df.loc[df['Publication type'] == 'Journal article', 'Journal'].nunique():,}")
    m4.metric("Open access", f"{oa_known['_oa'].mean():.0%}" if len(oa_known) else "–",
              help=f"Share of the {len(oa_known):,} items found in OpenAlex that are open access.")
    m5.metric("Years covered", f"{int(years.min())}–{int(years.max())}" if len(years) else "–")

    section = st.segmented_control("Dashboard section", SECTIONS, default="Overview", required=True,
                                   key=k("section"), label_visibility="collapsed") or "Overview"
    st.caption(":material/touch_app: Click a bar in a chart to list the items behind it.")

    if section == "Overview":
        def overview_report():
            """Built only when the button is clicked."""
            metrics = [("Items", f"{len(df):,}"), ("Authors", f"{authors['Author_name'].nunique():,}"),
                       ("Journals", f"{df.loc[df['Publication type'] == 'Journal article', 'Journal'].nunique():,}"),
                       ("Open access", f"{oa_known['_oa'].mean():.0%}" if len(oa_known) else "–"),
                       ("Years covered", f"{int(years.min())}–{int(years.max())}" if len(years) else "–")]
            def cloud():
                return _generate_wordcloud_image(tuple(df["Title"].fillna("")), "Top words in titles")

            return dashboard_pdf(f"Dashboard: {title}" if len(title) < 45 else title,
                                "Items shown on this IntelArchive page, including any filters applied there.",
                                 metrics, df, wordcloud=cloud, authors=15)

        st.download_button("Download dashboard (PDF)", data=overview_report, file_name=pdf_name(title),
                           mime="application/pdf", on_click="ignore", icon=":material/picture_as_pdf:",
                           key=k("pdf"))
        lists = []
        c1, c2 = st.columns([3, 2])
        with c1:
            by_year = (years.astype(int).value_counts().sort_index()
                       .rename_axis("Publication year").reset_index(name="Items"))
            fig = px.bar(by_year, x="Publication year", y="Items", title="Items by publication year")
            fig.update_traces(marker_color=BAR_COLOUR)
            fig.update_layout(margin=dict(t=50, b=10))
            picked = _clickable(fig, k("click_year"))
            if picked:
                lists.append((df[df["_year"].isin([int(y) for y in picked])],
                              f"Published in {_join(sorted(int(y) for y in picked))}"))
        with c2:
            by_type = df["Publication type"].value_counts().rename_axis("Publication type").reset_index(name="Items")
            picked = _clickable(_hbar(by_type, "Publication type", "Items", "Items by publication type", height=420),
                                k("click_type"), axis="y")
            if picked:
                lists.append((df[df["Publication type"].isin(picked)], _join(picked)))
        for items, heading in lists:
            _item_list(items, heading)

    elif section == "Authors":
        present = [t for t in ("Journal article", "Book", "Book chapter") if (df["Publication type"] == t).any()]
        c1, c2, c3 = st.columns([2, 3, 1])
        with c1:
            number = st.slider("Number of authors to show", 5, 30, 15, key=k("n_authors"))
        with c2:
            type_choice = st.radio("Publication type", ["All types"] + present, horizontal=True, key=k("author_type"))
        with c3:
            as_table = st.toggle("Show as table", key=k("authors_table"))
        rows = authors if type_choice == "All types" else authors[authors["Publication type"] == type_choice]
        top = (rows["Author_name"].value_counts().head(number)
               .rename_axis("Author").reset_index(name="Publications"))
        heading = f"Top {len(top)} authors" + ("" if type_choice == "All types" else f" ({type_choice.lower()}s)")
        if top.empty:
            st.info("No authors for this selection.")
        elif as_table:
            st.markdown(f"###### {heading}")
            st.dataframe(top, hide_index=True, width="stretch")
        else:
            picked = _clickable(_hbar(top, "Author", "Publications", heading), k("click_author"), axis="y")
            if picked:
                _item_list(rows[rows["Author_name"].isin(picked)], f"By {_join(picked)}")

        multi = df[df["Publication type"] != "Thesis"].copy()
        multi["_multi"] = multi["FirstName2"].apply(lambda x: isinstance(x, str) and "," in x)
        if len(multi):
            st.markdown("##### Single- and multi-authored publications",
                        help="Theses are left out, as they are single-authored by design.")
            s1, s2 = st.columns(2)
            s1.metric("Multi-authored", f"{multi['_multi'].mean():.0%}")
            s2.metric("Single-authored", f"{1 - multi['_multi'].mean():.0%}")
            trend = _recent(multi.dropna(subset=["_year"]), "_year").groupby("_year")["_multi"].mean().mul(100).round(1)
            if len(trend) > 1:
                plot = pd.DataFrame({"Year": trend.index.astype(int), "Multi-authored": trend.values,
                                     "Single-authored": (100 - trend).values}).melt(
                    id_vars="Year", var_name="Authorship", value_name="% of publications")
                fig = px.line(plot, x="Year", y="% of publications", color="Authorship", markers=True,
                              color_discrete_map={"Multi-authored": "goldenrod", "Single-authored": "green"},
                              title="Share of single- and multi-authored publications by year (last 20 years)")
                st.plotly_chart(fig, width="stretch")

    elif section == "Publishers & journals":
        c1, c2 = st.columns([3, 1])
        with c1:
            number = st.slider("Number to show", 5, 30, 10, key=k("n_publishers"))
        with c2:
            as_table = st.toggle("Show as tables", key=k("publishers_table"))
        articles = df[df["Publication type"] == "Journal article"]
        pubs = df.loc[df["Publication type"] != "Podcast", "Publisher"].dropna().value_counts().head(number).rename_axis("Publisher").reset_index(name="Items")
        jours = articles["Journal"].dropna().value_counts().head(number).rename_axis("Journal").reset_index(name="Articles")
        lists = []
        c1, c2 = st.columns(2)
        for col, data, label, value, source in ((c1, pubs, "Publisher", "Items", df),
                                                 (c2, jours, "Journal", "Articles", articles)):
            with col:
                chart_title = f"Top {len(data)} {label.lower()}s"
                if data.empty:
                    st.info(f"No {label.lower()}s for this selection.")
                elif as_table:
                    st.markdown(f"###### {chart_title}")
                    st.dataframe(data, hide_index=True, width="stretch")
                else:
                    picked = _clickable(_hbar(data, label, value, chart_title), k(f"click_{label.lower()}"), axis="y")
                    if picked:
                        lists.append((source[source[label].isin(picked)], _join(picked)))
        for items, heading in lists:
            _item_list(items, heading)

    elif section == "Open access & citations":
        if oa_known.empty:
            st.info("None of these items were found in OpenAlex, which provides open access and citation data.")
        else:
            st.caption(f"Open access status and citation counts come from OpenAlex. They cover the "
                       f"**{len(oa_known):,}** items found there ({len(oa_known) / len(df):.0%} of the items shown).")
            cites = pd.to_numeric(oa_known["Citation"], errors="coerce").fillna(0)
            k1, k2, k3 = st.columns(3)
            k1.metric("Open access", f"{oa_known['_oa'].mean():.0%}")
            k2.metric("Cited at least once", f"{oa_known['_cited'].mean():.0%}")
            k3.metric("Median citations", f"{cites.median():.0f}",
                      help="Median, not average: a handful of very highly cited items would distort an average.")
            per_year = _recent(oa_known.dropna(subset=["_year"]), "_year")
            by_year = per_year.groupby("_year").agg(items=("_oa", "size"), oa=("_oa", "sum"), cited=("_cited", "sum")).reset_index()
            by_year["Year"] = by_year["_year"].astype(int)
            by_year["% open access"] = (by_year["oa"] / by_year["items"] * 100).round(1)
            by_year["% cited"] = (by_year["cited"] / by_year["items"] * 100).round(1)
            lists = []
            c1, c2 = st.columns(2)
            for col, column, colour, flag, label, chart_title in (
                (c1, "% open access", "green", "_oa", "Open access items", "Share of items that are open access (last 20 years)"),
                (c2, "% cited", "#17becf", "_cited", "Cited items", "Share of items cited at least once (last 20 years)"),
            ):
                with col:
                    fig = px.bar(by_year, x="Year", y=column, title=chart_title, hover_data={"items": True})
                    fig.update_traces(marker_color=colour)
                    fig.update_yaxes(range=[0, 100])
                    picked = _clickable(fig, k(f"click{flag}"))
                    if picked:
                        yrs = [int(y) for y in picked]
                        lists.append((per_year[per_year[flag] & per_year["_year"].isin(yrs)],
                                      f"{label} published in {_join(sorted(yrs))}"))
            st.caption("Recent items have had less time to be cited, so the cited share naturally drops in the latest years.")
            for items, heading in lists:
                _item_list(items, heading)

    elif section == "Word cloud":
        choice = st.radio("Word cloud of:", ("Titles", "Abstracts"), horizontal=True, key=k("wordcloud"))
        source = df if choice == "Titles" else df.dropna(subset=["Abstract"]).assign(Title=lambda d: d["Abstract"].astype(str))
        if choice == "Abstracts":
            st.caption(f"Based on the {len(source):,} items that have an abstract.")
        if source.empty:
            st.info("No text to draw a word cloud from.")
        else:
            with st.spinner("Drawing the word cloud..."):
                render_wordcloud(source, title=f"Top words in {choice.lower()}: {title}")
