"""PDF of a dashboard: one page for each dashboard tab, with the IntelArchive logo.

Drawn with matplotlib (already installed with wordcloud), so no browser or extra
package is needed. Only the Figure class is used, which is safe with several users.
world_outlines.json holds simplified country shapes (Natural Earth, public domain).
"""
import datetime
import io
import json
import math
import re
import textwrap
from pathlib import Path

import pandas as pd
from matplotlib import image as mpimg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from authors_dict import name_replacements

HERE = Path(__file__).parent
LOGO = HERE / "images/01_logo/IntelArchive_Digital_Logo_Colour-Positive.png"
WORLD = HERE / "world_outlines.json"

BLUE = "#1f77b4"
GREY = "#666666"
A4 = (8.27, 11.69)
LEFT, WIDTH = 0.09, 0.85
MAP_COLOURS = LinearSegmentedColormap.from_list("ia", ["#fdd0a2", "#fd8d3c", "#d94801", "#7f2704"])


# ── Drawing helpers ──────────────────────────────────────────────────────────
def _plain(text):
    """Stop matplotlib reading a '$' in a name as the start of a formula."""
    return str(text).replace("$", r"\$")


def _short(text, width):
    return _plain(textwrap.shorten(str(text), width, placeholder="…"))


def _page(heading, note=""):
    """A new A4 page with the logo, a heading and up to two lines of explanation."""
    fig = Figure(figsize=A4)
    if LOGO.exists():
        logo = fig.add_axes([0.76, 0.918, 0.18, 0.066])
        logo.imshow(mpimg.imread(LOGO), interpolation="antialiased")
        logo.axis("off")
    size = 18 if len(heading) <= 36 else 14
    fig.text(LEFT, 0.945, _short(heading, 55), fontsize=size, fontweight="bold")
    for i, line in enumerate(textwrap.wrap(note, 78)[:2]):
        fig.text(LEFT, 0.927 - i * 0.014, _plain(line), fontsize=9, color=GREY)
    return fig


def _heading(fig, y, text):
    fig.text(LEFT, y, text, fontsize=11, fontweight="bold")


def _metrics(fig, y, metrics):
    for i, (label, value) in enumerate(metrics):
        x = LEFT + i * WIDTH / max(len(metrics), 4)
        fig.text(x, y, str(value), fontsize=18, color=BLUE, fontweight="bold")
        fig.text(x, y - 0.017, label, fontsize=9, color=GREY)


def _tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8, colors="#333333")
    ax.yaxis.grid(True, color="#e6e6e6")
    ax.set_axisbelow(True)


def _nothing(ax, text):
    ax.text(0.5, 0.5, text, ha="center", va="center", color=GREY, transform=ax.transAxes)
    ax.set_axis_off()


def _columns(ax, series, colour=BLUE):
    """Upright bars; the index holds the labels."""
    if series.empty:
        return _nothing(ax, "No dated items")
    _tidy(ax)
    if pd.api.types.is_integer_dtype(series.index):
        ax.bar(series.index, series.values, color=colour, width=0.8)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
        ax.ticklabel_format(axis="x", useOffset=False, style="plain")
    else:
        ax.bar(range(len(series)), series.values, color=colour)
        ax.set_xticks(range(len(series)), series.index)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))


def _sideways(fig, y, height, heading, series, label_width=42):
    """A heading, then sideways bars with the largest at the top, each with its figure."""
    _heading(fig, y + height + 0.012, heading)
    ax = fig.add_axes([0.39, y, 0.53, height])
    if series.empty:
        return _nothing(ax, "Nothing for this selection")
    series = series.sort_values(kind="stable")
    positions = range(len(series))
    bars = ax.barh(positions, series.values, color=BLUE, height=0.75)
    ax.set_yticks(positions, [_short(i, label_width) for i in series.index])
    ax.bar_label(bars, labels=[f"{v:,}" for v in series.values], padding=3, fontsize=7.5)
    ax.set_xlim(0, max(series.max(), 1) * 1.15)
    ax.set_ylim(-0.6, len(series) - 0.4)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.set_xticks([])
    ax.tick_params(labelsize=8, colors="#333333")


def _height(n, per_bar=0.0155, smallest=0.06, largest=0.34):
    return min(largest, max(smallest, n * per_bar))


# ── Figures from the items ───────────────────────────────────────────────────
def _years(df):
    return pd.to_numeric(df["Date published"].fillna("").astype(str).str.strip().str[:4], errors="coerce")


def _last_20(years):
    """True for years within the last 20 of the selection."""
    if not years.notna().any():
        return years.notna()
    top = min(int(years.max()), datetime.date.today().year)
    return (years >= top - 19) & (years <= top)


def _author_names(df):
    names = df["FirstName2"].dropna().astype(str).str.split(",").explode().str.strip()
    names = names.map(name_replacements).fillna(names)
    return names[~names.isin(["", "nan", "None"])]


# ── Pages ────────────────────────────────────────────────────────────────────
def _overview_page(title, subtitle, metrics, df, month_of, added):
    fig = _page(title, subtitle)
    _metrics(fig, 0.875, metrics)
    dates = df["Date published"].fillna("").astype(str).str.strip()
    this_year = datetime.date.today().year
    if month_of and "Year only" in df.columns:
        dates_with_month = dates[~df["Year only"].astype(bool)]
    else:
        dates_with_month = dates
    if month_of and dates_with_month.str.match(rf"{month_of}-\d\d").any():
        picked = dates_with_month[dates_with_month.str.startswith(f"{month_of}-")]
        months = pd.to_numeric(picked.str[5:7], errors="coerce").dropna().astype(int)
        counts = months.value_counts().reindex(range(1, 13), fill_value=0)
        counts.index = [datetime.date(2000, m, 1).strftime("%b") for m in counts.index]
        heading = f"Items published in {month_of}, by month"
    else:
        years = _years(df).dropna().astype(int)
        counts = years[years <= this_year + 1].value_counts().sort_index()
        heading = "Items by publication year"
    _heading(fig, 0.81, heading)
    _columns(fig.add_axes([LEFT, 0.60, WIDTH, 0.20]), counts)
    types = df["Publication type"].value_counts().head(10)
    _sideways(fig, 0.33, 0.21, "Items by publication type", types)

    if added is not None and added.notna().any():
        per_year = added.dropna().dt.year.astype(int).value_counts().sort_index()
        _heading(fig, 0.262, "Items added per year")
        _columns(fig.add_axes([LEFT, 0.08, 0.38, 0.17]), per_year)
        fig.text(0.56, 0.262, "Running total of these items", fontsize=11, fontweight="bold")
        total = fig.add_axes([0.56, 0.08, 0.38, 0.17])
        _tidy(total)
        total.plot(per_year.index, per_year.cumsum(), color=BLUE, marker="o", markersize=3)
        total.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        total.ticklabel_format(axis="x", useOffset=False, style="plain")
        total.set_ylim(bottom=0)
    return fig


def _collections_page(rows):
    """rows: one row per (item, collection), with 'Collection_Name' and 'Date published'."""
    rows = rows[rows["Collection_Name"] != "01 Intelligence history"]
    name = rows["Collection_Name"].astype(str).str.replace(r"^[\d.]+\s*", "", regex=True)
    counts = name.value_counts().head(10)
    fig = _page("Collections", "The ten collections with the most items.")
    if counts.empty:
        _heading(fig, 0.86, "None of these items are in a collection.")
        return fig
    _sideways(fig, 0.63, 0.24, "Top collections by number of items", counts)
    growth = pd.DataFrame({"Collection": name, "Year": _years(rows)}).dropna(subset=["Year"])
    growth = growth[growth["Collection"].isin(counts.index)]
    if growth.empty:
        return fig
    table = growth.groupby(["Year", "Collection"]).size().unstack(fill_value=0).sort_index().cumsum()
    _heading(fig, 0.565, "Growth of these collections (cumulative, by publication year)")
    ax = fig.add_axes([LEFT, 0.23, WIDTH, 0.32])
    _tidy(ax)
    for collection in [c for c in counts.index if c in table.columns]:
        ax.plot(table.index.astype(int), table[collection], label=_short(collection, 45), linewidth=1.3)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
    ax.ticklabel_format(axis="x", useOffset=False, style="plain")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, fontsize=8, frameon=False)
    return fig


def _authors_page(df, number):
    fig = _page("Authors", "Authors with the most publications, and how often authors write together.")
    top = _author_names(df).value_counts().head(number)
    height = _height(len(top), 0.0155)
    _sideways(fig, 0.87 - height, height, f"Top {len(top)} authors", top)

    multi = df[df["Publication type"] != "Thesis"]
    if multi.empty:
        return fig
    together = multi["FirstName2"].apply(lambda x: isinstance(x, str) and "," in x)
    _heading(fig, 0.465, "Single- and multi-authored publications (theses left out)")
    _metrics(fig, 0.425, [("Multi-authored", f"{together.mean():.0%}"),
                          ("Single-authored", f"{1 - together.mean():.0%}")])
    years = _years(multi)
    keep = _last_20(years)
    trend = together[keep].groupby(years[keep].astype(int)).mean() * 100
    if len(trend) > 1:
        _heading(fig, 0.36, "Share by publication year (last 20 years)")
        ax = fig.add_axes([LEFT, 0.11, WIDTH, 0.23])
        _tidy(ax)
        ax.plot(trend.index, trend.values, color="goldenrod", marker="o", markersize=3, label="Multi-authored")
        ax.plot(trend.index, 100 - trend.values, color="green", marker="o", markersize=3, label="Single-authored")
        ax.set_ylim(0, 100)
        ax.set_ylabel("% of publications", fontsize=8)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8, frameon=False)
    return fig


def _publishers_page(df):
    fig = _page("Publishers & journals")
    publishers = df.loc[df["Publication type"] != "Podcast", "Publisher"].dropna().value_counts().head(10)
    journals = df.loc[df["Publication type"] == "Journal article", "Journal"].dropna().value_counts().head(10)
    _sideways(fig, 0.58, 0.29, f"Top {len(publishers)} publishers", publishers)
    _sideways(fig, 0.18, 0.29, f"Top {len(journals)} journals (by articles)", journals)
    return fig


def _access_page(df):
    known = df[df["OA status"].notna()]
    fig = _page("Open access & citations",
                f"From OpenAlex, covering the {len(known):,} of {len(df):,} items found there. "
                "An item counts as cited if OpenAlex lists at least one citation of it.")
    if known.empty:
        _heading(fig, 0.86, "None of these items were found in OpenAlex.")
        return fig
    is_oa = known["OA status"].astype(str).str.lower() == "true"
    cites = pd.to_numeric(known["Citation"], errors="coerce").fillna(0)
    cited = cites > 0
    median = lambda s: f"{s.median():.0f}" if len(s) else "–"
    _metrics(fig, 0.865, [("Open access", f"{is_oa.mean():.0%}"), ("Cited at least once", f"{cited.mean():.0%}"),
                          ("Median citations (OA)", median(cites[is_oa])),
                          ("Median citations (non-OA)", median(cites[~is_oa]))])
    years = _years(known)
    keep = _last_20(years)
    for y, flag, colour, heading in (
            (0.50, is_oa, "green", "Share of items that are open access (last 20 years)"),
            (0.15, cited, "#17becf", "Share of items cited at least once (last 20 years)")):
        _heading(fig, y + 0.265, heading)
        ax = fig.add_axes([LEFT, y, WIDTH, 0.25])
        share = flag[keep].groupby(years[keep].astype(int)).mean() * 100
        _columns(ax, share, colour)
        if not share.empty:
            ax.set_ylim(0, 100)
    fig.text(LEFT, 0.105, "Recent items have had less time to be cited, so the cited share drops in the latest years.",
             fontsize=8, color=GREY)
    return fig


def _draw_map(fig, box, counts):
    """counts: a table with 'Country', 'ISO3' and 'Mentions'."""
    ax = fig.add_axes(box)
    shapes = json.loads(WORLD.read_text())
    values = counts.dropna(subset=["ISO3"]).groupby("ISO3")["Mentions"].sum()
    values = values[values > 0]
    norm = LogNorm(1, max(values.max() if len(values) else 10, 10))
    polygons, colours = [], []
    for code, ring in shapes:
        colour = MAP_COLOURS(norm(values[code])) if code in values.index else "#e5e5e5"
        lons = [lon for lon, _ in ring]
        shifts = [0]
        if any(abs(a - b) > 180 for a, b in zip(lons, lons[1:])):    # crosses the date line
            lons = [lon + 360 if lon < 0 else lon for lon in lons]
            shifts = [0, -360]                                        # draw at both edges of the map
        for shift in shifts:
            polygons.append([(lon + shift, lat * 1.15) for lon, (_, lat) in zip(lons, ring)])
            colours.append(colour)
    ax.add_collection(PolyCollection(polygons, facecolors=colours, edgecolors="white", linewidths=0.3))
    ax.set_xlim(-180, 180)
    ax.set_ylim(-60 * 1.15, 85 * 1.15)
    ax.set_aspect("equal")
    ax.axis("off")
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=MAP_COLOURS), cax=fig.add_axes([0.33, box[1] - 0.012, 0.34, 0.009]),
                       orientation="horizontal")
    ticks = [t for t in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000) if t <= norm.vmax]
    if len(ticks) > 6:
        ticks = [t for t in ticks if str(t)[0] == "1"] + ([] if str(ticks[-1])[0] == "1" else [ticks[-1]])
    bar.set_ticks(ticks, labels=[f"{t:,}" for t in ticks])
    bar.minorticks_off()
    bar.ax.tick_params(labelsize=7)
    bar.set_label("Mentions", fontsize=8)


def _topic_pages(mentions):
    """mentions: rows of item_mentions.csv for the items shown."""
    countries = (mentions[mentions["Type"] == "Country"].groupby(["Name", "ISO3"]).size()
                 .reset_index(name="Mentions").rename(columns={"Name": "Country"}))
    countries["Country"] = countries["Country"].replace("UK", "United Kingdom")
    countries = countries.sort_values("Mentions", ascending=False)

    fig = _page("Countries mentioned in titles",
                "A title counts once for each country it names, by name or adjective.")
    if countries.empty:
        _heading(fig, 0.86, "None of these items' titles mention a country.")
    else:
        _draw_map(fig, [0.03, 0.56, 0.94, 0.33], countries)
        top = countries.head(20).set_index("Country")["Mentions"]
        _sideways(fig, 0.45 - _height(len(top), 0.0175), _height(len(top), 0.0175), f"Top {len(top)} countries", top)
    yield fig

    fig = _page("Agencies, people and places", "Mentions in titles and abstracts.")
    for y, kind, heading in ((0.66, "Agency", "Top intelligence agencies"), (0.37, "Person", "Top people"),
                             (0.08, "Place", "Top places (cities and regions)")):
        top = mentions.loc[mentions["Type"] == kind, "Name"].value_counts().head(15)
        _sideways(fig, y, 0.215, heading, top)
    yield fig


def _wordcloud_page(picture):
    fig = _page("Word cloud", "The most frequent words in the titles.")
    ax = fig.add_axes([LEFT, 0.42, WIDTH, 0.46])
    ax.imshow(picture, interpolation="bilinear")
    ax.axis("off")
    return fig


def dashboard_pdf(title, subtitle, metrics, df, month_of=None, added=None, collections=None,
                  mentions=None, wordcloud=None, authors=20):
    """title, subtitle, metrics [(label, value)]: the first page. df: one row per item.
    month_of: a year, to chart it by month. added: dates items were added.
    collections: one row per (item, collection). mentions: rows of item_mentions.csv.
    wordcloud: a function returning the word cloud picture. Returns the PDF as bytes."""
    def pages():
        yield _overview_page(title, subtitle, metrics, df, month_of, added)
        if collections is not None:
            yield _collections_page(collections)
        yield _authors_page(df, authors)
        yield _publishers_page(df)
        yield _access_page(df)
        if mentions is not None:
            yield from _topic_pages(mentions)
        if wordcloud is not None and df["Title"].notna().any():
            try:
                picture = wordcloud()
            except Exception as e:          # the rest of the report is still worth having
                print(f"Word cloud left out of the PDF: {e}")
            else:
                yield _wordcloud_page(picture)

    built = list(pages())
    today = datetime.date.today()
    for number, fig in enumerate(built, 1):
        fig.text(LEFT, 0.025, f"IntelArchive · intelligence.streamlit.app · "
                              f"Downloaded {today.day} {today.strftime('%B %Y')}", fontsize=8, color=GREY)
        fig.text(LEFT + WIDTH, 0.025, f"Page {number} of {len(built)}", fontsize=8, color=GREY, ha="right")
    out = io.BytesIO()
    with PdfPages(out) as pdf:
        for fig in built:
            pdf.savefig(fig, dpi=200)
    return out.getvalue()


def file_name(title):
    slug = re.sub(r"[^a-z0-9]+", "-", str(title).lower()).strip("-")[:60] or "dashboard"
    return f"intelarchive-{slug}-{datetime.date.today():%Y-%m-%d}.pdf"
