"""One-page PDF of a dashboard's overview: headline figures and charts.

Drawn with matplotlib (already installed with wordcloud), so no browser or extra
package is needed. Only the Figure class is used, which is safe with several users.
"""
import datetime
import io
import re
import textwrap

import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

BLUE = "#1f77b4"
GREY = "#666666"
A4 = (8.27, 11.69)


def _plain(text):
    """Stop matplotlib reading a '$' in a name as the start of a formula."""
    return str(text).replace("$", r"\$")


def _tidy(ax, title):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8, colors="#333333")


def _columns(ax, series, title):
    """Upright bars; the index holds the labels."""
    _tidy(ax, title)
    if series.empty:
        ax.text(0.5, 0.5, "No dated items", ha="center", va="center", color=GREY, transform=ax.transAxes)
        ax.set_axis_off()
        return
    if pd.api.types.is_integer_dtype(series.index):
        ax.bar(series.index, series.values, color=BLUE, width=0.8)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
        ax.ticklabel_format(axis="x", useOffset=False, style="plain")
    else:
        ax.bar(range(len(series)), series.values, color=BLUE)
        ax.set_xticks(range(len(series)), series.index)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.grid(True, color="#e6e6e6")
    ax.set_axisbelow(True)


def _sideways(ax, series, title):
    """Sideways bars, largest at the top, each with its figure."""
    _tidy(ax, title)
    series = series.sort_values()
    bars = ax.barh([_plain(textwrap.shorten(str(i), 30, placeholder="…")) for i in series.index],
                   series.values, color=BLUE)
    ax.bar_label(bars, labels=[f"{v:,}" for v in series.values], padding=3, fontsize=8)
    ax.set_xlim(0, max(series.max(), 1) * 1.15)
    ax.spines["bottom"].set_visible(False)
    ax.set_xticks([])


def overview_pdf(title, subtitle, metrics, df, month_of=None, added=None, link=""):
    """title, subtitle: headings. metrics: [(label, value)]. df: one row per item, with
    'Date published' and 'Publication type'. month_of: a year, to chart it by month.
    added: dates items were added, for the growth chart. Returns the PDF as bytes."""
    dates = df["Date published"].fillna("").astype(str).str.strip()
    this_year = datetime.date.today().year

    if month_of and dates.str.match(rf"{month_of}-\d\d").any():
        months = pd.to_numeric(dates[dates.str.startswith(f"{month_of}-")].str[5:7], errors="coerce").dropna()
        counts = months.astype(int).value_counts().reindex(range(1, 13), fill_value=0)
        counts.index = [datetime.date(2000, m, 1).strftime("%b") for m in counts.index]
        time_title = f"Items published in {month_of}, by month"
    else:
        years = pd.to_numeric(dates.str[:4], errors="coerce").dropna().astype(int)
        counts = years[years <= this_year + 1].value_counts().sort_index()
        time_title = "Items by publication year"

    fig = Figure(figsize=A4)
    left, width = 0.09, 0.85
    fig.text(left, 0.955, _plain(title), fontsize=18, fontweight="bold")
    y = 0.937
    for line in textwrap.wrap(subtitle, 95)[:3]:
        fig.text(left, y, _plain(line), fontsize=9, color=GREY)
        y -= 0.014

    for i, (label, value) in enumerate(metrics):
        x = left + i * width / len(metrics)
        fig.text(x, 0.875, str(value), fontsize=18, color=BLUE, fontweight="bold")
        fig.text(x, 0.858, label, fontsize=9, color=GREY)

    with_growth = added is not None and added.notna().any()
    _columns(fig.add_axes([left, 0.60, width, 0.20]), counts, time_title)
    fig.text(left, 0.548, "Items by publication type", fontsize=11, fontweight="bold")
    _sideways(fig.add_axes([0.28, 0.33, 0.63, 0.21]), df["Publication type"].value_counts().head(10), "")

    if with_growth:
        per_year = added.dropna().dt.year.astype(int).value_counts().sort_index()
        _columns(fig.add_axes([left, 0.08, 0.38, 0.17]), per_year, "Items added per year")
        total = fig.add_axes([0.56, 0.08, 0.38, 0.17])
        _tidy(total, "Running total of these items")
        total.plot(per_year.index, per_year.cumsum(), color=BLUE, marker="o", markersize=3)
        total.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        total.ticklabel_format(axis="x", useOffset=False, style="plain")
        total.set_ylim(bottom=0)
        total.yaxis.grid(True, color="#e6e6e6")

    today = datetime.date.today()
    fig.text(left, 0.025, f"IntelArchive · {link or 'intelligence.streamlit.app'} · "
                          f"Downloaded {today.day} {today.strftime('%B %Y')}", fontsize=8, color=GREY)
    out = io.BytesIO()
    with PdfPages(out) as pdf:
        pdf.savefig(fig)
    return out.getvalue()


def file_name(title):
    slug = re.sub(r"[^a-z0-9]+", "-", str(title).lower()).strip("-")[:60] or "dashboard"
    return f"intelarchive-{slug}-{datetime.date.today():%Y-%m-%d}.pdf"
