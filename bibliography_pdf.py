"""PDF of the references shown in a Bibliography view.

The references are the formatted ones from zotero_citation_format.csv (small pieces of
HTML), so italics and links are kept. Drawn with fpdf2, using the DejaVu fonts that
come with matplotlib, so accented and non-Latin names print properly.
"""
import datetime
import re
from html.parser import HTMLParser
from pathlib import Path

import matplotlib
from fpdf import FPDF

LOGO = Path(__file__).parent / "images/01_logo/IntelArchive_Digital_Logo_Colour-Positive.png"
FONTS = Path(matplotlib.get_data_path()) / "fonts/ttf"
SITE = "https://intelligence.streamlit.app"
GREY = (102, 102, 102)
LINK = (20, 90, 160)
MARGIN, INDENT, LINE = 20, 8, 5.2                 # millimetres
MOST = 2000                                       # references in one PDF
URL = re.compile(r"(https?://[^\s<>]+?)(?=[.,;)\]]*(?:\s|$))")


class _Entry(HTMLParser):
    """One reference as [text, style] pieces."""

    def __init__(self):
        super().__init__()                        # turns &#x201C; etc. into characters
        self.pieces, self.style = [], []

    def handle_starttag(self, tag, attrs):
        if tag in ("i", "em"):
            self.style.append("I")
        elif tag in ("b", "strong"):
            self.style.append("B")

    def handle_endtag(self, tag):
        if tag in ("i", "em", "b", "strong") and self.style:
            self.style.pop()

    def handle_data(self, data):
        data = re.sub(r"\s+", " ", data)
        if data:
            self.pieces.append([data, "".join(sorted(set(self.style)))])


def pieces_of(html_text):
    parser = _Entry()
    parser.feed(re.sub(r"<\?xml[^>]*\?>", "", html_text))
    parser.close()
    pieces = parser.pieces
    while pieces and not pieces[0][0].strip():
        pieces.pop(0)
    while pieces and not pieces[-1][0].strip():
        pieces.pop()
    if pieces:
        pieces[0][0] = pieces[0][0].lstrip()
        pieces[-1][0] = pieces[-1][0].rstrip()
    return pieces


def words_of(pieces):
    """[space_before, [(text, style, link)]]: the places where a line may break.
    A word can change style half way; long addresses may break after / - and so on."""
    words, space = [], False
    for text, style in pieces:
        for i, part in enumerate(URL.split(text)):          # odd parts are addresses
            link = part if i % 2 else ""
            for chunk in re.split(r"(\s+)", part):
                if not chunk:
                    continue
                if chunk.isspace():
                    space = True
                    continue
                bits = re.findall(r"[^/\-_.?&=]*[/\-_.?&=]+|[^/\-_.?&=]+", chunk) if link else [chunk]
                for n, bit in enumerate(bits):
                    if words and not space and n == 0:
                        words[-1][1].append((bit, style, link))     # same word, new style
                    else:
                        words.append([space, [(bit, style, link)]])
                    space = False
    return words


def write_entry(pdf, pieces):
    """Lay out one reference with a hanging indent, breaking only between words."""
    right, x, start = pdf.w - MARGIN, MARGIN, MARGIN
    line = []                                   # [text, style, link] waiting to be drawn

    def draw():
        pdf.set_x(start)
        for text, style, link in line:
            w = width(text, style)
            pdf.set_text_color(*(LINK if link else (0, 0, 0)))
            pdf.cell(w, LINE, text, link=link)
        line.clear()

    def new_line():
        nonlocal x, start
        draw()
        x = start = MARGIN + INDENT
        pdf.set_y(pdf.get_y() + LINE)
        if pdf.get_y() + LINE > pdf.page_break_trigger:
            pdf.add_page()

    def width(text, style):
        pdf.set_font("serif", style, 10)
        return pdf.get_string_width(text)

    def put(text, style, link):
        nonlocal x
        x += width(text, style)
        if line and line[-1][1:] == [style, link]:
            line[-1][0] += text
        else:
            line.append([text, style, link])

    for space, parts in words_of(pieces):
        gap = width(" ", "") if space and x > MARGIN else 0
        total = sum(width(t, s) for t, s, _ in parts)
        if x + gap + total > right and x > MARGIN + INDENT:
            new_line()
            gap = 0
        if gap:
            previous = line[-1] if line and not line[-1][2] else ["", "", ""]
            put(" ", previous[1], "")
        for text, style, link in parts:
            while x + width(text, style) > right and len(text) > 1:      # longer than a line
                cut = len(text) - 1
                while cut > 1 and x + width(text[:cut], style) > right:
                    cut -= 1
                put(text[:cut], style, link)
                text = text[cut:]
                new_line()
            put(text, style, link)
    draw()
    pdf.set_y(pdf.get_y() + LINE + 2.4)


class _Document(FPDF):
    def footer(self):
        self.set_y(-14)
        self.set_font("serif", "", 8)
        self.set_text_color(*GREY)
        self.cell(0, 5, f"IntelArchive · {SITE} · page {self.page_no()} of {{nb}}", align="C", link=SITE)


def file_name(title):
    slug = re.sub(r"[^\w]+", "-", title).strip("-").lower()[:60]
    return f"intelarchive-{slug or 'bibliography'}-{datetime.date.today().isoformat()}.pdf"


def build_pdf(references, title):
    """The PDF as bytes. references: the HTML of each entry, in the order to print."""
    entries, missing = [], 0
    for ref in references:
        pieces = pieces_of(ref) if isinstance(ref, str) else []
        if pieces:
            entries.append(pieces)
        else:
            missing += 1

    more = max(len(entries) - MOST, 0)
    entries = entries[:MOST]

    pdf = _Document(format="A4")
    for style, suffix in (("", ""), ("I", "-Italic"), ("B", "-Bold"), ("BI", "-BoldItalic")):
        pdf.add_font("serif", style, str(FONTS / f"DejaVuSerif{suffix}.ttf"))
    pdf.add_font("fallback", "", str(FONTS / "DejaVuSans.ttf"))     # e.g. Arabic letters
    pdf.set_fallback_fonts(["fallback"], exact_match=False)
    pdf.set_margins(MARGIN, MARGIN, MARGIN)
    pdf.c_margin = 0
    pdf.set_auto_page_break(True, margin=18)
    pdf.set_title(title)
    pdf.add_page()

    if LOGO.exists():
        pdf.image(str(LOGO), x=pdf.w - MARGIN - 34, y=12, w=34, link=SITE)
    pdf.set_font("serif", "B", 15)
    pdf.multi_cell(pdf.epw - 40, 7, title, align="L", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("serif", "", 9)
    pdf.set_text_color(*GREY)
    today = f"{datetime.date.today():%d %B %Y}".lstrip("0")
    note = f"{len(entries):,} reference{'' if len(entries) == 1 else 's'} · downloaded on {today}"
    if missing:
        note += f"\n{missing:,} item(s) left out: no formatted reference yet."
    pdf.multi_cell(pdf.epw - 40, 5, note, align="L", new_x="LMARGIN", new_y="NEXT")
    if more:
        pdf.multi_cell(pdf.epw - 40, 5, f"Only the first {MOST:,} are included ({more:,} more). "
                       "Narrow the search to get the rest.", align="L", new_x="LMARGIN", new_y="NEXT")
    pdf.set_y(max(pdf.get_y() + 6, 36))

    for pieces in entries:
        if pdf.get_y() + 3 * LINE > pdf.page_break_trigger:     # do not split off one line
            pdf.add_page()
        write_entry(pdf, pieces)
    return bytes(pdf.output())


def pdf_button(df, title, key):
    """A download button for the references in df. The PDF is only made when clicked."""
    import streamlit as st

    if df.empty or "bibliography" not in df:
        return
    references = df["bibliography"].tolist()
    if len(references) > MOST:
        st.caption(f"The PDF holds the first {MOST:,} of {len(references):,} references.")
    st.download_button("Download bibliography (PDF)", data=lambda: build_pdf(references, title),
                       file_name=file_name(title), mime="application/pdf", key=key,
                       on_click="ignore", icon=":material/picture_as_pdf:")
