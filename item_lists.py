"""Long publication lists, shown 25 at a time with "Show more" / "Show all" buttons.

Shared by Global intelligence and the collection pages, so every list behaves the same way.
"""
import streamlit as st

from bibliography_pdf import pdf_button
from format_entry import format_entry

PAGE_SIZE = 25


def items_to_show(df, list_id):
    """First N rows of df. N grows with each "Show more" click and goes back to PAGE_SIZE
    whenever the list itself changes (another country, sort order, filter or search)."""
    key = f"shown_{list_id}"
    signature = hash(tuple(df['Zotero link'].astype(str)))
    if st.session_state.get(key + "_sig") != signature:
        st.session_state[key] = PAGE_SIZE
        st.session_state[key + "_sig"] = signature
    return df.head(st.session_state[key])


def show_more_buttons(total, list_id):
    key = f"shown_{list_id}"
    shown = min(st.session_state.get(key, PAGE_SIZE), total)
    if shown < total:
        st.caption(f"Showing {shown} of {total} items")
        b1, b2, _ = st.columns([1.4, 1.2, 3])
        b1.button(f"Show {min(PAGE_SIZE, total - shown)} more", key=key + "_more", icon=":material/expand_more:",
                  on_click=lambda: st.session_state.__setitem__(key, shown + PAGE_SIZE))
        b2.button(f"Show all {total}", key=key + "_all",
                  on_click=lambda: st.session_state.__setitem__(key, total))
    elif total > PAGE_SIZE:
        st.caption(f"Showing all {total} items")


def render_item_list(df, sort_by, show_abstracts, reviews_map, list_id):
    """Numbered list of items in the chosen order, 25 at a time."""
    if sort_by == 'Publication date :arrow_down:' or df['Citation'].sum() == 0:
        ordered, grouped = df, False
    elif sort_by == 'Publication type':
        ordered, grouped = df.sort_values(by=['Publication type'], ascending=True), True
    elif sort_by == 'Citation':
        ordered, grouped = df.sort_values(by=['Citation'], ascending=False), False
    else:
        ordered, grouped = df.sort_values(by=['Date added'], ascending=False), False
    visible = items_to_show(ordered, list_id)
    current_type, count_by_type, count = None, {}, 1
    for _, row in visible.iterrows():
        if grouped:
            if row['Publication type'] != current_type:
                current_type = row['Publication type']
                st.subheader(current_type)
                count_by_type[current_type] = 1
            number = count_by_type[current_type]
            count_by_type[current_type] += 1
        else:
            number = count
            count += 1
        st.write(f"{number}) {format_entry(row, reviews_map=reviews_map)}")
        if show_abstracts:
            st.caption(row['Abstract'])
    show_more_buttons(len(ordered), list_id)


def bibliography_title(list_id):
    """'collection_01 Intelligence history_bib' -> '01 Intelligence history'."""
    if list_id == 'all_countries_bib':
        return 'All countries'
    for start in ('collection_', 'country_'):
        if list_id.startswith(start):
            return list_id[len(start):].removesuffix('_bib')
    return 'Bibliography'


def render_bibliography(df, list_id):
    """Formatted references, 25 at a time. The PDF holds all of them."""
    pdf_button(df, bibliography_title(list_id), f'pdf_{list_id}')
    visible = items_to_show(df, list_id)
    st.markdown('<p><p>'.join(visible['bibliography'].fillna('').astype(str)), unsafe_allow_html=True)
    show_more_buttons(len(df), list_id)
