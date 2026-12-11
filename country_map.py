"""World map with each country shaded by a count (a choropleth), shared by the home page
and Global intelligence.

The colour scale is logarithmic, so countries with a handful of items and those with
hundreds both stand out. Hovering shows the exact count.
"""
import numpy as np
import plotly.express as px
import pycountry
import streamlit as st

# Names the standard country list spells differently
MANUAL_ISO3 = {"Russia": "RUS", "Turkey": "TUR", "UK": "GBR"}
COLOURS = ["#fdd0a2", "#fd8d3c", "#d94801", "#7f2704"]   # palest is still clearly orange


@st.cache_data(show_spinner=False)
def country_iso3(name):
    """Three-letter country code, from exact names only (no guessing: an automatic
    closest match would turn Kosovo into Serbia). None if there's no present-day country."""
    if name in MANUAL_ISO3:
        return MANUAL_ISO3[name]
    try:
        return pycountry.countries.lookup(name).alpha_3
    except LookupError:
        return None


def render_country_map(counts, count_col, unit, key, on_click=None, height=430):
    """counts: a table with a 'Country' column and a count column (count_col).
    unit: the word shown on hover and in the scale, e.g. "items" or "mentions".
    on_click: optional function to run when a country is clicked; it can read the clicked
    country from st.session_state[key]. Returns the countries that couldn't be placed."""
    data = counts[["Country", count_col] + (["ISO3"] if "ISO3" in counts.columns else [])].copy()
    data = data[data[count_col] > 0]
    looked_up = [country_iso3(c) for c in data["Country"]]
    # use the code supplied with the data (countries.csv has one); otherwise look the name up
    data["ISO3"] = data["ISO3"].where(data["ISO3"].notna(), looked_up) if "ISO3" in data.columns else looked_up
    data = data[data["ISO3"] != "ATA"]          # Antarctica: kept in tables, not drawn on the map
    on_map = data.dropna(subset=["ISO3"]).copy()
    not_on_map = data[data["ISO3"].isna()]
    if on_map.empty:
        st.info("No countries to show on the map.")
        return not_on_map
    on_map["log_count"] = np.log10(on_map[count_col])

    fig = px.choropleth(on_map, locations="ISO3", color="log_count", hover_name="Country",
                        custom_data=["Country", count_col], color_continuous_scale=COLOURS,
                        projection="natural earth")
    fig.update_traces(hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]} " + unit + "<extra></extra>",
                      marker_line_color="white", marker_line_width=0.5)
    ticks = [t for t in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000) if t <= max(on_map[count_col].max(), 1)]
    fig.update_geos(showframe=False, showcoastlines=False, showcountries=True, countrycolor="white",
                    showland=True, landcolor="#e5e5e5", showocean=False, showlakes=False,
                    bgcolor="rgba(0,0,0,0)",
                    # Fixed, Europe-centred frame from just above Antarctica to the Arctic. (Zooming to the
                    # countries shown centres the map on the Pacific when the US and Russia are both shaded.)
                    projection_rotation=dict(lon=10), lataxis_range=[-57, 84], lonaxis_range=[-170, 190])
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=0, b=0), dragmode=False,
                      paper_bgcolor="rgba(0,0,0,0)",
                      coloraxis_colorbar=dict(title=unit.capitalize(), tickvals=np.log10(ticks),
                                              ticktext=[str(t) for t in ticks], thickness=12, len=0.6))
    if on_click:
        st.plotly_chart(fig, width="stretch", key=key, on_select=on_click, selection_mode="points",
                        config={"displayModeBar": False})
    else:
        st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False})
    return not_on_map


def clicked_country(key):
    """The country clicked on the map with this key, or None."""
    points = st.session_state.get(key, {}).get("selection", {}).get("points", [])
    if points and points[0].get("customdata"):
        return points[0]["customdata"][0]
    return None
