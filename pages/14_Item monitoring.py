import streamlit as st

import events_review
import zotero_add_page
from copyright import display_custom_license
from sidebar_content import set_page_config, sidebar_content

set_page_config()

# The logo that suits the light or dark theme
theme = "Negative" if st.context.theme.type == "dark" else "Positive"
with open(f"images/01_logo/IntelArchive_Digital_Logo_Colour-{theme}.svg", "r") as file:
    st.image(file.read(), width=200)

st.header("Item monitoring", anchor=False)

with st.sidebar:
    sidebar_content()

password_input = st.text_input("Enter the password to access admin dashboard:", type="password")

if not password_input:
    st.info("Enter the password")
elif password_input != st.secrets["item_monitoring_password"]:
    st.error("Wrong password")
else:
    publications, events = st.tabs(["Publications", "Events"])
    with publications:
        zotero_add_page.render()
    with events:
        events_review.render()

st.write("---")

display_custom_license()
