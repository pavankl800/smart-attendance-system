import streamlit as st

st.set_page_config(
    page_title="Camera Test",
    page_icon="📷"
)

st.title("📷 Webcam Test")

st.write("Test your laptop camera below.")

image = st.camera_input("Take a picture")

if image is not None:

    st.success("Photo captured successfully!")

    st.image(
        image,
        caption="Captured Student Photo",
        use_container_width=True
    )