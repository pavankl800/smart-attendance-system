import streamlit as st

st.set_page_config(
    page_title="Camera Test",
    page_icon="📷"
)

st.title("📷 Webcam Test")

st.write("Test your laptop camera below.")

image = st.camera_input("Take Picture")

if image:
    st.image(image, caption="Captured Image")
    st.success("Webcam is working correctly!")
