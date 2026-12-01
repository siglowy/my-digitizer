import io

import streamlit as st
from PIL import Image

st.title("Plot Digitizer")

up = st.file_uploader("Upload a plot", type=["png", "jpg", "jpeg", "gif", "tif", "tiff"])
if up is None:
    st.info("Upload an image to start.")
    st.stop()

img = Image.open(io.BytesIO(up.getvalue()))
st.write(img.mode, img.size)
st.image(img)
