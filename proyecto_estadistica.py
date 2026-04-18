import streamlit as st
import pandas as pd

st.title("Cargar archivo CSV")

archivo = st.file_uploader("Selecciona un archivo CSV", type=["csv"])

if archivo is not None:
    df = pd.read_csv(archivo)
    st.write("Vista previa del archivo:")
    st.dataframe(df)
