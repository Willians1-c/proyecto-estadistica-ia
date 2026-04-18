import streamlit as st
import pandas as pd
import numpy as np

st.title("Asistente Estadístico con IA")

archivo = st.file_uploader("Carga tu CSV", type=["csv"])

if archivo:
    df = pd.read_csv(archivo)
    st.write("Vista previa de los datos:", df.head())
    
    variable = st.selectbox("Selecciona la variable a analizar", df.columns)
    
    # Cálculos básicos sin gráficas ni IA
    media_muestral = df[variable].mean()
    n = len(df[variable])
    sigma = df[variable].std()
    
    st.write("### Estadísticas Descriptivas Básicas")
    st.write(f"**Media Muestral:** {media_muestral:.2f}")
    st.write(f"**Tamaño de muestra (n):** {n}")
    st.write(f"**Desviación Estándar:** {sigma:.2f}")
    
    st.info("Próximamente: Integración con IA, gráficas de distribución y Prueba Z...")