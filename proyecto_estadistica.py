import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats
from google import genai
import matplotlib.pyplot as plt
import seaborn as sns
from groq import Groq

client = Groq(api_key="llave")
st.title("Asistente Estadístico con IA")

archivo = st.file_uploader("Carga tu CSV", type=["csv"])

if archivo:
    df = pd.read_csv(archivo)
    st.write("Vista previa de los datos:", df.head())
    
    variable = st.selectbox("Selecciona la variable a analizar", df.columns)
    
    col1, col2 = st.columns(2)

    with col1:
        st.write("### Histograma y KDE")
        fig, ax = plt.subplots()
        sns.histplot(df[variable], kde=True, ax=ax, color="skyblue")
        st.pyplot(fig)

    with col2:
        st.write("### Boxplot (Outliers)")
        fig, ax = plt.subplots()
        sns.boxplot(y=df[variable], ax=ax, color="salmon")
        st.pyplot(fig)

    # --- PRUEBA Z ---
    st.subheader("Configuración de Prueba Z")
    mu_hipotetica = st.number_input("Media Hipotética (H0)")
    alpha = st.sidebar.slider("Nivel de significancia (alpha)", 0.01, 0.10, 0.05)
    
    # Agregamos lo que te pide el documento (Tipo de prueba)
    tipo_prueba = st.selectbox("Tipo de hipótesis alternativa (H1)", ["Bilateral", "Cola Izquierda", "Cola Derecha"])

    media_muestral = df[variable].mean()
    n = len(df[variable])
    sigma = df[variable].std()
    
    # Cálculo del Estadístico Z
    z_stat = (media_muestral - mu_hipotetica) / (sigma / np.sqrt(n))
    
    # Ajuste del p-value y valores críticos según el tipo de prueba
    if tipo_prueba == "Bilateral":
        p_val = stats.norm.sf(abs(z_stat)) * 2 
        z_critico = stats.norm.ppf(1 - alpha/2)
    elif tipo_prueba == "Cola Derecha":
        p_val = stats.norm.sf(z_stat)
        z_critico = stats.norm.ppf(1 - alpha)
    else: # Cola Izquierda
        p_val = stats.norm.cdf(z_stat)
        z_critico = stats.norm.ppf(alpha)

    st.write(f"**Z Calculado:** {z_stat:.4f} | **p-value:** {p_val:.4f}")

    # Decisión Automática
    rechazar_h0 = p_val < alpha
    if rechazar_h0:
        st.error(f"Decisión: Como el p-value ({p_val:.4f}) < alfa ({alpha}), SE RECHAZA H0.")
        decision_texto = "Se rechaza H0"
    else:
        st.success(f"Decisión: Como el p-value ({p_val:.4f}) >= alfa ({alpha}), NO SE RECHAZA H0.")
        decision_texto = "No se rechaza H0"

    # --- GRÁFICA DE ZONAS DE RECHAZO ---
    st.write("### Campana de Gauss y Zona de Rechazo")
    x = np.linspace(-4, 4, 1000)
    y = stats.norm.pdf(x, 0, 1)
    fig_z, ax_z = plt.subplots()
    ax_z.plot(x, y, label='Normal Estándar')

    # Pintar zonas rojas según la prueba
    if tipo_prueba == "Bilateral":
        ax_z.fill_between(x, y, where=(x > z_critico), color='red', alpha=0.3, label='Zona de Rechazo')
        ax_z.fill_between(x, y, where=(x < -z_critico), color='red', alpha=0.3)
    elif tipo_prueba == "Cola Derecha":
        ax_z.fill_between(x, y, where=(x > z_critico), color='red', alpha=0.3, label='Zona de Rechazo')
    else: # Cola Izquierda
        ax_z.fill_between(x, y, where=(x < z_critico), color='red', alpha=0.3, label='Zona de Rechazo')

    # Línea verde de nuestro cálculo
    ax_z.axvline(z_stat, color='green', linestyle='--', linewidth=2, label=f'Z={z_stat:.2f}')
    ax_z.legend()
    st.pyplot(fig_z)

    # --- IA ---
    if st.button("Consultar a la IA (Groq)"):
        prompt = (f"Se realizó una prueba Z ({tipo_prueba}) con: media_muestral={media_muestral:.2f}, "
                  f"media_hipotetica={mu_hipotetica}, n={n}, alpha={alpha}. "
                  f"El Z calculado fue {z_stat:.2f} y el p-value {p_val:.4f}. Decisión: {decision_texto}. "
                  f"¿Se rechaza H0? Explica la decisión y si los supuestos son razonables.")
        
        try:
            # Usamos Llama 3, que es buenísimo y muy rápido
            chat_completion = client.chat.completions.create(
                messages=[
                    {
                        "role": "system",
                        "content": "Eres un experto en estadística. Responde de forma clara y directa."
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                model="llama-3.3-70b-versatile",
            )
            st.info("Interpretación de la IA:\n" + chat_completion.choices[0].message.content)
        except Exception as e:
            st.error(f"Error al conectar con la IA: {e}")