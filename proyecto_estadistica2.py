
import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from groq import Groq
 
plt.style.use("dark_background")
 
# ─── API KEY HARDCODEADA (solo tú la ves en el código) ─────────────
GROQ_API_KEY = "tuapikey"
 
# ─── FONDO Y ESTILOS ───────────────────────────────────────────────
imagen_url = "https://wallpapers.com/images/featured/leyenda-de-zelda-f0mt03d4u4ekgvnd.jpg"
 
st.markdown(f"""
    <style>
    .stApp {{
        background-image: url("{imagen_url}");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }}
    .block-container {{
        background-color: rgba(0, 0, 0, 0.80);
        padding-top: 2rem;
        padding-bottom: 2rem;
        padding-left: 3rem;
        padding-right: 3rem;
        border-radius: 15px;
    }}
    </style>
""", unsafe_allow_html=True)
 
# ─── TÍTULO ────────────────────────────────────────────────────────
st.title("Asistente Estadístico con IA")
st.markdown("---")
 
# ─── SIDEBAR: CONFIGURACIÓN GENERAL ────────────────────────────────
st.sidebar.header(" Configuración")
alpha = st.sidebar.slider("Nivel de significancia (α)", 0.01, 0.10, 0.05, step=0.01)
 
# ─── SESSION STATE: inicializar variables que deben persistir ───────
if "df" not in st.session_state:
    st.session_state.df = None
if "datos_generados" not in st.session_state:
    st.session_state.datos_generados = False
 
# ─── CARGA DE DATOS ────────────────────────────────────────────────
st.header("Carga de Datos")
 
modo = st.radio(
    "¿Cómo quieres obtener los datos?",
    ["Subir CSV", "Generar datos sintéticos"],
    key="modo_datos"
)
 
if modo == "Subir CSV":
    archivo = st.file_uploader("Carga tu CSV", type=["csv"])
    if archivo:
        st.session_state.df = pd.read_csv(archivo)
        st.session_state.datos_generados = False
    if st.session_state.df is not None and not st.session_state.datos_generados:
        st.write("Vista previa:", st.session_state.df.head())
 
else:  # Generación sintética
    st.subheader(" Generador de datos sintéticos")
    col_s1, col_s2, col_s3 = st.columns(3)
    with col_s1:
        n_sint = st.number_input("Tamaño de muestra (n)", min_value=30, max_value=5000, value=100, step=10)
    with col_s2:
        mu_sint = st.number_input("Media poblacional (μ)", value=50.0)
    with col_s3:
        sigma_sint = st.number_input("Desv. estándar poblacional (σ)", min_value=0.1, value=10.0)
 
    if st.button(" Generar datos"):
        datos_sint = np.random.normal(loc=mu_sint, scale=sigma_sint, size=int(n_sint))
        st.session_state.df = pd.DataFrame({"variable_sintetica": datos_sint})
        st.session_state.datos_generados = True
        st.success(f" Generados {int(n_sint)} datos con μ={mu_sint}, σ={sigma_sint}")
 
    if st.session_state.df is not None and st.session_state.datos_generados:
        st.write("Vista previa:", st.session_state.df.head())
 
# ─── ANÁLISIS (solo si hay datos en session_state) ──────────────────
df = st.session_state.df
 
if df is not None:
    st.markdown("---")
 
    variable = st.selectbox(
        " Selecciona la variable a analizar",
        df.select_dtypes(include=np.number).columns
    )
    datos = df[variable].dropna()
 
    n = len(datos)
    if n < 30:
        st.error(f" La muestra tiene solo n={n}. La prueba Z requiere n ≥ 30.")
        st.stop()
 
    # ─── ESTADÍSTICAS DESCRIPTIVAS ─────────────────────────────────
    st.header(" Estadísticas Descriptivas")
    media    = datos.mean()
    mediana  = datos.median()
    desv     = datos.std()
    skewness = datos.skew()
    curtosis = datos.kurt()
 
    col_d1, col_d2, col_d3, col_d4, col_d5 = st.columns(5)
    col_d1.metric("Media",     f"{media:.4f}")
    col_d2.metric("Mediana",   f"{mediana:.4f}")
    col_d3.metric("Desv. Std", f"{desv:.4f}")
    col_d4.metric("Sesgo",     f"{skewness:.4f}")
    col_d5.metric("Curtosis",  f"{curtosis:.4f}")
 
    # ─── VISUALIZACIONES ───────────────────────────────────────────
    st.header(" Visualización de la Distribución")
    col1, col2 = st.columns(2)
 
    with col1:
        st.write("### Histograma + KDE")
        fig, ax = plt.subplots()
        sns.histplot(datos, kde=True, ax=ax, color="skyblue")
        ax.set_xlabel(variable)
        st.pyplot(fig, transparent=True)
 
    with col2:
        st.write("### Boxplot (Outliers)")
        fig, ax = plt.subplots()
        sns.boxplot(y=datos, ax=ax, color="salmon")
        st.pyplot(fig, transparent=True)
 
    # ─── DIAGNÓSTICO AUTOMÁTICO ─────────────────────────────────────
    st.subheader(" Diagnóstico automático de la distribución")
 
    muestra_sw = datos[:5000] if n > 5000 else datos
    stat_sw, p_sw = stats.shapiro(muestra_sw)
 
    if p_sw > alpha:
        st.success(f" **¿Normal?** Sí — Shapiro-Wilk p={p_sw:.4f} > α={alpha}. No se rechaza normalidad.")
    else:
        st.warning(f"**¿Normal?** No — Shapiro-Wilk p={p_sw:.4f} ≤ α={alpha}. Revisar supuestos.")
 
    if abs(skewness) < 0.5:
        st.info(f" **Sesgo:** Simétrica (sesgo={skewness:.4f}). Sin sesgo significativo.")
    elif skewness > 0:
        st.warning(f" **Sesgo:** Positivo (sesgo={skewness:.4f}). Cola hacia la derecha.")
    else:
        st.warning(f" **Sesgo:** Negativo (sesgo={skewness:.4f}). Cola hacia la izquierda.")
 
    Q1  = datos.quantile(0.25)
    Q3  = datos.quantile(0.75)
    IQR = Q3 - Q1
    outliers = datos[(datos < Q1 - 1.5 * IQR) | (datos > Q3 + 1.5 * IQR)]
    if len(outliers) > 0:
        st.warning(f" **Outliers:** {len(outliers)} valores atípicos ({len(outliers)/n*100:.1f}% de los datos).")
    else:
        st.success(" **Outliers:** No se detectaron valores atípicos.")
 
    st.markdown("---")
 
    # ─── PRUEBA Z ──────────────────────────────────────────────────
    st.header("Prueba de Hipótesis (Prueba Z)")
    st.info("ℹ La prueba Z asume **varianza poblacional conocida** y **n ≥ 30**.")
 
    col_z1, col_z2 = st.columns(2)
    with col_z1:
        mu_hipotetica = st.number_input("Media hipotética H₀ (μ₀)", value=0.0, key="mu_h0")
        sigma_pob = st.number_input(
            "Desviación estándar poblacional (σ)",
            min_value=0.001,
            value=float(round(desv, 4)),
            key="sigma_pob",
            help="Ingresa la σ poblacional conocida. Por defecto se usa la muestral como aproximación."
        )
    with col_z2:
        tipo_prueba = st.selectbox(
            "Tipo de hipótesis alternativa (H₁)",
            ["Bilateral", "Cola Derecha", "Cola Izquierda"],
            key="tipo_prueba"
        )
 
    # H0 y H1 explícitas
    st.subheader(" Hipótesis planteadas")
    if tipo_prueba == "Bilateral":
        st.latex(r"H_0: \mu = "    + str(mu_hipotetica))
        st.latex(r"H_1: \mu \neq " + str(mu_hipotetica))
    elif tipo_prueba == "Cola Derecha":
        st.latex(r"H_0: \mu \leq " + str(mu_hipotetica))
        st.latex(r"H_1: \mu > "    + str(mu_hipotetica))
    else:
        st.latex(r"H_0: \mu \geq " + str(mu_hipotetica))
        st.latex(r"H_1: \mu < "    + str(mu_hipotetica))
 
    # Cálculo del estadístico Z
    media_muestral = datos.mean()
    error_estandar = sigma_pob / np.sqrt(n)
    z_stat = (media_muestral - mu_hipotetica) / error_estandar
 
    if tipo_prueba == "Bilateral":
        p_val     = stats.norm.sf(abs(z_stat)) * 2
        z_critico = stats.norm.ppf(1 - alpha / 2)
    elif tipo_prueba == "Cola Derecha":
        p_val     = stats.norm.sf(z_stat)
        z_critico = stats.norm.ppf(1 - alpha)
    else:
        p_val     = stats.norm.cdf(z_stat)
        z_critico = stats.norm.ppf(alpha)
 
    # Resultados
    st.subheader("Resultados")
    col_r1, col_r2, col_r3 = st.columns(3)
    col_r1.metric("Z calculado", f"{z_stat:.4f}")
    col_r2.metric("p-value",     f"{p_val:.4f}")
    if tipo_prueba == "Bilateral":
        col_r3.metric("Región crítica", f"|Z| > {z_critico:.4f}")
    elif tipo_prueba == "Cola Derecha":
        col_r3.metric("Región crítica", f"Z > {z_critico:.4f}")
    else:
        col_r3.metric("Región crítica", f"Z < {z_critico:.4f}")
 
    rechazar_h0 = p_val < alpha
    if rechazar_h0:
        st.error(f" **Decisión:** p-value ({p_val:.4f}) < α ({alpha}) → **SE RECHAZA H₀**")
        decision_texto = "Se rechaza H0"
    else:
        st.success(f" **Decisión:** p-value ({p_val:.4f}) ≥ α ({alpha}) → **NO SE RECHAZA H₀**")
        decision_texto = "No se rechaza H0"
 
    # ─── GRÁFICA CAMPANA DE GAUSS ──────────────────────────────────
    st.subheader(" Distribución Normal con Zona de Rechazo")
    x      = np.linspace(-4, 4, 1000)
    y_norm = stats.norm.pdf(x, 0, 1)
    fig_z, ax_z = plt.subplots(figsize=(10, 5))
    ax_z.plot(x, y_norm, color="white", linewidth=2, label="Normal Estándar")
 
    if tipo_prueba == "Bilateral":
        ax_z.fill_between(x, y_norm, where=(x >  z_critico), color="red",   alpha=0.4,  label=f"Zona de rechazo (α/2={alpha/2})")
        ax_z.fill_between(x, y_norm, where=(x < -z_critico), color="red",   alpha=0.4)
        ax_z.fill_between(x, y_norm, where=((x >= -z_critico) & (x <= z_critico)), color="green", alpha=0.15, label="Zona de no rechazo")
        ax_z.axvline( z_critico, color="orange", linestyle=":", linewidth=1.5, label=f"Zc=±{z_critico:.2f}")
        ax_z.axvline(-z_critico, color="orange", linestyle=":", linewidth=1.5)
    elif tipo_prueba == "Cola Derecha":
        ax_z.fill_between(x, y_norm, where=(x >  z_critico), color="red",   alpha=0.4,  label=f"Zona de rechazo (α={alpha})")
        ax_z.fill_between(x, y_norm, where=(x <= z_critico), color="green", alpha=0.15, label="Zona de no rechazo")
        ax_z.axvline(z_critico, color="orange", linestyle=":", linewidth=1.5, label=f"Zc={z_critico:.2f}")
    else:
        ax_z.fill_between(x, y_norm, where=(x <  z_critico), color="red",   alpha=0.4,  label=f"Zona de rechazo (α={alpha})")
        ax_z.fill_between(x, y_norm, where=(x >= z_critico), color="green", alpha=0.15, label="Zona de no rechazo")
        ax_z.axvline(z_critico, color="orange", linestyle=":", linewidth=1.5, label=f"Zc={z_critico:.2f}")
 
    color_z = "red" if rechazar_h0 else "lime"
    ax_z.axvline(z_stat, color=color_z, linestyle="--", linewidth=2.5, label=f"Z calculado={z_stat:.2f}")
    ax_z.set_xlabel("Z", color="white")
    ax_z.set_ylabel("Densidad", color="white")
    ax_z.set_title("Prueba Z — Distribución Normal Estándar", color="white")
    ax_z.legend(facecolor="#111111", labelcolor="white")
    st.pyplot(fig_z, transparent=True)
 
    st.markdown("---")
 
    # ─── MÓDULO DE IA ──────────────────────────────────────────────
    st.header(" Consulta a la IA (Groq / LLaMA 3)")
 
    if st.button(" Consultar a la IA"):
        prompt = (
            f"Se realizó una prueba Z ({tipo_prueba}) con los siguientes parámetros:\n"
            f"- Media muestral: {media_muestral:.4f}\n"
            f"- Media hipotética (H0): {mu_hipotetica}\n"
            f"- Desviación estándar poblacional (σ): {sigma_pob:.4f}\n"
            f"- Tamaño de muestra (n): {n}\n"
            f"- Nivel de significancia (α): {alpha}\n"
            f"- Estadístico Z calculado: {z_stat:.4f}\n"
            f"- p-value: {p_val:.4f}\n"
            f"- Sesgo de la muestra: {skewness:.4f}\n"
            f"- Normalidad (Shapiro-Wilk p-value): {p_sw:.4f}\n"
            f"- Decisión: {decision_texto}\n\n"
            f"¿Se rechaza H0? Explica la decisión estadística, si los supuestos de la prueba Z son razonables "
            f"(normalidad, varianza conocida, n≥30), y qué se puede inferir de los resultados."
        )
 
        try:
            client = Groq(api_key=GROQ_API_KEY)
            chat_completion = client.chat.completions.create(
                messages=[
                    {
                        "role": "system",
                        "content": "Eres un experto en estadística inferencial. Responde de forma clara, estructurada y en español."
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                model="llama-3.3-70b-versatile",
            )
            respuesta_ia = chat_completion.choices[0].message.content
            st.info("**Interpretación de la IA:**\n\n" + respuesta_ia)
 
            st.subheader("Comparación: Decisión automática vs IA")
            col_c1, col_c2 = st.columns(2)
            with col_c1:
                st.markdown("**Decisión de la app:**")
                if rechazar_h0:
                    st.error(f"{decision_texto}")
                else:
                    st.success(f" {decision_texto}")
            with col_c2:
                st.markdown("**Respuesta de la IA:** (ver arriba)")
                st.info("Compara la explicación de la IA con la decisión automática de la app.")
 
        except Exception as e:
            st.error(f"Error al conectar con Groq: {e}")