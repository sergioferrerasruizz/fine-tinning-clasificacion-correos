from __future__ import annotations

import requests
import streamlit as st


st.set_page_config(page_title="Clasificación de Spam", page_icon="📩", layout="centered")

st.title("Clasificador de correos: Spam vs Ham")
st.write(
    "Escribe el texto del correo y pulsa el botón para enviar la petición al backend (FastAPI)."
)

api_url = st.text_input("URL del backend FastAPI", value="http://127.0.0.1:8000")

text = st.text_area(
    "Texto del correo",
    height=220,
    placeholder="Pega aquí el contenido del correo...",
)

col1, col2 = st.columns([1, 1])

with col1:
    detect = st.button("Detectar spam / ham", type="primary")

with col2:
    st.button("Limpiar", on_click=lambda: st.session_state.update({"_clear": True}))

if st.session_state.get("_clear"):
    st.session_state["_clear"] = False
    st.rerun()


def call_api(email_text: str) -> dict:
    resp = requests.post(
        f"{api_url.rstrip('/')}/predict",
        json={"text": email_text},
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()


if detect:
    if not text.strip():
        st.warning("Introduce algún texto antes de detectar.")
    else:
        try:
            with st.spinner("Consultando el modelo..."):
                result = call_api(text)

            label = result.get("label")
            probs = result.get("probabilities", {})

            if label == "spam":
                st.error("Resultado: SPAM")
            else:
                st.success("Resultado: HAM (no spam)")

            st.subheader("Probabilidades")
            st.write(
                {
                    "ham": float(probs.get("ham", 0.0)),
                    "spam": float(probs.get("spam", 0.0)),
                }
            )

        except requests.exceptions.ConnectionError:
            st.error(
                "No se pudo conectar con el backend. Asegúrate de que FastAPI está ejecutándose."
            )
        except requests.exceptions.HTTPError as e:
            st.error(f"Error HTTP: {e}")
            try:
                st.json(e.response.json())
            except Exception:
                st.write(e.response.text if e.response is not None else "")
        except Exception as e:
            st.error(f"Error inesperado: {e}")
