import logging
import os
import streamlit as st
from openai import APIStatusError, AuthenticationError, OpenAI, RateLimitError

# Modelo principal y modelos de reserva (se prueban en orden si el principal no está disponible).
# Cada uno es de un proveedor distinto, para que no se saturen todos a la vez.
# Se pueden cambiar con variables de entorno, sin tocar el código.
MODEL = os.getenv("OPENROUTER_MODEL", "google/gemma-4-31b-it:free")
FALLBACK_MODELS = os.getenv(
    "OPENROUTER_FALLBACK_MODELS", "z-ai/glm-5.3:free,nvidia/nemotron-3.5-lightning:free"
).split(",")

st.set_page_config(page_title="Chat with Gemma 4", page_icon="☁️")

st.title("☁️ Chat with Gemma 4")
st.write(
    "This app does not store your chats and the model used is open source. "
    "Messages are processed by OpenRouter and its providers, which may retain them: "
    "do not share personal or confidential information."
)

# Configuración de la API Key de OpenRouter de forma segura
api_key = os.getenv("OPENROUTER_API_KEY")

if not api_key:
    with st.sidebar:
        st.subheader("Configuración")
        api_key = st.text_input("Introduce tu API Key de OpenRouter:", type="password")
        st.markdown("[Obtener clave en OpenRouter](https://openrouter.ai/settings/keys)")

if not api_key:
    st.warning("Por favor, introduce tu API Key de OpenRouter en la barra lateral para continuar.")
    st.stop()

# Inicializar el cliente apuntando a OpenRouter (compatible con la API de OpenAI)
client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)

# Gestión del historial de chat
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("¿Qué quieres consultar?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            # Llamada al modelo a través de OpenRouter
            response_stream = client.chat.completions.create(
                model=MODEL,
                messages=st.session_state.messages,
                stream=True,
                extra_body={"models": [MODEL, *FALLBACK_MODELS]},
            )
            
            # Recoger y mostrar la respuesta en streaming
            used_model = {}

            def generate():
                for chunk in response_stream:
                    used_model["id"] = chunk.model
                    if chunk.choices and chunk.choices[0].delta.content:
                        yield chunk.choices[0].delta.content

            response = st.write_stream(generate())
            st.caption(f"Modelo: {used_model.get('id', MODEL)}")
            st.session_state.messages.append({"role": "assistant", "content": response})
            
        except AuthenticationError:
            st.error("La API Key de OpenRouter no es válida. Revísala e inténtalo de nuevo.")
        except RateLimitError as e:
            logging.warning("OpenRouter 429: %s", e.body)
            st.error("Se ha alcanzado el límite gratuito o el modelo está saturado. Espera un poco e inténtalo de nuevo.")
        except APIStatusError as e:
            st.error(f"OpenRouter ha devuelto un error ({e.status_code}): {e.message}")
        except Exception as e:
            st.error(f"Error connecting to the cloud: {e}")