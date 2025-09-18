import streamlit as st
from transformers import pipeline
from dotenv import load_dotenv
import os

# Load environment variables from .env
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")

# Load Hugging Face pipeline
@st.cache_resource
def load_model():
    return pipeline(
        "text-generation",
        model="ibm-granite/granite-3.3-2b-instruct",
        token=HF_TOKEN
    )

chatbot = load_model()

# Streamlit UI
st.set_page_config(page_title="Granite Chatbot", page_icon="🤖")
st.title("💬 Granite Chatbot")

# Chat input/output
if "messages" not in st.session_state:
    st.session_state["messages"] = []

for msg in st.session_state["messages"]:
    st.chat_message(msg["role"]).markdown(msg["content"])

if prompt := st.chat_input("Ask me anything..."):
    st.session_state["messages"].append({"role": "user", "content": prompt})
    st.chat_message("user").markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = chatbot(
                prompt,
                max_new_tokens=200,
                do_sample=True,
                temperature=0.7
            )[0]["generated_text"]

            # Remove prompt echo
            answer = response[len(prompt):].strip()
            st.markdown(answer)
            st.session_state["messages"].append({"role": "assistant", "content": answer})
