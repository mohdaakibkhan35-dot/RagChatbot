
import streamlit as st
import uuid

from chatbot_backend_langgraph import (
    chatbot,
    ingest_pdf,
    retrieve_all_thread
)

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="AI LangGraph Chatbot",
    page_icon="🤖",
    layout="wide"
)

# ---------------- SESSION STATE ----------------

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "message_history" not in st.session_state:
    st.session_state.message_history = []

if "uploaded_file_name" not in st.session_state:
    st.session_state.uploaded_file_name = None

# ---------------- HELPER FUNCTIONS ----------------

def create_new_chat():
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.message_history = []
    st.session_state.uploaded_file_name = None


def load_chat(thread_id):
    st.session_state.thread_id = thread_id
    st.session_state.message_history = []

    config = {"configurable": {"thread_id": thread_id}}

    try:
        state = chatbot.get_state(config)

        if state.values:
            messages = state.values.get("messages", [])

            for message in messages:
                if message.type == "human":
                    st.session_state.message_history.append(
                        {"role": "user", "content": message.content}
                    )
                elif message.type == "ai" and message.content:
                    st.session_state.message_history.append(
                        {"role": "assistant", "content": message.content}
                    )

    except Exception as e:
        st.error(f"Chat load error: {e}")


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.title("🤖 AI Assistant")

    if st.button("➕ New Chat", use_container_width=True):
        create_new_chat()
        st.rerun()

    st.divider()

    st.subheader("📂 Upload PDF")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"]
    )

    if uploaded_file is not None:

        if st.button("Process PDF", use_container_width=True):

            with st.spinner("Processing PDF..."):

                try:
                    ingest_pdf(
                        uploaded_file.getvalue(),
                        st.session_state.thread_id,
                        uploaded_file.name
                    )

                    st.session_state.uploaded_file_name = uploaded_file.name

                    st.success("PDF processed successfully!")

                except Exception as e:
                    st.error(f"PDF processing failed: {e}")

    if st.session_state.uploaded_file_name:
        st.caption(
            f"Current PDF: {st.session_state.uploaded_file_name}"
        )

    st.divider()

    st.subheader("🕘 Chat History")

    try:
        all_threads = retrieve_all_thread()

        for thread_id in all_threads:

            label = (
                "Current Chat"
                if thread_id == st.session_state.thread_id
                else f"Chat {thread_id[:8]}"
            )

            if st.button(label, key=thread_id, use_container_width=True):
                load_chat(thread_id)
                st.rerun()

    except Exception as e:
        st.warning(f"History unavailable: {e}")


# ---------------- MAIN CHAT ----------------

st.title("💬 LangGraph AI Chatbot")

st.caption(
    "Ask questions, search the web, calculate values "
    "or chat with your uploaded PDF."
)

# Display previous messages

for message in st.session_state.message_history:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ---------------- USER INPUT ----------------

user_input = st.chat_input("Ask me anything...")

if user_input:

    # Display user message
    st.session_state.message_history.append(
        {"role": "user", "content": user_input}
    )

    with st.chat_message("user"):
        st.markdown(user_input)

    # Invoke LangGraph backend
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:
                config = {
                    "configurable": {
                        "thread_id": st.session_state.thread_id
                    }
                }

                response = chatbot.invoke(
                    {
                        "messages": [
                            {"role": "user", "content": user_input}
                        ]
                    },
                    config=config
                )

                answer = response["messages"][-1].content

                st.markdown(answer)

                st.session_state.message_history.append(
                    {
                        "role": "assistant",
                        "content": answer
                    }
                )

            except Exception as e:

                st.error(f"Error: {e}")
