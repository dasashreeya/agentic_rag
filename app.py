import streamlit as st
import os
from dotenv import load_dotenv
from supabase import create_client, Client

# Import the brain we just built!
from agent import app_graph

# Load environment variables
load_dotenv()

# --- Initialize Supabase ---
url: str = os.environ.get("SUPABASE_URL")
key: str = os.environ.get("SUPABASE_KEY")
supabase: Client = create_client(url, key)

st.set_page_config(page_title="Agentic RAG", layout="centered")

# --- UI Header ---
st.title("🤖 Enterprise Agentic RAG")
st.markdown("A self-correcting research agent with human-in-the-loop feedback.")

# --- Session State (The "Short-Term Memory" of the UI) ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_run" not in st.session_state:
    st.session_state.last_run = None # Stores the last Q&A pair for logging

# --- Display Chat History ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- Main Logic: Handling User Input ---
if prompt := st.chat_input("Ask a technical question..."):
    # 1. Display user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Run the Agent
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        with st.spinner("Thinking & Researching..."):
            # This triggers the LangGraph workflow we built in agent.py
            inputs = {"question": prompt}
            for output in app_graph.stream(inputs):
                for key, value in output.items():
                    # Optional: Print the node name to see the agent "thinking"
                    print(f"Finished running: {key}")
            
            # Extract the final answer from the state
            final_state = app_graph.invoke(inputs)
            full_response = final_state["answer"]
            
            message_placeholder.markdown(full_response)
    
    # 3. Save context for feedback
    st.session_state.messages.append({"role": "assistant", "content": full_response})
    st.session_state.last_run = {"prompt": prompt, "response": full_response}

# --- The Feedback Loop (The "Enterprise" Part) ---
if st.session_state.last_run:
    st.divider()
    col1, col2, col3 = st.columns([1, 1, 4])
    
    with col1:
        if st.button("👍 Good"):
            data = {
                "prompt": st.session_state.last_run["prompt"],
                "response": st.session_state.last_run["response"],
                "rating": True
            }
            supabase.table("feedback_logs").insert(data).execute()
            st.toast("Positive feedback logged! Model getting smarter...", icon="🧠")

    with col2:
        if st.button("👎 Bad"):
            data = {
                "prompt": st.session_state.last_run["prompt"],
                "response": st.session_state.last_run["response"],
                "rating": False
            }
            supabase.table("feedback_logs").insert(data).execute()
            st.toast("Negative feedback logged. Data saved for DPO.", icon="💾")