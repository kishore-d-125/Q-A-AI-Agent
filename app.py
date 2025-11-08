"""Streamlit UI for the LangGraph RAG agent."""

from __future__ import annotations

try:
    import streamlit as st  # type: ignore[import]
except ImportError as exc:  # pragma: no cover - dependency hint for static analysis
    raise ImportError(
        "Streamlit is required for the web UI. Install dependencies via `pip install -r requirements.txt`."
    ) from exc

from langchain_openai import ChatOpenAI

from rag_agent import AgentState, build_agent_graph, get_vector_store


@st.cache_resource(show_spinner=False)
def load_graph(refresh: bool = False):
    vector_store = get_vector_store(refresh=refresh)
    llm = ChatOpenAI(model="gpt-4o-mini")
    return build_agent_graph(vector_store, llm)


st.set_page_config(page_title="LangGraph RAG Agent", page_icon="🤖", layout="centered")
st.title("LangGraph RAG Agent Demo")

with st.sidebar:
    st.header("Settings")
    refresh_flag = st.checkbox("Rebuild vector store", value=False)
    st.caption(
        "Ensure the `OPENAI_API_KEY` environment variable is set before running this app."
    )

question = st.text_area("Ask a question", placeholder="What are the benefits of renewable energy?")

if st.button("Run Agent", type="primary"):
    if not question.strip():
        st.warning("Please enter a question before running the agent.")
    else:
        with st.spinner("Running agent workflow..."):
            graph = load_graph(refresh=refresh_flag)
            final_state: AgentState = graph.invoke({"question": question.strip()})

        st.subheader("Plan")
        st.write(final_state.get("plan", "n/a"))
        
        contexts = final_state.get("contexts", [])
        if contexts:
            with st.expander("Retrieved Contexts", expanded=False):
                for idx, ctx in enumerate(contexts, start=1):
                    st.write(f"**Context {idx}:**")
                    st.write(ctx[:300] + "..." if len(ctx) > 300 else ctx)
                    st.divider()

        st.subheader("Answer")
        st.write(final_state.get("answer", "n/a"))

        st.subheader("Reflection")
        reflection = final_state.get("reflection", "n/a")
        if "PASS" in reflection.upper():
            st.success(reflection)
        elif "REVISE" in reflection.upper():
            st.warning(reflection)
        else:
            st.write(reflection)

