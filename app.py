"""Minimal Streamlit UI for Harbourview University RAG from Scratch."""

from __future__ import annotations

import streamlit as st

import rag

st.set_page_config(page_title="Harbourview RAG", page_icon="📚", layout="centered")


@st.cache_resource(show_spinner="Loading embedding model and document index...")
def load_resources():
    model = rag.load_embedding_model()
    records, vectors = rag.load_index(model)
    return model, records, vectors


st.title("Harbourview University Document Q&A")
st.caption("RAG from scratch with exact source/page citations and refusal support.")

model, records, vectors = load_resources()
doc_count = len({r["source"] for r in records})

with st.sidebar:
    st.subheader("Settings")
    retriever = st.selectbox(
        "Retriever",
        options=["dense", "hybrid", "bm25"],
        index=["dense", "hybrid", "bm25"].index(rag.DEFAULT_RETRIEVER)
        if rag.DEFAULT_RETRIEVER in {"dense", "hybrid", "bm25"}
        else 0,
    )
    top_k = st.slider("Top-k chunks", min_value=1, max_value=10, value=rag.TOP_K)
    st.divider()
    st.write(f"**Documents indexed:** {doc_count}")
    st.write(f"**Total chunks:** {len(records)}")
    st.write(f"**Model:** `{rag.LLM_MODEL}`")
    if st.button("Rebuild index"):
        st.cache_resource.clear()
        with st.spinner("Rebuilding index..."):
            rag.build_index(model)
        st.success("Index rebuilt!")
        st.rerun()

with st.form("qa_form"):
    question = st.text_input(
        "Ask a question about university policies or campus services",
        placeholder="e.g., What is the parking permit fee for student cars?",
    )
    submitted = st.form_submit_button("Ask", type="primary")

if submitted:
    if not question.strip():
        st.warning("Please enter a question first.")
    else:
        try:
            client = rag.create_llm_client()
            with st.spinner("Searching documents and generating grounded answer..."):
                result = rag.answer_question(
                    question,
                    records,
                    vectors,
                    model,
                    client,
                    top_k=top_k,
                    retriever=retriever,
                )

            st.subheader("Answer")
            if result["refused"]:
                st.warning(f"{result['answer']}  \n*Refusal reason: `{result['refusal_reason']}`*")
            else:
                st.success(result["answer"])

            st.subheader("Citations")
            if result["citations"]:
                for item in result["citations"]:
                    with st.expander(rag.format_citation(item), expanded=True):
                        st.write(item["text"])
            else:
                st.info("No supporting citations — the documents do not cover this question.")

            usage = result["usage"]
            if usage.get("available"):
                st.caption(
                    f"Retriever: `{result['retriever']}` | Top-k: `{result['top_k']}` | "
                    f"Tokens: `{usage['input_tokens']}` in / `{usage['output_tokens']}` out | "
                    f"Est. cost: `${usage['cost_usd']:.6f}`"
                )
        except Exception as exc:
            st.error(f"Error: {exc}")
