"""LangGraph-based RAG agent with plan, retrieve, answer, and reflect nodes."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import List, NotRequired, TypedDict

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, StateGraph
from langchain_openai import ChatOpenAI


PERSIST_DIR = Path("storage/chroma")
DATA_DIR = Path("data")


class AgentState(TypedDict, total=False):
    question: str
    plan: str
    should_retrieve: bool
    contexts: List[str]
    answer: str
    reflection: str


def load_documents(data_dir: Path) -> List[Document]:
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    docs: List[Document] = []
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=80)

    for path in data_dir.glob("*.txt"):
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        chunks = splitter.create_documents(
            [text], metadatas=[{"source": path.name}]
        )
        docs.extend(chunks)

    if not docs:
        raise ValueError(
            f"No documents were loaded from {data_dir}. Add .txt files with knowledge base content."
        )

    return docs


def get_vector_store(refresh: bool = False) -> Chroma:
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    if refresh and PERSIST_DIR.exists():
        shutil.rmtree(PERSIST_DIR)

    if not PERSIST_DIR.exists():
        docs = load_documents(DATA_DIR)
        vector_store = Chroma.from_documents(
            documents=docs,
            embedding=embedding_model,
            persist_directory=str(PERSIST_DIR),
            collection_name="energy-knowledge",
        )
        vector_store.persist()
        return vector_store

    return Chroma(
        embedding_function=embedding_model,
        persist_directory=str(PERSIST_DIR),
        collection_name="energy-knowledge",
    )


def build_agent_graph(vector_store: Chroma, llm: ChatOpenAI):
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful energy advisor. Use the provided context to answer the question.\n"
                "If the context is insufficient, say you do not know.",
            ),
            (
                "human",
                "Question: {question}\n\nContext:\n{context}\n\nAnswer in 3-5 sentences.",
            ),
        ]
    )
    answer_chain = prompt | llm | StrOutputParser()

    reflect_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a quality assurance agent. Evaluate the assistant's answer for:\n"
                "1. Relevance: Does it directly address the question?\n"
                "2. Completeness: Are all aspects of the question covered?\n"
                "3. Grounding: Is the answer supported by the retrieved context?\n"
                "4. Clarity: Is the answer clear and well-structured?\n\n"
                "Respond with: 'PASS' if the answer meets all criteria, or 'REVISE: [reason]' if improvements are needed.",
            ),
            (
                "human",
                "Question: {question}\n\nRetrieved Context:\n{context}\n\nAnswer: {answer}\n\n"
                "Evaluate the answer. Respond with 'PASS' or 'REVISE: [reason]'.",
            ),
        ]
    )
    reflect_chain = reflect_prompt | llm | StrOutputParser()

    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    graph = StateGraph(AgentState)

    def plan_node(state: AgentState) -> AgentState:
        """Plan node: Uses LLM to interpret query and decide if retrieval is needed."""
        question = state["question"].strip()
        
        plan_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a planning agent. Analyze the user's question and determine if it requires "
                    "retrieving information from a knowledge base about renewable energy, climate policy, "
                    "or energy storage. Respond with 'YES' if retrieval is needed, or 'NO' if the question "
                    "can be answered with general knowledge or is too vague. Also provide a brief plan (1-2 sentences).",
                ),
                (
                    "human",
                    "Question: {question}\n\nRespond in this exact format:\nRETRIEVE: YES or NO\nPLAN: [your plan here]",
                ),
            ]
        )
        plan_chain = plan_prompt | llm | StrOutputParser()
        plan_response = plan_chain.invoke({"question": question})
        
        # Parse the response
        should_retrieve = "RETRIEVE: YES" in plan_response.upper()
        plan_text = plan_response.split("PLAN:", 1)[-1].strip() if "PLAN:" in plan_response else plan_response
        
        print(f"[PLAN] Decision: {'Retrieve from knowledge base' if should_retrieve else 'Answer without retrieval'}")
        print(f"[PLAN] Plan: {plan_text}")
        return {"plan": plan_text, "should_retrieve": should_retrieve}

    def retrieve_node(state: AgentState) -> AgentState:
        if not state.get("should_retrieve"):
            print("[RETRIEVE] Skipped (plan determined retrieval not needed).")
            return {"contexts": []}

        question = state["question"]
        docs = retriever.invoke(question)
        contexts = [doc.page_content for doc in docs]
        if contexts:
            print("[RETRIEVE] Retrieved documents:")
            for idx, doc in enumerate(docs, start=1):
                source = doc.metadata.get("source", "unknown")
                snippet = doc.page_content[:120].replace("\n", " ")
                print(f"  {idx}. {source}: {snippet}...")
        else:
            print("[RETRIEVE] No relevant documents found.")
        return {"contexts": contexts}

    def answer_node(state: AgentState) -> AgentState:
        context_text = "\n\n".join(state.get("contexts", [])) or "No additional context available."
        answer = answer_chain.invoke({"question": state["question"], "context": context_text})
        print(f"[ANSWER] {answer}\n")
        return {"answer": answer}

    def reflect_node(state: AgentState) -> AgentState:
        """Reflect node: Evaluates answer quality and relevance."""
        context_text = "\n\n".join(state.get("contexts", [])) or "No context was retrieved."
        reflection = reflect_chain.invoke(
            {
                "question": state["question"],
                "answer": state["answer"],
                "context": context_text,
            }
        )
        print(f"[REFLECT] {reflection}")
        return {"reflection": reflection}

    graph.add_node("plan", plan_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("answer", answer_node)
    graph.add_node("reflect", reflect_node)

    graph.set_entry_point("plan")
    graph.add_edge("plan", "retrieve")
    graph.add_edge("retrieve", "answer")
    graph.add_edge("answer", "reflect")
    graph.add_edge("reflect", END)

    return graph.compile()


def run_agent(question: str, refresh: bool = False) -> AgentState:
    vector_store = get_vector_store(refresh=refresh)
    llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    graph = build_agent_graph(vector_store, llm)

    initial_state: AgentState = {"question": question}
    final_state = graph.invoke(initial_state)

    print("\n=== FINAL OUTPUT ===")
    print(f"Plan: {final_state.get('plan', 'n/a')}")
    print(f"Answer: {final_state.get('answer', 'n/a')}")
    print(f"Reflection: {final_state.get('reflection', 'n/a')}")

    return final_state


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the LangGraph RAG agent.")
    parser.add_argument("question", nargs="?", help="User question to ask the agent.")
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Rebuild the vector store from local documents before running.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    question = args.question
    if not question:
        question = input("Enter your question: ")

    if not question.strip():
        raise ValueError("A non-empty question is required.")

    run_agent(question=question.strip(), refresh=args.refresh)


if __name__ == "__main__":
    main()

