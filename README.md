# LangGraph RAG Agent

## Overview

This project demonstrates a Retrieval-Augmented Generation (RAG) agent built with LangGraph and LangChain. The agent answers questions about renewable energy topics using a small local knowledge base stored in ChromaDB. The workflow contains four nodes:

- **`plan`**: Uses an LLM to interpret the user's question and intelligently decide whether retrieval from the knowledge base is needed.
- **`retrieve`**: Queries ChromaDB for relevant passages using Hugging Face embeddings (sentence-transformers/all-MiniLM-L6-v2).
- **`answer`**: Calls an OpenAI chat model (gpt-4o-mini) to compose a response grounded in the retrieved context.
- **`reflect`**: Evaluates the answer for relevance, completeness, grounding, and clarity using an LLM-based quality check.

A lightweight Streamlit UI is provided in addition to the command-line entry point. The project includes comprehensive evaluation capabilities using LLM-as-Judge, BLEU, ROUGE, and BERTScore metrics.

## Quick Start

### Option 1: Automated Setup (Windows PowerShell) ⚡

Run the automated setup script that handles everything:

```powershell
.\setup_and_run.ps1
```

This script will:
- ✅ Check for Python installation
- ✅ Create and activate virtual environment
- ✅ Install all dependencies
- ✅ Set your OpenAI API key
- ✅ Run a test question
- ✅ Optionally launch Streamlit UI

### Option 2: Manual Setup

1. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure API credentials:**
   ```bash
   set OPENAI_API_KEY=your-key  # PowerShell: $env:OPENAI_API_KEY="your-key"
   ```

4. **Populate (or update) the knowledge base:**
   - Update or add `.txt` files in the `data/` directory with your domain content.

## Running the Agent

### Command Line

```bash
python rag_agent.py "What are the benefits of renewable energy?"
```

Flags:

- `--refresh`: rebuilds the ChromaDB persist directory from the `data/` files before running.

### Streamlit UI (Optional Bonus)

```bash
streamlit run app.py
```

Use the sidebar to rebuild the vector store if you add or modify documents.

## Project Structure

```
data/                      # Sample knowledge base text files
storage/chroma/            # ChromaDB persistence (created at runtime)
rag_agent.py               # LangGraph workflow and CLI entry point
app.py                     # Streamlit front-end (optional)
requirements.txt           # Python dependencies
README.md                  # Project instructions
```

## Workflow Details

- **Plan node**: Uses an LLM to analyze the question and determine if retrieval is needed. The LLM considers whether the question requires domain-specific knowledge from the knowledge base or can be answered with general knowledge. Outputs a decision and a brief plan.

- **Retrieve node**: If retrieval is needed, queries ChromaDB vector store for the top 3 most relevant passages using semantic similarity. Uses `sentence-transformers/all-MiniLM-L6-v2` embeddings for vector search. Logs retrieved document sources and snippets.

- **Answer node**: Constructs a prompt with the user question and retrieved context (or indicates no context if retrieval was skipped). Uses `gpt-4o-mini` (configurable via `OPENAI_MODEL` environment variable) to generate a concise, contextually-grounded answer.

- **Reflect node**: Performs quality assurance by evaluating the answer on four dimensions: relevance, completeness, grounding (support from context), and clarity. Uses an LLM to provide a PASS/REVISE decision with reasoning.

The script prints intermediate outputs at each node so you can trace data as it flows through the workflow.

## Evaluation

The project includes a comprehensive evaluation harness (`evaluate.py`) that uses multiple metrics:

- **LLM-as-Judge**: Uses GPT-4o-mini to grade answers on factual accuracy, relevance, and completeness (Excellent/Good/Fair/Poor).
- **BLEU Score**: Measures n-gram overlap between generated and reference answers.
- **ROUGE Scores**: Computes ROUGE-1, ROUGE-2, and ROUGE-L for recall-oriented evaluation.
- **BERTScore**: Uses contextual embeddings to measure semantic similarity.

Run evaluation:
```bash
python evaluate.py
```

## Notes & Challenges

- **API Keys**: The demo requires an OpenAI API key set via `OPENAI_API_KEY` environment variable. You can swap `ChatOpenAI` for any LangChain-compatible model (e.g., Groq, HuggingFace, Anthropic).
- **Vector Store**: ChromaDB persistence is rebuilt when `--refresh` is supplied (or via the Streamlit checkbox) to ensure the vector store reflects the latest documents.
- **Evaluation Metrics**: Some metrics (BERTScore) require PyTorch and may take longer on first run. BLEU and ROUGE are faster alternatives.
- **Dependencies**: The project uses Hugging Face embeddings for local execution, avoiding API costs for embedding generation.

## Short Report

### How the Agent Works

The agent implements a four-stage LangGraph workflow that processes user questions through planning, retrieval, answer generation, and reflection. The **plan node** uses an LLM to intelligently determine whether a question requires domain-specific knowledge retrieval or can be answered directly. This decision-making capability prevents unnecessary vector database queries for simple questions while ensuring comprehensive retrieval for complex queries.

The **retrieve node** leverages ChromaDB with Hugging Face embeddings to perform semantic search over the knowledge base. Documents are chunked with overlap to preserve context, and the top-k most relevant passages are retrieved based on cosine similarity. The **answer node** combines the retrieved context with the user question in a structured prompt, enabling the LLM to generate grounded, informative responses.

The **reflect node** acts as a quality gate, evaluating answers across multiple dimensions. This self-checking mechanism helps identify when answers may be incomplete, irrelevant, or insufficiently grounded in the provided context.

### Challenges Faced

1. **LLM-based Planning**: Initially used a simple heuristic (question length) for the plan node. Upgrading to LLM-based planning improved decision quality but added latency. Balancing accuracy with speed required careful prompt engineering.

2. **Evaluation Metrics**: Integrating multiple evaluation frameworks (BLEU, ROUGE, BERTScore) required handling optional dependencies gracefully. Some metrics have conflicting requirements or slow initialization, so the code includes fallbacks.

3. **Context Window Management**: Ensuring retrieved chunks fit within LLM context limits while maintaining sufficient information required tuning chunk sizes and overlap parameters.

4. **Reflection Quality**: Making the reflection step meaningful without being overly verbose required iterative prompt refinement. The current implementation balances thoroughness with conciseness.

The evaluation harness demonstrates both automated metrics (for reproducibility) and LLM-as-Judge (for nuanced quality assessment), providing a comprehensive view of agent performance. For production deployment, consider adding RAGAs framework integration, human evaluation loops, and more sophisticated retrieval strategies (e.g., hybrid search, re-ranking).

