```markdown
# Autonomous Multi-Agent Research System 🔬

An entirely local, autonomous multi-agent pipeline designed to programmatically retrieve, vectorize, and synthesize academic literature into fully formatted APA Markdown essays with automated BibTeX citations. 

Built to run entirely on local hardware without relying on paid APIs, this project demonstrates advanced Retrieval-Augmented Generation (RAG), agent orchestration, and strict VRAM memory optimization.

## 🚀 System Architecture

This system utilizes **CrewAI** to orchestrate specialized AI agents powered by a locally hosted **Llama 3.1** model. 

1. **The Scout Agent (Data Ingestion):** Interfaces with the Semantic Scholar REST API using a custom dual-search algorithm to retrieve both foundational (highly cited) and cutting-edge (recent) academic papers.
2. **The RAG Pipeline (Vectorization):** Automatically downloads paper metadata and PDFs, applying custom Python regular expressions to clean formatting artifacts. It uses advanced text-chunking strategies to preserve complex mathematical formulas and methodologies before embedding them into a local **ChromaDB** vector database.
3. **The Scholar Agent (Synthesis):** Queries the local vector database to synthesize findings into a comprehensive, multi-paragraph academic review in pure Markdown, automatically generating and fixing syntax for a companion `references.bib` file.

## ⚙️ Hardware Optimization & Metrics

A major focus of this project was engineering a complex LLM pipeline that functions smoothly on consumer-grade hardware without bottlenecking or crashing.

* **Hardware Limit:** Engineered specifically to run entirely within an **8GB VRAM** environment (RTX 5060).
* **Context Window Tuning:** Optimized the local LLM context window to 3,072 tokens to balance "thinking" capacity with vector-retrieval memory, preventing VRAM overflow and CPU offloading.
* **Performance Benchmark:** Successfully scraped, vectorized, and synthesized 10 high-density academic papers into a complete literature review in **242 seconds**.

## 🛠️ Tech Stack
* **LLM Engine:** Local Llama 3.1 (via Ollama)
* **Agent Orchestration:** CrewAI, LangChain
* **Embeddings & Vector Store:** HuggingFace (`all-MiniLM-L6-v2`), ChromaDB
* **Data Processing:** PyMuPDF (`fitz`), Requests, Regex
* **Frontend/UI:** Streamlit (with custom real-time VRAM and agent-thought monitoring)

## 💻 Installation & Usage

### Prerequisites
1. Install [Python 3.10+](https://www.python.org/)
2. Install [Ollama](https://ollama.com/) and pull the necessary models:
   ```bash
   ollama pull llama3.1

```

### Setup

Clone the repository and install the required dependencies:

```bash
git clone [https://github.com/YOUR_GITHUB_USERNAME/local-llm-research-agents.git](https://github.com/YOUR_GITHUB_USERNAME/local-llm-research-agents.git)
cd local-llm-research-agents
pip install -r requirements.txt

```

### Running the App

Launch the Streamlit dashboard:

```bash
streamlit run app.py

```

Monitor the sidebar for real-time VRAM usage and model connection status. The final output will be available to download as `review.md` and `references.bib`.

## 🎯 Primary Use Cases

Designed with extensibility in mind, this architecture is currently optimized for deep-dive literature reviews in highly technical fields such as **Game AI, Data Science, and Operations Research**.

---

*Developed by Mann*

```

***

### How to add this to your repository:
1. In your project folder on your computer, create a new text file and name it `README.md`.
2. Paste the text above into it (make sure to swap out `YOUR_GITHUB_USERNAME` in the installation section).
3. Run these commands in your terminal to push the new file to GitHub:
   ```bash
   git add README.md
   git commit -m "Add professional README detailing architecture and hardware optimization"
   git push
