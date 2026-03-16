import os
import re
import json
import requests
import fitz 
import io
import time
import subprocess
import torch
import streamlit as st
import logging
import transformers

# Silence the Hugging Face and Sentence Transformer terminal spam
transformers.logging.set_verbosity_error()
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)

# Fixes the Streamlit/PyTorch watcher bug
torch.classes.__path__ = [] 

# CrewAI & LangChain Imports
from crewai.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from crewai import Agent, Task, Crew, LLM

# ==========================================
# 0. CORE CONFIG & ENVIRONMENT
# ==========================================
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["EMBEDDINGS_OLLAMA_MODEL_NAME"] = "nomic-embed-text" 
os.environ["OPENAI_API_BASE"] = "http://localhost:11434" 
os.environ["OPENAI_API_KEY"] = "NA" 

st.set_page_config(page_title="MSBA Research Lab", page_icon="🔬", layout="wide")

if "research_history" not in st.session_state:
    st.session_state.research_history = []

# ==========================================
# 1. VRAM MONITORING
# ==========================================
def get_vram_usage():
    try:
        result = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,name", "--format=csv,noheader,nounits"],
            encoding="utf-8",
            creationflags=0x08000000
        )
        for line in result.strip().split('\n'):
            parts = line.split(',')
            if len(parts) >= 3 and ("NVIDIA" in parts[2] or "RTX" in parts[2]):
                return float(parts[0].strip()), float(parts[1].strip()), parts[2].strip()
        return 0, 0, "NVIDIA GPU Not Found"
    except Exception:
        return 0, 0, "Monitoring Disabled (nvidia-smi missing)"

# ==========================================
# SIDEBAR
# ==========================================
with st.sidebar:
    st.divider()
    st.header("🔌 LLM Diagnostics")
    if st.button("Test Llama 3.1 Connection"):
        with st.spinner("Pinging local Llama 3.1..."):
            try:
                response = requests.post("http://localhost:11434/api/generate", json={
                    "model": "llama3.1",
                    "prompt": "Reply with exactly one word: CONNECTED.",
                    "stream": False
                }, timeout=10)
                if response.status_code == 200:
                    st.success(f"Model responded: {response.json().get('response','').strip()}")
                else:
                    st.error(f"Server error: {response.status_code}")
            except Exception as e:
                st.error(f"Connection failed: {e}")

    st.header("💻 System Health")
    v_used, v_total, gpu_name = get_vram_usage()
    if v_total > 0:
        st.write(f"**Targeting:** {gpu_name}")
        st.progress(v_used / v_total, text=f"VRAM: {int(v_used)} / {int(v_total)} MiB")
    else:
        st.error(gpu_name)

    st.divider()
    st.header("📜 Research History")
    if not st.session_state.research_history:
        st.write("No previous runs yet.")
    else:
        for idx, item in enumerate(st.session_state.research_history):
            if st.button(f"📄 {item['topic'][:30]}...", key=f"hist_{idx}"):
                st.session_state.current_view = item['result']
                st.session_state.current_topic = item['topic']

# ==========================================
# 2. LOCAL MODELS & TOOLS
# ==========================================
@st.cache_resource
def load_models():
    llm = LLM(model="ollama/llama3.1", base_url="http://localhost:11434", config={"num_ctx": 4096})
    embeds = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return llm, embeds

local_llm, embeddings = load_models()
vector_db_path = "./local_research_library"


def _s2_get(url: str, headers: dict, retries: int = 3):
    """GET with exponential backoff on 429s."""
    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=headers, timeout=10)
            if resp.status_code == 429:
                wait = 2 ** attempt
                st.warning(f"Rate-limited by Semantic Scholar. Retrying in {wait}s...")
                time.sleep(wait)
                continue
            return resp
        except requests.exceptions.Timeout:
            st.warning(f"Timeout on attempt {attempt + 1}/{retries}.")
    return None


@tool("Semantic Scholar Search")
def semantic_scholar_search(query: str) -> str:
    """Searches Semantic Scholar for 6 seminal (highly cited) and 6 recent (2022-2026) papers, targeting 12 total."""
    try:
        papers = []
        headers = {"User-Agent": "MSBAResearchLab/1.0"}
        base = "https://api.semanticscholar.org/graph/v1/paper/search"
        fields = "title,authors,year,abstract,url,citationCount"

        # Seminal: fetch 20 candidates, filter to those with ≥50 citations,
        # sort client-side, keep top 6
        url_seminal = f"{base}?query={requests.utils.quote(query)}&limit=20&fields={fields}"
        resp_sem = _s2_get(url_seminal, headers)

        if resp_sem is not None:
            st.write(f"🔍 Scout [Seminal] Status: {resp_sem.status_code}")
        else:
            st.write("🔍 Scout [Seminal]: No response (timeout or repeated 429).")

        if resp_sem and resp_sem.status_code == 200:
            seminal_data = resp_sem.json().get('data', [])
            # Drop papers with no abstract (not citable) and apply citation floor
            seminal_data = [
                p for p in seminal_data
                if p.get('abstract') and (p.get('citationCount') or 0) >= 50
            ]
            seminal_data.sort(key=lambda x: x.get('citationCount') or 0, reverse=True)
            for item in seminal_data[:6]:
                papers.append({
                    "type": "Seminal",
                    "title": item.get('title'),
                    "authors": [a['name'] for a in item.get('authors', [])],
                    "year": item.get('year'),
                    "abstract": item.get('abstract'),
                    "url": item.get('url'),
                    "citations": item.get('citationCount')
                })

        time.sleep(1)

        # Recent: fetch 10 from 2022-2026, sort by citations, keep top 6 non-duplicates
        url_recent = f"{base}?query={requests.utils.quote(query)}&limit=10&fields={fields}&year=2022-2026"
        resp_rec = _s2_get(url_recent, headers)

        if resp_rec is not None:
            st.write(f"🔍 Scout [Recent] Status: {resp_rec.status_code}")
        else:
            st.write("🔍 Scout [Recent]: No response (timeout or repeated 429).")

        if resp_rec and resp_rec.status_code == 200:
            recent_data = resp_rec.json().get('data', [])
            # Filter to papers with abstracts, sort by citations descending
            recent_data = [p for p in recent_data if p.get('abstract')]
            recent_data.sort(key=lambda x: x.get('citationCount') or 0, reverse=True)
            added = 0
            for item in recent_data:
                if added >= 6:
                    break
                if not any(p['title'] == item.get('title') for p in papers):
                    papers.append({
                        "type": "Recent",
                        "title": item.get('title'),
                        "authors": [a['name'] for a in item.get('authors', [])],
                        "year": item.get('year'),
                        "abstract": item.get('abstract'),
                        "url": item.get('url'),
                        "citations": item.get('citationCount')
                    })
                    added += 1

        if not papers:
            return json.dumps({"error": "No papers found. Check debug expanders for API details."})

        st.info(f"Scout found {len(papers)} papers ({sum(1 for p in papers if p['type']=='Seminal')} seminal, {sum(1 for p in papers if p['type']=='Recent')} recent).")
        return json.dumps(papers)

    except Exception as e:
        return json.dumps({"error": f"Search failed: {str(e)}"})


@tool("Build Local Library")
def build_local_library(papers_json: str) -> str:
    """Chunks papers and saves them to local ChromaDB."""
    try:
        papers = json.loads(papers_json)
        if isinstance(papers, dict) and "error" in papers:
            return papers["error"]
    except json.JSONDecodeError:
        return "Error: Could not parse paper data."

    documents = []
    for paper in papers:
        abstract = paper.get('abstract') or ""
        content = abstract
        paper_url = paper.get('url') or ""
        if paper_url:
            try:
                r = requests.get(paper_url, timeout=8)
                if 'pdf' in r.headers.get('Content-Type', ''):
                    doc = fitz.open(stream=io.BytesIO(r.content), filetype="pdf")
                    raw = "".join([page.get_text() for page in doc])
                    raw = re.sub(r'-\n\s*', '', raw)
                    raw = re.sub(r'(?<!\n)\n(?!\n)', ' ', raw)
                    content = raw if raw.strip() else abstract
            except Exception:
                content = abstract

        source_type = "FULL TEXT" if content != abstract else "ABSTRACT"
        tag = f"[SOURCE TYPE: {source_type} | CATEGORY: {paper.get('type', 'Unknown')}]"
        documents.append(Document(
            page_content=f"{tag}\nTitle: {paper.get('title') or 'Untitled'}\n\n{content or 'No content.'}"
        ))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000, chunk_overlap=400,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    Chroma.from_documents(splitter.split_documents(documents), embeddings, persist_directory=vector_db_path)
    return f"Library built with {len(documents)} documents."


@tool("Query Local Library")
def query_local_library(query: str) -> str:
    """Queries the local ChromaDB vector database. Returns up to 10 relevant chunks."""
    db = Chroma(persist_directory=vector_db_path, embedding_function=embeddings)
    results = db.similarity_search(query, k=10)
    return "\n\n---\n\n".join([doc.page_content for doc in results])


@tool("Save BibTeX")
def save_bibtex(bibtex_content: str) -> str:
    """Saves BibTeX string to references.bib."""
    cleaned = re.sub(r'(url=\{[^\}]+\})\s*(?=@|$)', r'\1\n}\n', bibtex_content)
    if not cleaned.strip().endswith("}"):
        cleaned = cleaned.rstrip() + "\n}"
    with open("references.bib", "w", encoding="utf-8") as f:
        f.write(cleaned)
    return "Saved references.bib."


# ==========================================
# OUTPUT VALIDATOR & FALLBACK REWRITER
# ==========================================
def is_json_output(text: str) -> bool:
    """Returns True if the Scholar's output is JSON instead of a Markdown essay."""
    stripped = text.strip()
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            json.loads(stripped)
            return True
        except json.JSONDecodeError:
            pass
    return False


def force_rewrite_as_essay(json_text: str, topic: str) -> str:
    """
    Safety net: if the Scholar still returned JSON, bypass CrewAI entirely
    and call Ollama directly with a zero-ambiguity essay prompt,
    grounded by the vector DB.
    """
    st.warning("⚠️ Scholar returned JSON instead of an essay. Triggering fallback rewriter...")

    # Pull relevant chunks from the vector DB to ground the rewrite
    try:
        db = Chroma(persist_directory=vector_db_path, embedding_function=embeddings)
        chunks = db.similarity_search(topic, k=10)
        rag_context = "\n\n---\n\n".join([c.page_content for c in chunks])
    except Exception:
        rag_context = "No library context available."

    prompt = f"""You are a senior academic researcher. Your ONLY job right now is to write a literature review essay in Markdown.

TOPIC: {topic}

RESEARCH CONTEXT (extracted from indexed papers — use this to ground your citations):
{rag_context}

YOUR OUTPUT MUST:
1. Start immediately with: # Literature Review: {topic}
2. Be written entirely in flowing academic prose
3. Contain these sections: Introduction, Foundational Work, Recent Advancements, Critical Analysis, Conclusion, References
4. Cite a MINIMUM of 8 distinct papers using APA 7th edition in-text citations: (Author, Year)
5. List ALL cited papers in a ## References section at the end in APA 7th edition format
6. Be at least 7 substantive paragraphs long

YOUR OUTPUT MUST NOT:
- Contain any JSON, dictionaries, or curly braces
- Contain any tool call syntax
- Contain any preamble like "Here is the essay:"

Begin writing the essay now. Start with the # heading:"""

    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={"model": "llama3.1", "prompt": prompt, "stream": False},
            timeout=300
        )
        if response.status_code == 200:
            return response.json().get("response", "").strip()
        else:
            return f"Fallback rewriter failed (HTTP {response.status_code}).\n\nRaw agent output:\n\n{json_text}"
    except Exception as e:
        return f"Fallback rewriter error: {e}\n\nRaw agent output:\n\n{json_text}"


def agent_thinking_callback(step_output):
    try:
        st.markdown("---")
        if isinstance(step_output, list):
            for step in step_output:
                if hasattr(step, "log"):
                    st.caption(f"🤖 **Agent Thought:**\n\n{step.log}")
                else:
                    st.caption(f"🤖 **Agent Action:**\n\n{str(step)}")
        elif hasattr(step_output, "log"):
            st.caption(f"🤖 **Agent Thought:**\n\n{step_output.log}")
        else:
            st.caption(f"🤖 **Agent Status:**\n\n{str(step_output)}")
    except Exception:
        pass


# ==========================================
# 3. MAIN UI & EXECUTION
# ==========================================
st.title("🔬 MSBA Research Lab: Multi-Agent Crew")
st.caption("Customized for Mann | Local Llama 3.1 | RTX 5060 Backend")

query = st.text_input(
    "Enter your research topic:",
    placeholder="e.g., Nash Equilibrium in multi-agent environments"
)

if st.button("Generate Comprehensive Review", type="primary"):
    if query:
        start_t = time.time()
        prog = st.progress(10, text="Phase 1: Scout Agent searching Semantic Scholar...")

        def phase_1_done(task_output):
            prog.progress(40, text="Phase 2: Librarian Agent indexing to Vector DB...")

        def phase_2_done(task_output):
            prog.progress(70, text="Phase 3: Scholar Agent writing Literature Review...")

        with st.status("🧠 Agents are working...", expanded=True) as status:

            scout = Agent(
                role='Lead Literature Scout',
                goal='Find and return peer-reviewed academic papers as a JSON list.',
                backstory=(
                    'Expert academic researcher. You find cutting-edge papers on complex topics '
                    'and return them as a structured JSON list.'
                ),
                tools=[semantic_scholar_search],
                llm=local_llm,
                max_iter=5,
                step_callback=agent_thinking_callback
            )

            lib = Agent(
                role='Research Archivist',
                goal='Index academic texts into a queryable vector database.',
                backstory='Meticulous data scientist who preserves and indexes research for downstream analysis.',
                tools=[build_local_library],
                llm=local_llm,
                max_iter=3,
                step_callback=agent_thinking_callback
            )

            scholar = Agent(
                role='Distinguished Research Scholar',
                goal=(
                    'Write a multi-paragraph academic literature review essay in Markdown. '
                    'Your output is ALWAYS flowing prose with headings. '
                    'You NEVER produce JSON, dictionaries, or structured data of any kind.'
                ),
                backstory=(
                    'You are a lead researcher for an MSBA program specializing in writing '
                    'literature reviews. You write beautiful, multi-paragraph Markdown essays. '
                    'Your response ALWAYS starts with a # heading and contains ONLY prose, '
                    'never JSON or curly braces. If you feel the urge to write {{ or }}, '
                    'stop and write a sentence instead.'
                ),
                tools=[query_local_library, save_bibtex],
                llm=local_llm,
                max_iter=8,
                step_callback=agent_thinking_callback
            )

            task1 = Task(
                description=(
                    f"Search Semantic Scholar for papers on: '{query}'. "
                    "Return a valid JSON list with title, authors, year, abstract, and URL. "
                    "If the tool errors, report it clearly and do not retry more than twice."
                ),
                expected_output="A correctly formatted JSON list of academic papers.",
                agent=scout,
                callback=phase_1_done
            )

            task2 = Task(
                description="Build a local vector library from the Scout's JSON list of papers.",
                expected_output="Confirmation that the vector database was built successfully.",
                agent=lib,
                callback=phase_2_done
            )

            task3 = Task(
                description=(
                    f"Write a full academic literature review on: '{query}'.\n\n"
                    "====== ABSOLUTE OUTPUT RULES ======\n"
                    "- Your ENTIRE response must be a Markdown essay. Nothing else.\n"
                    "- DO NOT write JSON. DO NOT write a dictionary. DO NOT use curly braces.\n"
                    "- DO NOT write tool call syntax or structured data of any kind.\n"
                    "- Your response MUST start with '# Literature Review:' — if it doesn't, it is WRONG.\n\n"
                    "====== CITATION REQUIREMENTS ======\n"
                    "- You MUST cite a MINIMUM of 8 and ideally 9 distinct papers in the essay body.\n"
                    "- Every paper in the library should be cited at least once.\n"
                    "- Prioritize papers with the highest citation counts for seminal claims.\n"
                    "- The ## References section must list ALL 8-9 papers in APA 7th edition format.\n\n"
                    "====== REQUIRED ESSAY STRUCTURE ======\n"
                    "# Literature Review: {topic}\n\n"
                    "## Introduction\n"
                    "Write 2-3 paragraphs introducing the topic and its academic significance.\n\n"
                    "## Foundational Work\n"
                    "Discuss at least 4 seminal papers, their key contributions and methodologies.\n\n"
                    "## Recent Advancements (2022–2026)\n"
                    "Discuss at least 3-4 recent papers and how they extend prior work.\n\n"
                    "## Critical Analysis\n"
                    "Compare methodologies, contrast findings, identify research gaps.\n\n"
                    "## Conclusion\n"
                    "Summarize the state of the field and suggest future research directions.\n\n"
                    "## References\n"
                    "List ALL 8-9 cited works in APA 7th edition format.\n\n"
                    "====== WORKFLOW ======\n"
                    "1. Call Query Local Library with the main topic to get the first batch of papers.\n"
                    "2. Call Query Local Library again with a subtopic or methodology angle to surface more papers.\n"
                    "3. Write the full Markdown essay citing at least 8 distinct papers.\n"
                    "4. Call Save BibTeX with your formatted BibTeX references.\n"
                    "5. Return ONLY the Markdown essay as your final answer."
                ).format(topic=query),
                expected_output=(
                    "A complete Markdown literature review essay starting with '# Literature Review:'. "
                    "Must contain Introduction, Foundational Work, Recent Advancements, Critical Analysis, "
                    "Conclusion, and References sections. Must cite a minimum of 8 distinct papers. No JSON."
                ),
                agent=scholar
            )

            crew = Crew(
                agents=[scout, lib, scholar],
                tasks=[task1, task2, task3],
                memory=False
            )

            final_output = crew.kickoff()
            raw_result = final_output.raw

            # ==========================================
            # SAFETY NET: Detect JSON output and rewrite
            # ==========================================
            if is_json_output(raw_result):
                raw_result = force_rewrite_as_essay(raw_result, query)

            total_t = int(time.time() - start_t)
            prog.progress(100, text=f"Done! Completed in {total_t} seconds.")
            status.update(label=f"Complete! ({total_t}s)", state="complete")

            st.session_state.research_history.append({"topic": query, "result": raw_result})
            st.session_state.current_view = raw_result
            st.session_state.current_topic = query

# ==========================================
# DISPLAY RESULTS
# ==========================================
if "current_view" in st.session_state:
    st.divider()
    st.subheader(f"Results: {st.session_state.current_topic}")
    st.markdown(st.session_state.current_view)

    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "📥 Download Review (.md)",
            data=st.session_state.current_view,
            file_name="review.md"
        )
    with c2:
        if os.path.exists("references.bib"):
            with open("references.bib", "r", encoding="utf-8") as f:
                st.download_button(
                    "📂 Download BibTeX",
                    data=f.read(),
                    file_name="references.bib"
                )