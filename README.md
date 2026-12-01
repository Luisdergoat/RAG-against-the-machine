*This project has been created as part of the 42 curriculum by lunsold.*

# RAG against the machine

> Ask a question about the vLLM codebase, get back the exact source locations and a grounded answer from a small local model, in the terminal or in a browser chat.

![Python](https://img.shields.io/badge/python-3.14-blue)
![uv](https://img.shields.io/badge/package%20manager-uv-purple)
![Retrieval](https://img.shields.io/badge/retrieval-BM25-orange)
![Model](https://img.shields.io/badge/LLM-Qwen3--0.6B-green)
![Bonus](https://img.shields.io/badge/bonus-local%20web%20API-pink)
![Lint](https://img.shields.io/badge/lint-flake8%20%7C%20mypy-lightgrey)

![Chat interface](docs/chat-ui.png)

---

## Table of Contents

- [Description](#description)
- [Instructions](#instructions)
- [Example usage](#example-usage)
- [System architecture](#system-architecture)
- [Chunking strategy](#chunking-strategy)
- [Retrieval method](#retrieval-method)
- [Performance analysis](#performance-analysis)
- [Bonus: local web API and chat interface](#bonus-local-web-api-and-chat-interface)
- [Design decisions](#design-decisions)
- [Challenges faced](#challenges-faced)
- [Project structure](#project-structure)
- [Resources](#resources)

---

## Description

A language model only knows what it saw during training. Ask it about a specific codebase and it will either refuse or confidently invent an answer. **Retrieval-Augmented Generation (RAG)** solves this without retraining: at question time, the system looks up the relevant pieces of the codebase and hands them to the model as context.

This project implements a complete RAG pipeline over the **vLLM 0.10.1** repository:

| Stage | What it does in this project |
|---|---|
| **Indexing** | Splits every `.py`, `.md` and `.txt` file into chunks (code: up to 2000 characters, docs: overlapping windows of up to 1000 characters) and builds a BM25 index |
| **Retrieving** | Finds the top-k chunks for a question and returns their exact `file_path` and character range |
| **Augmenting** | Reads the text of the best chunks and places it in the model's context window |
| **Generating** | Lets **Qwen/Qwen3-0.6B** write an answer that is grounded in those chunks |

Retrieval quality is measured with **recall@k**. On the public datasets the system reaches **92 % recall@5 on documentation questions** and **84 % recall@5 on code questions** (required: 80 % and 50 %).

As a bonus, the whole pipeline is also available through a **local web server** with a **browser chat interface**, so it can be used by something other than the CLI.

---

## Instructions

### Requirements

- Python **3.14**
- [uv](https://docs.astral.sh/uv/) as package manager
- A few GB of free disk space (PyTorch + model weights)
- The vLLM repository placed under `data/raw/vllm-0.10.1/`

### Installation

```bash
git clone https://github.com/Luisdergoat/RAG-against-the-machine.git
cd RAG-against-the-machine
uv sync
```

On the first `answer` call, the Qwen3-0.6B weights (~1.2 GB) are downloaded from Hugging Face automatically.

### Running the full pipeline

Every command is run from the repository root as `uv run python3 -m src <command> [options]`.

**1. Build the index** (once, or after changing the chunking or tokenizer)

```bash
uv run python3 -m src index --max_chunk_size 2000
```

**2. Search a whole dataset**

```bash
uv run python3 -m src search_dataset --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json --k 10 --save_directory data/output/search_results/UnansweredQuestions
```

```bash
uv run python3 -m src search_dataset --dataset_path data/datasets/UnansweredQuestions/dataset_code_public.json --k 10 --save_directory data/output/search_results/UnansweredQuestions
```

**3. Evaluate your own recall@k**

```bash
uv run python3 -m src evaluate --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

```bash
uv run python3 -m src evaluate --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_code_public.json --dataset_path data/datasets/AnsweredQuestions/dataset_code_public.json
```

**4. Generate answers for a dataset**

```bash
uv run python3 -m src answer_dataset --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

```bash
uv run python3 -m src answer_dataset --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_code_public.json --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

`answer_dataset` uses the first 5 retrieved sources of every question as context. Add `--k 3` to use fewer.

### Single queries

```bash
uv run python3 -m src search "How do I enable LoRA adapters?" --k 5
```

```bash
uv run python3 -m src answer "How do I enable LoRA adapters?" --k 5
```

### Command reference

| Command | Options | Default |
|---|---|---|
| `index` | `--max_chunk_size <int>` (1 – 2000) | `2000` |
| `search <query>` | `--k <int>` | required |
| `search_dataset` | `--dataset_path <path>` `--save_directory <dir>` `--k <int>` | `--k 3` |
| `answer <query>` | `--k <int>` | `5` |
| `answer_dataset` | `--student_search_results_path <path>` `--save_directory <dir>` `--k <int>` | `--k 5` |
| `evaluate` | `--student_search_results_path <path>` `--dataset_path <path>` | — |

Invalid input (empty query, `--k 0`, a missing or malformed file, `--max_chunk_size` above 2000) prints an error message instead of a traceback.

### Web interface (bonus)

```bash
uv run python3 -m uvicorn src.server.server:app
```

Then open **http://localhost:8000** in your browser. Details in [Bonus: local web API and chat interface](#bonus-local-web-api-and-chat-interface).

### Makefile

| Rule | What it does |
|---|---|
| `make install` | Installs all dependencies with `uv sync` |
| `make run ARGS='...'` | Runs `uv run python3 -m src ...`, e.g. `make run ARGS='search "lora" --k 3'` |
| `make debug ARGS='...'` | Runs the program inside `pdb` |
| `make server-setup` | Builds the index and searches both public datasets |
| `make run-server` | `server-setup`, then starts the web server with auto-reload |
| `make lint` | Runs `flake8` and `mypy` |
| `make lint-strict` | Runs `flake8` and `mypy --strict` |
| `make clean` | Removes `__pycache__`, `.mypy_cache`, `.pytest_cache` |
| `make fclean` | `clean`, plus removes `uv.lock`, `data/output` and `data/processed` |

> **Note:** Pass arguments through `ARGS='...'`. Without it, `make` drops the quotes around the question and interprets `--k` as its own option.

```bash
make run ARGS='answer "What activation formats does the fused batched MoE layer return in vLLM?" --k 5'
```

---

## Example usage

**Search**

```console
$ uv run python3 -m src search "How do I enable LoRA adapters?" --k 2
{
  "file_path": "data/raw/vllm-0.10.1/docs/features/lora.md",
  "first_character_index": 4075,
  "last_character_index": 4695
}
{
  "file_path": "data/raw/vllm-0.10.1/docs/features/lora.md",
  "first_character_index": 0,
  "last_character_index": 891
}
```

**Answer**

```console
$ uv run python3 -m src answer "How do I enable LoRA adapters?" --k 5
Source: data/raw/vllm-0.10.1/docs/features/lora.md [4075:4695]
Source: data/raw/vllm-0.10.1/docs/features/lora.md [0:891]
Source: data/raw/vllm-0.10.1/docs/features/lora.md [6100:6959]
Source: data/raw/vllm-0.10.1/docs/features/lora.md [14487:15148]
Source: data/raw/vllm-0.10.1/docs/features/lora.md [6484:7476]
Answer: To enable LoRA adapters, ensure that the environment variable `VLLM_ALLOW_RUNTIME_LORA_UPDATING` is set to `True`.
```

**Search a dataset**

```console
$ uv run python3 -m src search_dataset --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json --k 10 --save_directory data/output/search_results/UnansweredQuestions
Searching dataset: 100%|██████████| 100/100 [00:00<00:00, ...]
Saved student_search_results to data/output/search_results/UnansweredQuestions/dataset_docs_public.json
```

**Evaluate**

```console
$ uv run python3 -m src evaluate --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
Evaluated 100 questions
Recall@1: 0.660 Recall@3: 0.860 Recall@5: 0.920 Recall@10: 0.950
```

**Answer a dataset**

```console
$ uv run python3 -m src answer_dataset --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json --save_directory data/output/search_results_and_answer/UnansweredQuestions
Answering: 100%|██████████| 100/100 [02:01<00:00,  1.22s/it]
Saved student_search_results_and_answer to data/output/search_results_and_answer/UnansweredQuestions/dataset_docs_public.json
```

**Output format** (`StudentSearchResults`)

```json
{
  "search_results": [
    {
      "question_id": "189c8b8a-e59c-4fca-92ad-c02df42cbe40",
      "question": "What activation formats does the fused batched MoE layer return in vLLM?",
      "retrieved_sources": [
        {
          "file_path": "data/raw/vllm-0.10.1/vllm/model_executor/layers/fused_moe/fused_batched_moe.py",
          "first_character_index": 26827,
          "last_character_index": 28790
        }
      ]
    }
  ],
  "k": 10
}
```

---

## System architecture

```mermaid
flowchart LR
    subgraph IDX["index"]
        RAW[("data/raw/<br/>vLLM repo")] --> PY["Python chunker<br/>(ast)"]
        RAW --> MD["Markdown chunker<br/>(markdown-it-py)"]
        PY --> CH["Chunks<br/>path + start + end + text"]
        MD --> CH
        CH --> TOK1["Tokenizer"]
        TOK1 --> BM["BM25 index<br/>(bm25s)"]
    end

    BM --> STORE[("data/processed/<br/>bm25/ + chunks.json")]
    CH --> STORE

    subgraph SRCH["search / search_dataset"]
        Q["Question"] --> TOK2["Tokenizer"]
        TOK2 --> RET["Retriever"]
        STORE --> RET
        RET --> SRC["Top-k MinimalSource"]
    end

    subgraph ANS["answer / answer_dataset"]
        SRC --> CTX["build_context<br/>read text from files"]
        CTX --> GEN["Generator<br/>Qwen3-0.6B"]
        GEN --> OUT["Answer"]
    end

    subgraph WEB["Bonus: web server"]
        BR["Browser<br/>chat UI"] <-->|WebSocket /ws| SRV["FastAPI server"]
    end

    SRV --> Q
    OUT --> SRV
```

| Component | File | Responsibility |
|---|---|---|
| **CLI** | `src/__main__.py` | Python Fire entry point, orchestrates all commands, recall@k evaluation |
| **Python chunker** | `src/python_indexing.py` | Splits Python files along functions and classes; shared helpers `line_starts`, `pack_units`, `split_by_lines`, `split_oversized` |
| **Markdown chunker** | `src/markdown_indexing.py` | Splits Markdown and text files along headings, cuts long sections into overlapping windows, records the heading path of every chunk |
| **Tokenizer** | `src/tokenizer.py` | Turns any text into lowercase, stemmed tokens, splits `snake_case` and `CamelCase`, drops stopwords from questions |
| **Retriever** | `src/retriever.py` | Loads the BM25 index and the chunk list once, returns top-k sources |
| **Generator** | `src/generator.py` | Loads Qwen once on the best available device, builds the prompt, generates the answer |
| **Data models** | `src/models.py` | pydantic models exchanged between all stages |
| **Web server** *(bonus)* | `src/server/server.py` | FastAPI app: WebSocket endpoint `/ws` + serves the chat interface |
| **Chat interface** *(bonus)* | `frontend/` | HTML, CSS and plain JavaScript chat client |

The retriever and the generator are separate on purpose: `search` and `search_dataset` never load the language model, so they stay fast. The web server reuses exactly the same two classes as the CLI, so both always behave the same way.

---

## Chunking strategy

Every chunk is stored as a **position**, not just as text: `file_path`, `first_character_index`, `last_character_index`. The text is never modified before the positions are computed, so `file_text[start:end] == chunk.text` always holds.

Python files and Markdown files are chunked differently, because code questions and documentation questions look for different things: a code question usually needs a whole function, a documentation question usually points at one short passage of a page.

```mermaid
flowchart LR
    subgraph PYC["Python (.py)"]
        A["File text"] --> B["1. Units<br/>(top-level nodes, ast)"]
        B --> C{"Unit ><br/>max_chunk_size?"}
        C -- yes --> D["2. Split by lines"]
        C -- no --> E["3. Greedy packing"]
        D --> E
        E --> F["Chunks ≤ max_chunk_size"]
    end
    subgraph MDC["Markdown / text (.md, .txt)"]
        G["File text"] --> H["1. Sections<br/>(headings, markdown-it-py)"]
        H --> I{"Section ><br/>1000 chars?"}
        I -- yes --> J["2. Overlapping windows<br/>(1000 chars, step 500)"]
        I -- no --> K["Section is one chunk"]
        J --> L["Chunks ≤ 1000 + heading path"]
        K --> L
    end
```

Every chunk also gets a small **context string** that is indexed together with its text but is not part of its character range: the file path inside the repository (for example `docs/serving/data_parallel_deployment.md`) and, for Markdown, the titles of all headings it is nested in (`OpenAI-Compatible Server > API Reference > Completions API`). A question often names exactly the topic that appears in a file name or a heading, while the chunk text itself never repeats it.

### Step 1a: Python files (`ast`)

The file is parsed with Python's built-in `ast` module. Each top-level node (import, assignment, function, class) starts a new **unit**. A unit always runs from the start of its node to the start of the next node, so blank lines and comments are never lost. Decorators are attached to the function they belong to.

```text
Unit 1   import os                ┐
                                  ┘  0 – 11
Unit 2   X = 5                    ┐
                                  ┘  11 – 18
Unit 3   @decorator               ┐
         def foo(a, b):           │
             ...                  ┘  18 – 93
Unit 4   class Bar:               ┐
             ...                  ┘  93 – 140
```

If a file cannot be parsed (`SyntaxError`), it falls back to a single unit that is then split by lines.

### Step 1b: Markdown and text files (`markdown-it-py`)

Every heading (`#`, `##`, ...) starts a new section. `markdown-it-py` is used instead of a simple `startswith("#")` check because it knows about code blocks: a `# comment` inside a bash block is **not** treated as a heading. Files without any heading become one section.

Sections are **not** packed together: every section stays its own chunk, so a short section such as *"Uninstall"* is not drowned out by its neighbours.

### Step 2a: Oversized Python units

Some functions and classes in vLLM are far larger than 2000 characters. Such units are split at line boundaries. A single line longer than `max_chunk_size` is cut into pieces of exactly `max_chunk_size` characters.

### Step 2b: Oversized Markdown sections (sliding windows)

A section longer than the window (1000 characters, or `max_chunk_size` if that is smaller) is cut into windows that **overlap by half a window**. Windows start and end at line breaks whenever possible.

```text
section:  |-------------------------------- 2600 characters ------------------------------|
window 1: [0 ............. 1000)
window 2:          [500 ............ 1500)
window 3:                    [1000 ........... 2000)
window 4:                             [1500 ........... 2500)
window 5:                                        [2000 ......... 2600)
```

Without overlap, a passage that sits on the border between two chunks is split in half and neither half matches the question well. With overlap, every passage of up to 500 characters is completely inside at least one window.

### Step 3: Greedy packing (Python only)

Neighbouring units are merged as long as the result still fits into `max_chunk_size`. Small units (imports, constants) end up together, large ones stay alone.

```text
units:   [ 300 ] [ 800 ] [ 600 ] [ 2500 ] [ 800 ]
                                     │
                        split by lines (step 2)
                                     ▼
chunks:  [ 300 + 800 + 600 ] [ 1950 ] [ 550 + 800 ]
               1700            1950       1350
```

Result for the full corpus: **14 770 chunks** (12 140 Python, 2 630 Markdown/text), none longer than 2000 characters.

---

## Retrieval method

### Tokenizer

Questions and source code rarely use the same words. A question says *"max num seqs"*, the code says `max_num_seqs`. A question asks about *"deployments"*, the page says *"deployment"*. The tokenizer bridges that gap and is applied identically to chunks (context string + text) and questions:

| Input | Tokens |
|---|---|
| `What activation formats?` | `what`, `activ`, `format` |
| `max_num_seqs` | `max_num_seq`, `max`, `num`, `seqs` |
| `LoRAConfig` | `loraconfig`, `lo`, `ra`, `config` |
| `get_LoRAConfig` | `get_loraconfig`, `get`, `loraconfig`, `lo`, `ra`, `config` |
| `__init__` | `__init__`, `init` |
| `deployments`, `supported` | `deployment`, `support` |

1. Extract words with `[A-Za-z0-9_]+`
2. Split at underscores, keep the full identifier as well
3. Split `CamelCase` with `[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+`, so that acronyms stay together (`HTTPServer` → `HTTP`, `Server`)
4. Lowercase everything
5. **Light stemming:** remove one common English suffix (`-ations`, `-ation`, `-ings`, `-ing`, `-ies`, `-ers`, `-er`, `-es`, `-ed`, `-s`, `-ly`) if at least four letters remain, so *formats*, *formatting* and *formatted* become the same token

The full identifier is kept next to its parts. A chunk that contains `max_num_seqs` verbatim gets an extra match when the question quotes it exactly.

**Question stopwords.** Before searching, words that appear in almost every question but say nothing about the answer (`how`, `what`, `do`, `you`, `the`, `vllm`, ...) are removed from the **question only**. Chunks keep all their words, so the character ranges and document lengths are not affected. If a question consists only of stopwords, it is searched unchanged.

```text
"How do you configure data parallel deployment in vLLM?"
   → configure, data, parallel, deployment, v, llm
```

### BM25

Ranking uses **Okapi BM25** (implementation: [`bm25s`](https://github.com/xhluca/bm25s), Lucene variant, `k1 = 1.5`, `b = 0.75`). For a question $Q$ with terms $q_1 \dots q_n$ and a chunk $D$:

$$
\text{score}(D, Q) = \sum_{i=1}^{n} \text{IDF}(q_i) \cdot \frac{f(q_i, D) \cdot (k_1 + 1)}{f(q_i, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}
$$

In plain words:

| Factor | Meaning |
|---|---|
| $f(q_i, D)$ | A question word that appears in the chunk earns points, repeated occurrences earn more, with diminishing returns ($k_1$) |
| $\text{IDF}(q_i)$ | Rare words count more than common ones. `seqs` is a strong signal, `the` is almost worthless |
| $\frac{\lvert D \rvert}{\text{avgdl}}$ | Long chunks get a small penalty so they don't win just by containing many words ($b$) |

BM25 only knows chunks by their position in the list it was built from. `chunks.json` is saved in exactly the same order, so result number `n` maps directly to `chunks[n]`.

### Answer generation

The generator receives the top 5 sources of each question. Their text is read from the original files and labelled with their path:

```text
[Source 1: data/raw/vllm-0.10.1/vllm/.../fused_batched_moe.py]
@property
def activation_formats(self) -> tuple[...]:
    return (mk.FusedMoEActivationFormat.BatchedExperts, ...)

[Source 2: ...]
```

The system prompt tells the model to answer **only** from that context, to say so if the answer is missing, and not to retell the code. Qwen3's thinking mode is disabled (`enable_thinking=False`) so the answer is short and does not contain a `<think>` block.

The model runs on the fastest available device and falls back to the CPU automatically:

| Device | When | Precision |
|---|---|---|
| `cuda` | NVIDIA GPU available | float16 |
| `mps` | Apple Silicon GPU available | float16 |
| `cpu` | everything else, e.g. the campus machines | float32 |

---

## Performance analysis

All numbers were measured on the public datasets (100 docs questions, 99 code questions). A source counts as found when a result is in the same file and overlaps the reference span with an IoU of at least 0.05.

### Recall@k (`max_chunk_size = 2000`)

| Dataset | Recall@1 | Recall@3 | **Recall@5** | Recall@10 | Required @5 |
|---|---|---|---|---|---|
| Docs | 0.660 | 0.860 | **0.920** ✅ | 0.950 | 0.80 |
| Code | 0.525 | 0.788 | **0.838** ✅ | 0.889 | 0.50 |

```mermaid
xychart-beta
    title "Docs questions: recall@k"
    x-axis ["@1", "@3", "@5", "@10"]
    y-axis "Recall" 0 --> 1
    bar [0.660, 0.860, 0.920, 0.950]
```

```mermaid
xychart-beta
    title "Code questions: recall@k"
    x-axis ["@1", "@3", "@5", "@10"]
    y-axis "Recall" 0 --> 1
    bar [0.525, 0.788, 0.838, 0.889]
```

### What each improvement contributed

The first version (BM25 over packed 2000-character chunks, no stemming, no stopwords, no context string) reached 0.820 on docs and 0.747 on code. The table shows the recall@5 of the final system and what happens when one improvement is removed again:

| Configuration | Docs @5 | Code @5 |
|---|---|---|
| First version | 0.820 | 0.747 |
| **Final system** | **0.920** | **0.838** |
| without question stopwords | 0.870 | 0.848 |
| without stemming | 0.880 | 0.838 |
| without heading path in the context string | 0.900 | 0.838 |

- **File path in the context string** gave the biggest jump for code (0.747 → 0.848): code questions often name the module (*"the fused batched MoE layer"*), which appears in the file name `fused_batched_moe.py` but not in the function body.
- **Sections + overlapping 1000-character windows** for Markdown, together with stopwords and stemming, took docs from 0.84 to 0.92. Documentation answers are often one short paragraph (10 % of the reference spans are shorter than 190 characters), which gets lost in a 2000-character block.

Things that were tried and **not** kept, because they did not improve recall: tuning BM25's `k1` and `b` (all values between 0.9–1.5 and 0.4–0.9 were within ±2 %), removing near-duplicate results from overlapping windows, adding the table header row to chunks inside long tables, and a hybrid of BM25 with `all-MiniLM-L6-v2` embeddings (embeddings alone: 0.65 docs / 0.44 code, hybrid at best 0.90 docs, at the cost of ~80 s extra indexing time on a laptop CPU).

### Effect of the chunk size

`max_chunk_size` limits the Python chunks directly and the Markdown windows through `min(max_chunk_size, 1000)`.

| `max_chunk_size` | Chunks | Docs @5 | Code @5 | Docs @10 | Code @10 |
|---|---|---|---|---|---|
| **2000** (default) | 14 770 | **0.920** | **0.838** | **0.950** | **0.889** |
| 1000 | 25 554 | 0.920 | 0.768 | 0.950 | 0.859 |
| 500 | 49 219 | 0.910 | 0.768 | 0.950 | 0.869 |

```mermaid
xychart-beta
    title "Code recall@5 by max_chunk_size"
    x-axis ["500", "1000", "2000"]
    y-axis "Recall@5" 0 --> 1
    bar [0.768, 0.768, 0.838]
```

Smaller chunks hurt code. A code question usually needs the whole function: with small chunks, the signature, the docstring and the body end up in different chunks and none of them alone contains enough of the question's words. Docs barely change, because Markdown already uses 1000-character windows by default. The default of 2000 characters gives the best recall.

### Speed

| Operation | Limit | Measured |
|---|---|---|
| Indexing the full corpus | 5 min | ~11 s |
| Retrieval, 199 questions (excluding index loading) | 90 s | < 0.1 s |
| Answer generation | — | a few seconds per question, depending on device |

---

## Bonus: local web API and chat interface

The bonus **Local HTTP API** exposes querying the index and answering questions through a small local web server, so the system can be driven by something other than the CLI: a browser, a script or any other program that can open a WebSocket.

![Chat interface](docs/chat-ui.png)

### Start

```bash
uv run python3 -m uvicorn src.server.server:app
```

The index must exist first (`uv run python3 -m src index`). Open **http://localhost:8000**. The page connects to the server automatically. For development, add `--reload` to restart the server on every code change:

```bash
uv run python3 -m uvicorn src.server.server:app --reload
```

The retriever and the model are loaded **once** when the server starts (the `Loading weights` progress bar), not on every question.

### How it works

```mermaid
sequenceDiagram
    participant B as Browser (frontend/)
    participant S as FastAPI server
    participant R as Retriever (BM25)
    participant G as Generator (Qwen)

    B->>S: GET /  →  index.html, style.css, app.js
    B->>S: open WebSocket /ws
    B->>S: {"prompt": "answer", "query": "...", "k": 5}
    S->>R: search(query, k)
    R-->>S: top-k sources
    S->>G: generate(context, query)  (in a worker thread)
    G-->>S: answer
    S-->>B: {"answer": "...", "sources": [...]}
```

| Route | Type | Purpose |
|---|---|---|
| `/` | HTTP (static files) | Serves the chat interface from `frontend/` |
| `/ws` | WebSocket | Receives questions, returns answers and sources |

### Message format

Request:

```json
{"prompt": "answer", "query": "How do I enable LoRA adapters?", "k": 5}
```

Response:

```json
{
  "answer": "To enable LoRA adapters, ...",
  "sources": [
    {
      "file_path": "data/raw/vllm-0.10.1/docs/features/lora.md",
      "first_character_index": 0,
      "last_character_index": 1874
    }
  ]
}
```

Invalid input never crashes the server or closes the connection. Instead it returns an error message:

```json
{"error": "Query must be a non-empty string."}
```

| Input | Response |
|---|---|
| Not valid JSON | `{"error": "Invalid JSON."}` |
| Unknown `prompt` | `{"error": "Unknown prompt."}` |
| Empty or missing `query` | `{"error": "Query must be a non-empty string."}` |
| `k` ≤ 0 or not an integer | `{"error": "k must be a positive integer."}` |

### Using the API without the browser

The server is not tied to the web page. Any program can send questions, for example this one-liner:

```bash
uv run python3 -c "import asyncio, json, websockets
async def main():
    async with websockets.connect('ws://localhost:8000/ws') as ws:
        await ws.send(json.dumps({'prompt': 'answer', 'query': 'How do I enable LoRA adapters?', 'k': 3}))
        print(json.dumps(json.loads(await ws.recv()), indent=2))
asyncio.run(main())"
```

### Chat interface features

The frontend is plain HTML, CSS and JavaScript, no framework and no build step.

- Chat layout in the style of local LLM interfaces, light and dark mode follow the system setting
- **Live thinking timer** while the model is working (`Thinking… 3.4s`) and the total time above each answer (`Thought for 3.4s`)
- Collapsible list of the **sources** under every answer, with file path and character range
- Code blocks and inline code in answers are rendered; the model output is HTML-escaped first, so it can never inject HTML into the page
- Connection status in the header, automatic reconnect with backoff if the server restarts
- Enter sends, Shift+Enter adds a new line, suggestion buttons for a first question

### Bonus design decisions

| Decision | Why |
|---|---|
| **FastAPI** | Built on pydantic, so the existing models (`MinimalSource` ...) serialize directly |
| **WebSocket instead of request/response** | One open connection for a whole chat session, the browser gets the answer the moment it is ready |
| **Generation in a worker thread** (`asyncio.to_thread`) | Qwen blocks for several seconds. Running it in the event loop would freeze the server and the WebSocket could not answer its keep-alive pings, so the connection would drop in the middle of an answer |
| **Server serves the frontend** | One command starts everything, no second web server needed. `/ws` is registered before the static mount so it is not shadowed |
| **Same `Retriever` and `Generator` as the CLI** | No duplicated logic, CLI and web always give the same results |
| **Device fallback** | Uses the GPU on Mac (`mps`) or NVIDIA (`cuda`) when available, but still runs on a CPU-only campus machine as required by the subject |

---

## Design decisions

| Decision | Why |
|---|---|
| **BM25 instead of TF-IDF** | BM25 saturates term frequency and normalises for chunk length. Both matter here because chunk sizes vary a lot between a short constant block and a 2000-character class |
| **`bm25s` library** | Fast, can save and load the index, accepts pre-tokenized input so the custom tokenizer can be used |
| **Store positions, cut text at the end** | The grader only compares `file_path` and character ranges. Keeping `(start, end)` everywhere and slicing the text last makes it impossible for indices and text to drift apart |
| **Relative paths** | Paths are stored as `data/raw/vllm-0.10.1/...` exactly as the grader expects. `project_root` is only prepended when a file has to be opened |
| **One shared packing pipeline** | `pack_units`, `split_by_lines` and `split_oversized` only work with `(start, end)` pairs and don't know the file type. Python and Markdown only differ in how units are found |
| **`markdown-it-py` for headings** | Correctly ignores `#` inside code blocks, which are very common in the vLLM docs |
| **Different chunk sizes for code and docs** | Code questions need a whole function (2000 characters), docs questions usually point at one paragraph (1000-character windows) |
| **Overlapping windows for long sections** | A passage on a chunk border is otherwise split in half; with 50 % overlap it is always complete in one window |
| **Context string next to the text** | File path and heading titles are searchable without changing `first_character_index` / `last_character_index`, so the returned ranges still match the file exactly |
| **Stopwords only in questions** | Removing them from the chunks too would change the BM25 length normalisation for no gain; in questions they only add noise |
| **Own light stemmer instead of a library** | A dozen suffix rules are enough for English documentation and add no dependency |
| **No embeddings in the final system** | Tested `all-MiniLM-L6-v2` alone and as a hybrid with BM25: not better than the improved BM25, but slower indexing and an extra model download |
| **Only `.py`, `.md`, `.txt`** | All reference sources in the public datasets are in these file types. Indexing `.json`, `.cu`, `.yaml` etc. would only add noise |
| **Keeping `tests/` in the index** | Tested with and without the `tests/` folder: docs @5 stayed at 0.820, code @5 went from 0.747 to 0.737. No clear gain, so the corpus stays complete |
| **Retriever and generator separated** | Search commands never load the 1.2 GB model, answer commands load it exactly once |
| **Only 5 sources in the prompt** | `k = 10` sources would mean roughly 5000–6000 tokens. The small model gets slower and loses focus with that much context |
| **pydantic for all exchanged data** | Inputs are validated on load, so a malformed JSON file produces a clear error instead of a crash deep in the pipeline |

---

## Challenges faced

| Problem | Solution |
|---|---|
| **Character indices.** It was unclear whether whitespace counts and how line numbers from `ast` map to character positions | Every character counts, including `\n`. A list of line start offsets (built with a running sum over `splitlines(keepends=True)`) converts line numbers to character positions in O(1) |
| **Decorators got lost.** `ast` reports the `def` line, not the `@decorator` line above it | Use the line of the first entry in `decorator_list` as the start |
| **Gaps between functions.** Using `end_lineno` dropped blank lines and comments between nodes | A unit always runs to the start of the next node, so units cover the file without gaps |
| **Absolute paths.** The first version stored paths like `/Users/.../data/raw/...`, which would have given 0 % recall | `Path(file_path).relative_to(project_root).as_posix()` |
| **Duplicate tokens.** One-part words like `What` were added twice (as full word and as part), doubling the weight of useless words | Only add the full word when it consists of more than one part |
| **`__` as a token.** `re.split(r"(_+)")` kept the separators, so `__init__` produced `__` tokens | Split without a capturing group: `re.split(r"_+")` |
| **`make run` broke questions.** `make` drops quotes and treats `--k` as its own `--keep-going` option | Pass all arguments through one variable: `make run ARGS='...'` |
| **Docs recall stuck at 0.82.** Short documentation answers were hidden inside packed 2000-character blocks, the common path prefix `data/raw/vllm-0.10.1/` added the word `data` to every chunk, and filler words like `how do you` dominated short questions | Markdown chunked by section with overlapping 1000-character windows, file path (without the common prefix) and heading titles indexed as context, question stopwords, light stemming. Every change was measured on its own (see [Performance analysis](#performance-analysis)) |
| **CLI option names differed from the subject.** `evaluate` used `--student_answer_path` / `--solution_path` and `answer_dataset` used `--student_search_results` | Renamed to `--student_search_results_path` and `--dataset_path` exactly as required, so the reference scripts can call them |
| **The model was loaded for every question.** | A dedicated `Generator` class that loads Qwen once |
| **Answers described the code instead of answering.** The question was not passed to the model, and only the last chunk reached the prompt | Collect all chunk texts, label them with their source, put the question after the context in a single user message |
| **Web server returned `500 Internal Server Error`.** `create_app()` returned `None` because `return app` was indented inside the WebSocket handler | Moved `return app` and the static mount back to function level |
| **WebSocket connections were rejected.** uvicorn had no WebSocket library installed | `uv add "uvicorn[standard]"`, which brings `websockets` |
| **mypy errors from `transformers`.** Its type hints for `generate()` and `.to()` are wrong | The loaded model is typed as `Any`, which is the usual fix for incorrect third-party type hints |

---

## Project structure

```text
RAG-against-the-machine/
├── Makefile
├── README.md
├── pyproject.toml
├── uv.lock
├── docs/
│   └── chat-ui.png           # screenshot for this README
├── frontend/                 # bonus: browser chat interface
│   ├── index.html
│   ├── style.css
│   └── app.js
├── src/
│   ├── __init__.py
│   ├── __main__.py           # CLI (Python Fire) + evaluation
│   ├── models.py             # pydantic models
│   ├── python_indexing.py    # Python chunking + shared packing helpers
│   ├── markdown_indexing.py  # Markdown / text chunking
│   ├── tokenizer.py          # tokenizer for BM25
│   ├── retriever.py          # BM25 search
│   ├── generator.py          # Qwen answer generation
│   └── server/
│       └── server.py         # bonus: FastAPI web server
└── data/
    ├── raw/                  # vLLM repository (not committed)
    ├── processed/            # index created by `index` (not committed)
    ├── datasets/
    │   ├── AnsweredQuestions/
    │   └── UnansweredQuestions/
    └── output/               # search and answer results (not committed)
```

---

## Resources

### References

- Lewis et al., [*Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*](https://arxiv.org/abs/2005.11401), 2020. The paper that introduced RAG
- Robertson & Zaragoza, [*The Probabilistic Relevance Framework: BM25 and Beyond*](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf), 2009. Background and derivation of BM25
- Manning, Raghavan & Schütze, [*Introduction to Information Retrieval*](https://nlp.stanford.edu/IR-book/), chapters 6 and 11. TF-IDF, BM25 and evaluation metrics
- [`bm25s` documentation](https://github.com/xhluca/bm25s)
- [Python `ast` module](https://docs.python.org/3/library/ast.html)
- [`markdown-it-py` documentation](https://markdown-it-py.readthedocs.io/)
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Hugging Face Transformers: text generation](https://huggingface.co/docs/transformers/main/en/llm_tutorial)
- [pydantic documentation](https://docs.pydantic.dev/)
- [FastAPI: WebSockets](https://fastapi.tiangolo.com/advanced/websockets/) and [static files](https://fastapi.tiangolo.com/tutorial/static-files/)
- [MDN: The WebSocket API](https://developer.mozilla.org/en-US/docs/Web/API/WebSockets_API)
- [Python Fire](https://github.com/google/python-fire), [tqdm](https://tqdm.github.io/), [uv](https://docs.astral.sh/uv/), [uvicorn](https://www.uvicorn.org/)

### Use of AI

Claude (Anthropic) was used throughout the project as a tutor and reviewer, not as a code generator for whole components. Concretely:

- **Understanding concepts:** explanations of RAG, BM25, IoU, recall@k, the `ast` module, regular expressions for `CamelCase` splitting, how chat templates work for Qwen, and the difference between REST, WebSockets and other API styles.
- **Planning:** breaking the project into small steps (line offsets → units → packing → oversized units → indexer → tokenizer → BM25 → search → evaluate → answer).
- **Code review and debugging:** finding bugs such as an infinite loop, a `return` inside a loop, absolute file paths, duplicate tokens, a wrong IoU union and a wrongly indented `return app` in the web server, and explaining why they happened.
- **Unit tests:** most of the pytest tests for the chunking functions were written with AI help and used to verify my own implementations.
- **Bonus frontend:** the CSS of the chat interface were written with AI assistance based on my design requirements (layout, header), then reviewed and adjusted by me.
- **Documentation:** Drafting this README.

Every piece of AI-assisted code was read, tested and adapted until I could explain it.