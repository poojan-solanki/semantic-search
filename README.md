# 📄 Offline PDF Semantic Search

A fully offline semantic search system for PDF files using local embedding models (Gemma / Llama.cpp) and vector databases (ChromaDB or Weaviate).
This tool indexes PDF documents into vector embeddings and allows fast, semantic similarity search.

---

## 🚀 Features

* 🔍 **Semantic search** across your PDF library
* 📚 **Offline embeddings** using:

  * Gemma Embeddings (`google/embeddinggemma-300m`)
  * Llama.cpp Embeddings (via local server)
* 🧩 **Pluggable vector databases**:

  * ChromaDB (default)
  * Weaviate (optional)
* 📑 Automatic PDF text extraction + chunking
* 🏎 Fast indexing with batching
* 🖥 Runs on **CPU or CUDA GPU**
* 🛠 Interactive mode for continuous querying

---

## 📦 Project Structure

```
.
├── abstract_class/
│   ├── embedding_model.py
│   └── vector_database.py
├── embeddings/
│   ├── gemma_embedder.py
│   └── llamacpp_gemma_embedder.py
├── vector_database/
│   ├── chroma_vectordb.py
│   └── weaviate_vectordb.py
├── processing/
│   └── document_processing.py
├── search/
│   └── semantic_search.py
└── main.py  ← (Your entry point)
```

---

## 🛠 Installation

### 1. Clone the repository:

```bash
git clone https://github.com/poojan-solanki/semantic-search.git
cd semantic-search
```

### 2. Install dependencies:

```bash
pip install -r requirements.txt
```

### 3. Llama.cpp embedding server

This project **requires** a running **Llama.cpp embedding server**, because embeddings are generated using `LlamacppEmbeddings`.

- ### Install/Build Llama.cpp

    Official GitHub repository:
    **[https://github.com/ggerganov/llama.cpp](https://github.com/ggerganov/llama.cpp)**


    If build from source go to:
    ```
    <your llama.cpp folder path>/build/bin
    ```

---

- ### Download an Embedding Model from Hugging Face amd start the server.

    You need a model that supports **embeddings** (GGUF format).

    Example ([Embedding Gemma](https://huggingface.co/ggml-org/embeddinggemma-300M-GGUF)):

    ```
    llama-server -hf ggml-org/embeddinggemma-300M-GGUF --embeddings
    ```

    You can download any other embedding model of you choice in `.gguf` format.

    Check for the below line and note the port:
    ```
    main: server is listening on http://127.0.0.1:40761 - starting the main loop

    ```
---



- ### Verify the Server Is Running

    Visit:

    ```
    http://127.0.0.1:<your port>/
    ```

    You should see something like:

    ```
    llama.cpp server running
    ```

## ⚙️ Usage

### **Index PDFs**

```bash
python main.py --pdf ./pdf/ --port <llama.cpp port> --index
```

### **Run Search Query**

```bash
python main.py --pdf ./pdf/ --port 40761 --search "quantum computing basics"
```

### **Interactive Mode**

Just run:

```bash
python main.py --pdf ./pdf/ --port 40761
```

You will get:

```
INIT: chunk_size=300, overlap=100
PDF Semantic Search - Interactive Mode (Offline)
Type 'quit' to exit

Enter search query:
```
### **Force reindex vector database**
```
python main.py --pdf ./pdf/ --port <llama.cpp port> --index --force-reindex
```
---

## ⚙️ Command Line Arguments

| Argument             | Description                            |
| -------------------- | -------------------------------------- |
| `--pdf-folder`       | Folder containing PDF files (required) |
| `--gemma-model-path` | Local path to Gemma embedding model    |
| `--db-path`          | Folder for ChromaDB vector store       |
| `--device`           | `cpu` or `cuda`                        |
| `--index`            | Index all PDF files                    |
| `--force-reindex`    | Reindex even if DB already exists      |
| `--search`           | Search query string                    |
| `--top-k`            | Number of results to return            |
| `--chunk-size`       | Chunk size when splitting text         |
| `--chunk-overlap`    | Overlap between chunks                 |
| `--batch-size`       | Batch size for embeddings              |

---

## 🧠 How It Works

1. PDFs are loaded and converted to text
2. Text is split into overlapping chunks
3. Each chunk is embedded using:

   * Gemma
   * or Llama.cpp
4. Embeddings are stored in a vector DB
5. For searching:

   * Query is embedded
   * Similarity search returns best matching chunks
6. Relevant PDF locations & previews are shown

---

## 📝 Notes

* Telemetry for ChromaDB and Transformers is disabled for full offline usage.
* Llama.cpp embeddings require a running HTTP endpoint.
* Gemma model must be downloaded locally if not using the default.

---

## 🤝 Contributing

Pull requests, issues, and suggestions are welcome!
