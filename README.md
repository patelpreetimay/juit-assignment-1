# AI RAG App – PDF Question Answering

A minimal **Retrieval-Augmented Generation** (RAG) app that:
- Uploads one or more PDFs
- Extracts and chunks text
- Builds embeddings with `sentence-transformers` (`all-MiniLM-L6-v2`)
- Indexes with **FAISS**
- Answers queries using retrieved context
- Optionally uses OpenAI for generation if `OPENAI_API_KEY` is provided

## How to Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Using OpenAI (Optional)
Set the environment variable before running:
```bash
# Windows (PowerShell)
$env:OPENAI_API_KEY="sk-..."
# macOS/Linux
export OPENAI_API_KEY="sk-..."
```
If the key is set, the app will generate natural language answers. Otherwise it shows the most relevant passages (extractive mode).

## Files Saved
- `storage/index.faiss` – FAISS index
- `storage/meta.json` – metadata for chunks

## Notes
- For large PDFs, ingestion can take time; keep Streamlit session open.
- You can delete/rebuild the index anytime via the sidebar action.
