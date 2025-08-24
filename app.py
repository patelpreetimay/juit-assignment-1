import os
import json
import time
from pathlib import Path

import streamlit as st
import fitz  # PyMuPDF
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer
import faiss

# Optional OpenAI for generation
OPENAI_KEY = os.getenv('OPENAI_API_KEY')
try:
    from openai import OpenAI
    openai_client = OpenAI(api_key=OPENAI_KEY) if OPENAI_KEY else None
except Exception:
    openai_client = None

st.set_page_config(page_title='PDF RAG – JUIT', page_icon='📄', layout='wide')
st.title('📄 PDF Question Answering (RAG) – JUIT Starter')

INDEX_DIR = Path(__file__).parent / 'storage'
INDEX_PATH = INDEX_DIR / 'index.faiss'
META_PATH = INDEX_DIR / 'meta.json'
MODEL_NAME = 'sentence-transformers/all-MiniLM-L6-v2'

@st.cache_resource(show_spinner=False)
def load_model():
    return SentenceTransformer(MODEL_NAME)

def extract_text_from_pdf(file):
    '''Returns list of dicts: {'file': name, 'page': pno, 'text': text}'''
    doc = fitz.open(stream=file.read(), filetype='pdf')
    rows = []
    for pno, page in enumerate(doc):
        text = page.get_text('text')
        rows.append({'file': file.name, 'page': pno + 1, 'text': text})
    return rows

def chunk_text(text, max_chars=700, overlap=120):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        chunks.append(text[start:end])
        start = end - overlap
        if start < 0:
            start = 0
    return chunks

def build_index(rows, model: SentenceTransformer):
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    texts, metas = [], []
    for r in rows:
        for ch in chunk_text(r['text']):
            if ch.strip():
                texts.append(ch.strip())
                metas.append({'file': r['file'], 'page': r['page']})

    st.info(f'Total chunks: {len(texts)}')
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype('float32'))
    faiss.write_index(index, str(INDEX_PATH))
    with open(META_PATH, 'w', encoding='utf-8') as f:
        json.dump({'texts': texts, 'metas': metas}, f, ensure_ascii=False)

def load_index():
    if not INDEX_PATH.exists() or not META_PATH.exists():
        return None, None
    index = faiss.read_index(str(INDEX_PATH))
    meta = json.loads(Path(META_PATH).read_text(encoding='utf-8'))
    return index, meta

def search(query, k=5):
    model = load_model()
    index, meta = load_index()
    if index is None:
        st.error('Index not found. Please upload PDFs and build the index first.')
        st.stop()
    q_emb = model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype('float32')
    scores, idxs = index.search(q_emb, k)
    results = []
    for score, idx in zip(scores[0], idxs[0]):
        if idx == -1:
            continue
        results.append({
            'score': float(score),
            'text': meta['texts'][idx],
            'meta': meta['metas'][idx],
        })
    return results

def generate_answer(query, contexts):
    '''Uses OpenAI if available; otherwise returns an extractive-style answer.'''
    joined = '\\n\\n'.join([f"[{c['meta']['file']} p.{c['meta']['page']}] {c['text']}" for c in contexts])
    if openai_client:
        prompt = f"You are a helpful assistant. Answer the user's question using ONLY the context.\\n\\nContext:\\n{joined}\\n\\nQuestion: {query}\\nAnswer:"
        try:
            resp = openai_client.chat.completions.create(
                model='gpt-4o-mini',
                messages=[{'role': 'user', 'content': prompt}],
                temperature=0.2,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            return f'(OpenAI fallback) Relevant passages:\\n\\n{joined}'
    else:
        # Extractive fallback
        return f'(No API key) Relevant passages:\\n\\n{joined}'

with st.sidebar:
    st.header('Ingestion')
    uploaded = st.file_uploader('Upload one or more PDFs', type=['pdf'], accept_multiple_files=True)
    if st.button('Build / Rebuild Index', type='primary', disabled=not uploaded):
        rows = []
        for f in uploaded:
            rows.extend(extract_text_from_pdf(f))
        with st.spinner('Building embeddings & FAISS index...'):
            build_index(rows, load_model())
        st.success('Index built successfully!')

    if st.button('Clear Index'):
        try:
            if INDEX_PATH.exists(): INDEX_PATH.unlink()
            if META_PATH.exists(): META_PATH.unlink()
            st.success('Index cleared.')
        except Exception as e:
            st.error(f'Could not clear index: {e}')

st.subheader('Ask Questions')
query = st.text_input('Enter your question')
top_k = st.slider('Top K contexts', 3, 10, 5)

if st.button('Ask', disabled=not query):
    with st.spinner('Searching...'):
        results = search(query, k=top_k)
    st.caption('Top matches')
    for r in results:
        with st.expander(f"{r['meta']['file']} p.{r['meta']['page']}  •  score={r['score']:.3f}"):
            st.write(r['text'])

    st.markdown('---')
    with st.spinner('Generating answer...'):
        answer = generate_answer(query, results)
    st.subheader('Answer')
    st.write(answer)
