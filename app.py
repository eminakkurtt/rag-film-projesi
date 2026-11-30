import os
import time

import faiss
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer

load_dotenv()
client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"],
    http_options=types.HttpOptions(timeout=30_000),
)

TOP_K = 5
MODEL = "gemini-3.5-flash"


@st.cache_resource
def load_resources():
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    index = faiss.read_index("index/movies.index")
    metadata = pd.read_pickle("index/metadata.pkl")
    return embed_model, index, metadata


embed_model, index, metadata = load_resources()


def generate_with_retry(prompt, retries=3, delay=5):
    for attempt in range(1, retries + 1):
        try:
            return client.models.generate_content(model=MODEL, contents=prompt).text
        except Exception as e:
            if attempt == retries:
                raise
            st.toast(f"Deneme {attempt}/{retries} başarısız, tekrar deneniyor...")
            time.sleep(delay)


def retrieve(question):
    query_vector = embed_model.encode([question], normalize_embeddings=True)
    _, indices = index.search(query_vector, k=TOP_K)
    return metadata.iloc[indices[0]]


def build_prompt(question, results):
    context = "\n\n".join(
        f"{i+1}. {row['Title']} ({row['Genre']})\n{row['Plot'][:600]}"
        for i, (_, row) in enumerate(results.iterrows())
    )
    return f"""Aşağıda bir film veritabanından çekilmiş {TOP_K} film özeti var:

{context}

Kullanıcının sorusu: "{question}"

Yalnızca yukarıdaki film özetlerine dayanarak cevap ver. Listede soruyla ilgisiz
olanları görmezden gel. Hangi filmin/filmlerin en uygun olduğunu söyle ve nedenini
kısaca açıkla. Yukarıdaki özetlerde cevap yoksa bunu açıkça belirt, tahmin etme."""


st.title("Film RAG Asistanı")
question = st.text_input("Bir film teması/konusu sor (İngilizce daha iyi çalışır):")

if question:
    with st.spinner("Aranıyor ve cevap üretiliyor..."):
        results = retrieve(question)
        prompt = build_prompt(question, results)
        answer = generate_with_retry(prompt)

    st.subheader("Gemini'nin cevabı")
    st.write(answer)

    st.subheader("Bulunan filmler (retrieval)")
    for _, row in results.iterrows():
        st.markdown(f"**{row['Title']}** ({row['Genre']})")
        st.write(row["Plot"][:300] + "...")
