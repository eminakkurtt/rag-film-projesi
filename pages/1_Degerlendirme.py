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

RETRIEVAL_TEST_SET = [
    {"question": "a boy discovers he is a wizard and attends a magical school", "expected": "harry potter"},
    {"question": "a ship sinks on its maiden voyage after hitting an iceberg", "expected": "titanic"},
    {"question": "dinosaurs are brought back to life in a theme park", "expected": "jurassic park"},
    {"question": "a mafia family in new york struggles for power", "expected": "godfather"},
    {"question": "toys secretly come to life when no humans are around", "expected": "toy story"},
]

GENERATION_TEST_QUESTIONS = [
    "a boy discovers he is a wizard and attends a magical school",
    "a ship sinks on its maiden voyage after hitting an iceberg",
    "a hacker fights against machines",
    "robots take over the world",
]


@st.cache_resource
def load_resources():
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    index = faiss.read_index("index/movies.index")
    metadata = pd.read_pickle("index/metadata.pkl")
    return embed_model, index, metadata


embed_model, index, metadata = load_resources()


def retrieve(question):
    query_vector = embed_model.encode([question], normalize_embeddings=True)
    _, indices = index.search(query_vector, k=TOP_K)
    return metadata.iloc[indices[0]]


def build_context(results):
    return "\n\n".join(
        f"{i+1}. {row['Title']} ({row['Genre']})\n{row['Plot'][:600]}"
        for i, (_, row) in enumerate(results.iterrows())
    )


def build_prompt(question, context):
    return f"""Aşağıda bir film veritabanından çekilmiş {TOP_K} film özeti var:

{context}

Kullanıcının sorusu: "{question}"

Yalnızca yukarıdaki film özetlerine dayanarak cevap ver. Listede soruyla ilgisiz
olanları görmezden gel. Hangi filmin/filmlerin en uygun olduğunu söyle ve nedenini
kısaca açıkla. Yukarıdaki özetlerde cevap yoksa bunu açıkça belirt, tahmin etme."""


def generate_with_retry(prompt, retries=3, delay=5):
    for attempt in range(1, retries + 1):
        try:
            return client.models.generate_content(model=MODEL, contents=prompt).text
        except Exception as e:
            if attempt == retries:
                raise
            st.toast(f"Deneme {attempt}/{retries} başarısız, tekrar deneniyor...")
            time.sleep(delay)


def ask_rag(question):
    results = retrieve(question)
    context = build_context(results)
    prompt = build_prompt(question, context)
    answer = generate_with_retry(prompt)
    return results, context, answer


def judge(question, context, answer):
    judge_prompt = f"""Sen bir RAG sistemini denetleyen bağımsız bir hakemsin.

BAĞLAM (RAG sistemine verilen kaynak bilgi):
{context}

SORU: "{question}"

SİSTEMİN CEVABI: "{answer}"

İki şeyi değerlendir ve SADECE şu formatta cevap ver (başka hiçbir şey yazma):
FAITHFUL: YES veya NO
RELEVANT: YES veya NO
"""
    text = generate_with_retry(judge_prompt)
    upper = text.upper()
    return "FAITHFUL: YES" in upper, "RELEVANT: YES" in upper


st.title("RAG Değerlendirme Dashboard'u")

st.header("1) Retrieval Değerlendirmesi — Hit Rate@5 / MRR")
st.caption("Ücretsiz: sadece embedding + FAISS kullanır, LLM çağrısı yapmaz.")

if st.button("Retrieval değerlendirmesini çalıştır"):
    rows = []
    hits = 0
    reciprocal_ranks = []

    for case in RETRIEVAL_TEST_SET:
        results = retrieve(case["question"])
        titles = [t.lower() for t in results["Title"].tolist()]
        rank = next((i + 1 for i, t in enumerate(titles) if case["expected"] in t), None)
        hit = rank is not None
        hits += hit
        reciprocal_ranks.append(1 / rank if hit else 0)
        rows.append(
            {
                "Soru": case["question"],
                "Beklenen": case["expected"],
                "Bulundu mu": "✅" if hit else "❌",
                "Sıra": str(rank) if hit else "-",
            }
        )

    st.dataframe(pd.DataFrame(rows), use_container_width=True)

    col1, col2 = st.columns(2)
    col1.metric("Hit Rate@5", f"{hits}/{len(RETRIEVAL_TEST_SET)}")
    col2.metric("MRR", f"{sum(reciprocal_ranks) / len(RETRIEVAL_TEST_SET):.2f}")

st.divider()

st.header("2) Generation Değerlendirmesi — LLM-as-judge")
st.caption(
    "Her soru için 2 Gemini çağrısı yapar (cevap üretme + hakemlik) — küçük bir API "
    "maliyeti oluşturur. Not: hakem de aynı model olduğu için kendi cevabına karşı "
    "biraz yumuşak davranabilir (self-evaluation bias)."
)

if st.button("Generation değerlendirmesini çalıştır"):
    rows = []
    faithful_count = 0
    relevant_count = 0

    progress = st.progress(0.0)
    for i, q in enumerate(GENERATION_TEST_QUESTIONS):
        _, context, answer = ask_rag(q)
        faithful, relevant = judge(q, context, answer)
        faithful_count += faithful
        relevant_count += relevant
        rows.append(
            {
                "Soru": q,
                "Cevap (kısaltılmış)": answer[:120] + "...",
                "Faithful": "✅" if faithful else "❌",
                "Relevant": "✅" if relevant else "❌",
            }
        )
        progress.progress((i + 1) / len(GENERATION_TEST_QUESTIONS))

    st.dataframe(pd.DataFrame(rows), use_container_width=True)

    col1, col2 = st.columns(2)
    n = len(GENERATION_TEST_QUESTIONS)
    col1.metric("Faithfulness", f"{faithful_count}/{n}")
    col2.metric("Relevancy", f"{relevant_count}/{n}")
