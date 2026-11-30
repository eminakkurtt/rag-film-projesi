import os
import time

import faiss
import pandas as pd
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

# Bilerek bir "iyi eşleşen" ve bir "zor/eşleşmeyen" soru koyuyoruz,
# faithfulness kontrolünü gerçekten zorlasın diye.
TEST_QUESTIONS = [
    "a boy discovers he is a wizard and attends a magical school",
    "a ship sinks on its maiden voyage after hitting an iceberg",
    "a hacker fights against machines",
    "robots take over the world",
]

print("Model ve index yükleniyor...")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
index = faiss.read_index("index/movies.index")
metadata = pd.read_pickle("index/metadata.pkl")


def generate_with_retry(prompt, retries=3, delay=5):
    for attempt in range(1, retries + 1):
        try:
            return client.models.generate_content(model=MODEL, contents=prompt).text
        except Exception as e:
            print(f"  (deneme {attempt}/{retries} başarısız: {e})")
            if attempt == retries:
                raise
            time.sleep(delay)


def retrieve(question):
    query_vector = embed_model.encode([question], normalize_embeddings=True)
    _, indices = index.search(query_vector, k=TOP_K)
    return metadata.iloc[indices[0]]


def build_context(results):
    return "\n\n".join(
        f"{i+1}. {row['Title']} ({row['Genre']})\n{row['Plot'][:600]}"
        for i, (_, row) in enumerate(results.iterrows())
    )


def ask_rag(question, context):
    prompt = f"""Aşağıda bir film veritabanından çekilmiş {TOP_K} film özeti var:

{context}

Kullanıcının sorusu: "{question}"

Yalnızca yukarıdaki film özetlerine dayanarak cevap ver. Listede soruyla ilgisiz
olanları görmezden gel. Hangi filmin/filmlerin en uygun olduğunu söyle ve nedenini
kısaca açıkla. Yukarıdaki özetlerde cevap yoksa bunu açıkça belirt, tahmin etme."""
    return generate_with_retry(prompt)


def judge(question, context, answer):
    judge_prompt = f"""Sen bir RAG sistemini denetleyen bağımsız bir hakemsin.

BAĞLAM (RAG sistemine verilen kaynak bilgi):
{context}

SORU: "{question}"

SİSTEMİN CEVABI: "{answer}"

İki şeyi değerlendir ve SADECE şu formatta cevap ver (başka hiçbir şey yazma):
FAITHFUL: YES veya NO   (cevap SADECE yukarıdaki bağlamdaki bilgiyi mi kullanıyor, yoksa bağlamda olmayan bir bilgi mi ekliyor?)
RELEVANT: YES veya NO   (cevap, sorulan soruyu gerçekten ele alıyor mu?)
"""
    return generate_with_retry(judge_prompt)


def parse_verdict(verdict_text):
    upper = verdict_text.upper()
    faithful = "FAITHFUL: YES" in upper
    relevant = "RELEVANT: YES" in upper
    return faithful, relevant


faithful_count = 0
relevant_count = 0

for question in TEST_QUESTIONS:
    results = retrieve(question)
    context = build_context(results)
    answer = ask_rag(question, context)
    verdict_text = judge(question, context, answer)
    faithful, relevant = parse_verdict(verdict_text)

    faithful_count += faithful
    relevant_count += relevant

    print(f"\nSORU: {question}")
    print(f"CEVAP: {answer[:250]}...")
    print(f"HAKEM KARARI -> Faithful: {faithful} | Relevant: {relevant}")

n = len(TEST_QUESTIONS)
print("\n--- SONUÇ ---")
print(f"Faithfulness: {faithful_count}/{n}")
print(f"Relevancy: {relevant_count}/{n}")
