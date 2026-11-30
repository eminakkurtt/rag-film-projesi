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
    http_options=types.HttpOptions(timeout=30_000),  # 30 sn içinde cevap gelmezse net bir hata ver
)

print("Model ve index yükleniyor...")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
index = faiss.read_index("index/movies.index")
metadata = pd.read_pickle("index/metadata.pkl")

TOP_K = 5
MODEL = "gemini-3.5-flash"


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


print("Hazır! Bir soru sor (İngilizce sorular daha iyi çalışır).")

while True:
    question = input("\nSoru (çıkmak için 'q'): ")
    if question.lower() == "q":
        break

    results = retrieve(question)
    prompt = build_prompt(question, results)

    answer = generate_with_retry(prompt)
    print("\n--- Gemini'nin cevabı ---")
    print(answer)
