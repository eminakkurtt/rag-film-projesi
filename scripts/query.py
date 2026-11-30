import faiss
import pandas as pd
from sentence_transformers import SentenceTransformer

print("Model ve index yükleniyor...")
model = SentenceTransformer("all-MiniLM-L6-v2")
index = faiss.read_index("index/movies.index")
metadata = pd.read_pickle("index/metadata.pkl")

print("Hazır! Film konusu/temasıyla ilgili bir şey sor (İngilizce sorular daha iyi çalışır).")

while True:
    query = input("\nSoru (çıkmak için 'q'): ")
    if query.lower() == "q":
        break

    query_vector = model.encode([query], normalize_embeddings=True)
    scores, indices = index.search(query_vector, k=5)

    for score, idx in zip(scores[0], indices[0]):
        row = metadata.iloc[idx]
        print(f"\n[benzerlik: {score:.3f}] {row['Title']}  ({row['Genre']})")
        print(row["Plot"][:300] + "...")
