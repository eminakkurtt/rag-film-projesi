import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss

print("1) CSV okunuyor...")
df = pd.read_csv("data/wiki_movie_plots_deduped.csv")
df = df.dropna(subset=["Plot", "Title"]).reset_index(drop=True)
print(f"   {len(df)} film bulundu.")

# RAG'da her chunk'ı modele biraz bağlam vererek besleriz: sadece plot değil, başlığı da ekliyoruz.
texts = (df["Title"] + ". " + df["Plot"]).tolist()

print("2) Embedding modeli yükleniyor (ilk çalıştırmada modeli indirir)...")
model = SentenceTransformer("all-MiniLM-L6-v2")

print(f"3) {len(texts)} film özeti embedding'e çevriliyor (bu birkaç dakika sürebilir)...")
embeddings = model.encode(
    texts,
    batch_size=64,
    show_progress_bar=True,
    normalize_embeddings=True,  # normalize edilmiş vektörlerde "inner product" = "cosine similarity"
)

print("4) FAISS index oluşturuluyor...")
dimension = embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(embeddings)

print("5) Index ve metadata diske kaydediliyor...")
faiss.write_index(index, "index/movies.index")
df[["Title", "Genre", "Plot"]].to_pickle("index/metadata.pkl")

print("Tamamlandı! index/movies.index ve index/metadata.pkl oluşturuldu.")
