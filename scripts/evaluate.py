import faiss
import pandas as pd
from sentence_transformers import SentenceTransformer

TOP_K = 5

# Her sorunun cevabının hangi filme işaret ettiğini BİZ biliyoruz — bu "ground truth".
TEST_SET = [
    {"question": "a boy discovers he is a wizard and attends a magical school", "expected": "harry potter"},
    {"question": "a ship sinks on its maiden voyage after hitting an iceberg", "expected": "titanic"},
    {"question": "dinosaurs are brought back to life in a theme park", "expected": "jurassic park"},
    {"question": "a mafia family in new york struggles for power", "expected": "godfather"},
    {"question": "toys secretly come to life when no humans are around", "expected": "toy story"},
]

print("Model ve index yükleniyor...")
model = SentenceTransformer("all-MiniLM-L6-v2")
index = faiss.read_index("index/movies.index")
metadata = pd.read_pickle("index/metadata.pkl")

hits = 0
reciprocal_ranks = []

for case in TEST_SET:
    query_vector = model.encode([case["question"]], normalize_embeddings=True)
    _, indices = index.search(query_vector, k=TOP_K)
    titles = [metadata.iloc[idx]["Title"].lower() for idx in indices[0]]

    rank = next((i + 1 for i, title in enumerate(titles) if case["expected"] in title), None)
    hit = rank is not None
    hits += hit
    reciprocal_ranks.append(1 / rank if hit else 0)

    status = f"BULUNDU (sıra: {rank})" if hit else "BULUNAMADI"
    print(f"\n[{status}] \"{case['question']}\"")
    print(f"  beklenen: '{case['expected']}' | ilk {TOP_K} sonuç: {titles}")

hit_rate = hits / len(TEST_SET)
mrr = sum(reciprocal_ranks) / len(TEST_SET)

print(f"\n--- SONUÇ ---")
print(f"Hit Rate@{TOP_K}: {hit_rate:.2f}  ({hits}/{len(TEST_SET)} doğru)")
print(f"MRR: {mrr:.2f}")
