# RAG Rehberi — Sıfırdan Öğrenme Şablonu

Bu dosya, bu projede öğrendiğin RAG (Retrieval-Augmented Generation) kavramlarının
başvurabileceğin, kalıcı bir özeti. Her yeni RAG projesinde aynı şablonu takip edebilirsin.

## 1. RAG nedir? (Tek cümlede)

> Bir soruyu LLM'e sormadan önce, önce "ilgili bilgiyi bul", sonra o bilgiyle birlikte
> soruyu sor. Böylece LLM kendi ezberinde olmayan / güncel / özel bilgilerle de cevap verebilir.

### Genel pipeline (her RAG projesinde aynı iskelet)

```
[Ham veri]  →  [Chunk'lama]  →  [Embedding]  →  [Vector Index]
                                                        │
[Kullanıcı sorusu] → [Embedding] → [Index'te arama] ───┘
                                        │
                              [En ilgili N chunk]
                                        │
                        (opsiyonel) [LLM'e ver → cevap üret]
```

Bu projede şu an **üst satır + arama** kısmını yapıyoruz (Retrieval). "Opsiyonel" kısmı
(Generation) bilerek atladık — istersen ileride ekleriz.

## 2. Kavram Sözlüğü

| Terim | Ne demek | Bizim projede karşılığı |
|---|---|---|
| **Chunk** | Aranabilir en küçük metin birimi | Her film = 1 chunk (`Title + Plot`) |
| **Embedding** | Metni anlamını temsil eden bir sayı listesine (vektöre) çevirme | `all-MiniLM-L6-v2` modeli, 384 sayı/film |
| **Embedding modeli** | Metni vektöre çeviren (önceden eğitilmiş) sinir ağı | `sentence-transformers` kütüphanesi |
| **Vector space (vektör uzayı)** | Tüm embedding'lerin yaşadığı çok boyutlu "harita" | 384 boyutlu uzay |
| **Cosine similarity** | İki vektörün ne kadar "aynı yöne" baktığını (−1 ile 1 arası) ölçen metrik | Benzerlik skoru |
| **Normalization** | Vektörü "uzunluk = 1" yapacak şekilde ölçekleme | `normalize_embeddings=True` |
| **Inner product (iç çarpım)** | İki vektörü eleman bazında çarpıp toplama | Normalize sonrası = cosine similarity |
| **Vector Index** | Vektörler arasında hızlı arama yapan veri yapısı | FAISS (`IndexFlatIP`) |
| **Flat index** | Sorguyu HER vektörle karşılaştıran, tam/kesin (exact) arama | Küçük/orta veri setleri için ideal |
| **Approximate index (IVF/HNSW)** | Milyonlarca vektörde hız için "yaklaşık" arama yapan index türleri | Bizde gerek yok (35k satır küçük ölçek) |
| **Retrieval** | Soruya en ilgili chunk'ları bulma adımı | `index.search(...)` |
| **Metadata** | Vektörün "kimliği" (index sadece sayı tutar, anlamını tutmaz) | `metadata.pkl` (Title, Genre, Plot) |
| **Generation** | Bulunan chunk'ları LLM'e vererek cevap ürettirme adımı | Bu projede şimdilik yok |

## 3. Adım Şablonu — Her RAG projesinde tekrarlanan 5 adım

Herhangi bir veri setiyle (Kaggle, PDF, log dosyası, ne olursa olsun) RAG kurarken hep bu
sırayı takip edersin:

1. **Veriyi topla ve temizle** → eksik/boş satırları at (`dropna`)
2. **Chunk'la** → çok büyük dökümanları küçük parçalara böl (bizde gerek yoktu, zaten küçüktü)
3. **Embed et** → her chunk'ı vektöre çevir (`model.encode`)
4. **Index'le** → vektörleri FAISS'e (veya Chroma, Pinecone, Weaviate gibi bir "vector database"e) koy
5. **Sorgula** → kullanıcı sorusunu da aynı modelle vektöre çevir, index'te en yakınları ara

## 4. Matematik Köşesi (minimum gerekli kısım)

**Cosine similarity formülü:**

```
cosine_similarity(A, B) = (A · B) / (|A| × |B|)
```

**Normalize edilmişse** (|A| = |B| = 1):

```
cosine_similarity(A, B) = A · B     ← sadece iç çarpım, çok daha hızlı
```

**Skor okuma kılavuzu:**

| Skor | Anlamı |
|---|---|
| 1.0 | Aynı/çok benzer anlam |
| ~0.5–0.8 | İlgili / konuyla bağlantılı |
| ~0.0 | İlgisiz |
| negatif | Zıt/ilgisiz yönde |

## 5. Kod ↔ Kavram Eşleştirme (`scripts/build_index.py`)

| Kod satırı | Hangi kavram |
|---|---|
| `df.dropna(...)` | Veri temizleme |
| `(df["Title"] + ". " + df["Plot"])` | Chunk oluşturma |
| `SentenceTransformer("all-MiniLM-L6-v2")` | Embedding modeli yükleme |
| `model.encode(texts, normalize_embeddings=True)` | Embedding üretme + normalize |
| `faiss.IndexFlatIP(dimension)` | Vector index oluşturma (exact search) |
| `index.add(embeddings)` | Vektörleri index'e ekleme |
| `faiss.write_index(...)` / `to_pickle(...)` | Index + metadata'yı diske kaydetme |

## 6. Hızlı Karar Şablonu (yeni bir RAG projesine başlarken sor)

- [ ] Verim ne kadar büyük? (küçük/orta → `IndexFlatIP`, milyonlarca → `IVF`/`HNSW`)
- [ ] Dökümanlarım uzun mu? (uzunsa chunk'lama stratejisi gerek, kısaysa 1 döküman = 1 chunk)
- [ ] Generation istiyor muyum? (istersem: bulunan chunk'ları bir LLM'e prompt içinde veririm)
- [ ] Hangi embedding modeli? (hız/ücretsiz → `all-MiniLM-L6-v2`, kalite öncelikli → daha büyük modeller)
- [ ] Hangi vector database? (öğrenme/küçük proje → FAISS, production → Chroma/Pinecone/Weaviate/pgvector)

## 7. Generation, Grounding ve Web Arayüzü (RAG'ın Tamamlanmış Hali)

Pipeline'ın "opsiyonel" dediğimiz son kutusunu da ekledik — tam akış şöyle oldu:

```
[Soru] → [Embedding] → [FAISS'te ara] → [En ilgili 5 chunk]
                                              │
                          [Prompt'a gömül: "SADECE bunlara dayan"]
                                              │
                                    [Gemini (LLM) → cevap]
```

**Grounding (bilgiye bağlı kalma) neden kritik?** `scripts/generate.py` ve `app.py`'daki
`build_prompt()` fonksiyonunda LLM'e açıkça *"yalnızca verilen özetlere dayan, bilmiyorsan
tahmin etme"* dedik. Bunun kanıtını canlı olarak gördük: "a hacker fights against machines"
sorduğumuzda retrieval 5 "hacker" filmi buldu ama hiçbiri tam oturmuyordu — Gemini de
halüsinasyon yapıp sahte bir eşleşme uydurmadı, dürüstçe "bu özetlerde doğrudan cevap yok"
dedi. İşte bu, ham bir LLM'e sormaktan RAG'ı ayıran şey: **cevap her zaman verdiğin veriye
dayanır, modelin genel ezberine değil.**

**Web arayüzü (Streamlit) hakkında bilmen gereken tek önemli kural:** Streamlit, her
kullanıcı etkileşiminde (soru sorma, buton tıklama) **tüm script'i baştan sona yeniden
çalıştırır**. `@st.cache_resource` dekoratörü olmasaydı, embedding modeli ve FAISS index'i
her soruda yeniden diskten/internetten yüklenirdi — bu dekoratör onları hafızada tutar.

## 8. Proje Dosya Haritası ve Kod Okuma Sırası

Projeyi baştan sona anlamak istediğinde dosyaları şu sırayla oku — her biri öncekinin
üzerine bir katman ekliyor:

| Sıra | Dosya | Neye bak |
|---|---|---|
| 1 | `requirements.txt` | Hangi kütüphane hangi iş için var (embedding, index, LLM, web) |
| 2 | `scripts/build_index.py` | Chunk → embed → normalize → FAISS index oluşturma |
| 3 | `scripts/query.py` | Sadece retrieval: aynı modelle soru embed'leme + `index.search` |
| 4 | `scripts/generate.py` | Retrieval sonucunu `build_prompt()` ile LLM'e besleme (grounding talimatına dikkat) |
| 5 | `app.py` | Aynı mantık, terminal yerine Streamlit (`st.cache_resource`'a dikkat) |
| 6 | `.env` | Sadece `GEMINI_API_KEY`'in burada durduğunu, kodda hiç yazılı olmadığını doğrula |

## 9. Embedding Modelinin Sınırları (test ederken dikkat et)

`all-MiniLM-L6-v2` küçük, hızlı ve **ağırlıklı olarak İngilizce** veriyle eğitilmiş bir model.
Bu yüzden:

- **İngilizce sorular** → iyi sonuç (dataset de İngilizce olduğu için diller eşleşiyor)
- **Türkçe sorular** → genelde daha zayıf/anlamsız sonuçlar verir, çünkü model Türkçe'yi
  İngilizce kadar "iyi anlamıyor" ve zaten dataset'te Türkçe metin yok
- Bu bir **hata değil**, modelin kapsamının bir sınırı. Çözüm: diller farklıysa
  `paraphrase-multilingual-MiniLM-L12-v2` gibi çok dilli bir embedding modeli kullanmak.

Bunu kendi gözünle görmek için aynı anlamdaki bir soruyu önce İngilizce, sonra Türkçe sorup
skorları karşılaştırabilirsin.
