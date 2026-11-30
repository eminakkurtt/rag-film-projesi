# 🎬 Film RAG — Kaggle Film Özetleriyle Retrieval & Generation

Kaggle'dan alınan **34.886 Wikipedia film özetini** arayıp, bulduğu sonuçları **Gemini**
ile doğal bir cevaba dönüştüren, sıfırdan öğrenerek kurulmuş bir RAG (Retrieval-Augmented
Generation) projesi.

Bir LLM'e doğrudan soru sormaktan farkı şu: sistem **hiçbir zaman kendi ezberine**
güvenmiyor. Her cevap, gerçekten bulunan film özetlerine dayanıyor; eşleşen bir şey
yoksa modelden "bilmiyorum" demesi isteniyor, tahmin üretmesi değil.

---

## 🧠 Bu Proje Neden Önemli?

Genel amaçlı bir LLM, sadece eğitim sırasında öğrendiği bilgiyle cevap verebilir —
**kendi verinde** (özel bir döküman kümesi, bir ürün kataloğu, ya da bu projede
34.886 filmlik kapalı bir veri seti) arama yapamaz, bu veri ona açıkça **retrieval**
ile sunulmadıkça. Bu proje bu kalıbın uçtan uca, çalışan bir örneği:

- *"Makinelere karşı savaşan bir hacker'ı konu alan film hangisi?"* — model sadece
  gerçekten bulduğu özetlere dayanarak cevap veriyor, kendi film bilgisine değil.
- Retrieval ilgili bir şey bulamazsa, sistem bunu **açıkça söylüyor**, inandırıcı ama
  sahte bir cevap uydurmuyor (halüsinasyon yapmıyor).

---

## ⚙️ Öne Çıkan Özellikler

* `sentence-transformers` ile 34.886 film özeti üzerinde **semantik arama**
* Hızlı, **tam/kesin (exact)** benzerlik araması için **FAISS flat vector index**
* Halüsinasyonu önlemek için açık bir **grounding talimatıyla** Gemini tabanlı cevap üretimi
* **İki sayfalı Streamlit uygulaması**: soru-cevap arayüzü + ayrı bir değerlendirme dashboard'u
* El yapımı bir test setine karşı **retrieval değerlendirmesi** — Hit Rate@k ve MRR
* **LLM-as-judge** ile generation değerlendirmesi — Faithfulness ve Relevancy skorları
* Tüm LLM çağrılarında **retry + timeout** (ücretsiz API'ler geçici olarak başarısız olabiliyor)
* **Gizli anahtarlar koda hiç yazılmıyor** — Kaggle ve Gemini kimlik bilgileri yerel dosyalardan okunuyor

---

## 🏗️ Mimari

```text
                           Kullanıcı Sorusu
                                │
                                ▼
                  ┌─────────────────────────┐
                  │  MiniLM ile embed et     │
                  │  (veri setiyle aynı model)│
                  └────────────┬────────────┘
                                │
                                ▼
                  ┌─────────────────────────┐
                  │   FAISS IndexFlatIP      │
                  │  (34.886 film vektörü)  │
                  └────────────┬────────────┘
                                │
                                ▼
                     En benzer 5 film özeti
                                │
                                ▼
                  ┌─────────────────────────┐
                  │   Prompt Oluşturucu      │
                  │  "SADECE buna dayan"     │
                  └────────────┬────────────┘
                                │
                                ▼
                  ┌─────────────────────────┐
                  │   Gemini (generation)    │
                  └────────────┬────────────┘
                                │
                                ▼
                       Gerçeğe Dayalı Cevap
```

---

## 📂 Proje Yapısı

```text
rag-film-projesi/
├── app.py                        # Streamlit ana sayfa: soru-cevap arayüzü
├── pages/
│   └── 1_Degerlendirme.py        # Dashboard: retrieval + generation değerlendirmesi
├── scripts/
│   ├── build_index.py            # Chunk → embed → normalize → FAISS index oluşturma
│   ├── query.py                  # Terminalde sadece retrieval testi
│   ├── generate.py               # Terminalde retrieval + Gemini generation
│   ├── evaluate.py               # Retrieval değerlendirmesi (Hit Rate@5, MRR)
│   └── evaluate_generation.py    # Generation değerlendirmesi (LLM-as-judge)
├── data/                          # Kaggle veri seti (indirilir, git'e commit edilmez)
├── index/                          # Oluşturulan FAISS index + metadata (üretilir, commit edilmez)
├── RAG_REHBERI.md                 # Projeyi kurarken yazdığımız kavram rehberi
├── requirements.txt
└── .env                            # GEMINI_API_KEY (commit edilmez)
```

---

## 🔄 Sistem Nasıl Çalışıyor?

### Chunk'lama

Her film tek bir chunk olarak ele alınıyor — `"{Başlık}. {Özet}"`. Wikipedia özetleri
zaten kısa olduğu için ek bir bölme stratejisine gerek kalmadı.

### Embedding & Vector Store

- **Embedding modeli:** `sentence-transformers/all-MiniLM-L6-v2` (384 boyut, normalize edilmiş)
- **Vector index:** FAISS `IndexFlatIP` — 34.886 vektör için yaklaşık (approximate) bir
  index'e (IVF/HNSW) gerek yok, tam/kesin arama yeterince hızlı

### Retrieval

Kullanıcının sorusu, veri setini embed etmek için kullandığımız **aynı modelle** embed
edilir, FAISS da normalize edilmiş iç çarpım (= cosine similarity) üzerinden en yakın
5 film özetini döndürür.

### Generation

Bulunan 5 özet, modele şu talimatla birlikte bir prompt'a gömülür:

> "Yalnızca yukarıdaki özetlere dayanarak cevap ver. İlgisiz olanları görmezden gel.
> Eğer cevap bu özetlerde yoksa bunu açıkça belirt — tahmin etme."

Bu grounding talimatı pratikte doğrulandı: iyi bir eşleşme olmayan bir soruda, model
sahte bir film uydurmak yerine dürüstçe "bu özetlerde uygun bir eşleşme yok" dedi.

---

## 🚀 Kurulum

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

1. kaggle.com → Settings → API'den bir Kaggle API anahtarı al, `~/.kaggle/access_token`'a kaydet.
2. Veri setini indir: `kaggle datasets download -d jrobischon/wikipedia-movie-plots -p data --unzip`
3. [aistudio.google.com](https://aistudio.google.com/apikey)'dan bir Gemini API anahtarı al, yerel bir `.env` dosyasına `GEMINI_API_KEY=...` olarak kaydet.
4. Index'i oluştur: `python scripts/build_index.py`
5. Uygulamayı çalıştır: `streamlit run app.py`

---

## 📊 Değerlendirme

**Retrieval (deterministik, LLM gerektirmez)**

| Metrik | Açıklama |
|:-------|:------------|
| Hit Rate@5 | Beklenen film, ilk 5 sonuç içinde herhangi bir yerde çıktı mı? |
| MRR | Beklenen film kaçıncı sırada çıktı (1/sıra), test sorularının ortalaması |

Elle hazırlanmış 5 soruluk bir test setinde (veri setinde kesin bulunacak, bilinen filmler) ölçüldü:

* **Hit Rate@5: 0.60** (5'te 3)
* **MRR: 0.47**

> Not: iki "bulunamadı" sonucunun bir kısmı, gerçek bir retrieval hatasından ziyade
> katı başlık eşleştirmesinin bir yan etkisiydi — bir sorguda sistem gerçekten doğru
> olan *A Night to Remember* (gerçek bir Titanic filmi) özetini buldu, sadece başlığında
> "titanic" kelimesi geçmiyordu. Detaylar `RAG_REHBERI.md`'de.

**Generation (LLM-as-judge, hakem olarak Gemini'nin kendisi kullanılıyor)**

| Metrik | Açıklama |
|:-------|:------------|
| Faithfulness | Cevap sadece bulunan bağlama mı dayanıyor, yoksa dışarıdan bilgi mi ekliyor? |
| Relevancy | Cevap, sorulan soruyu gerçekten ele alıyor mu? |

`scripts/evaluate_generation.py` ve dashboard'un ikinci sekmesinde uygulandı. Aynı
modelin hem cevap üretip hem hakemlik yapması, bilinen bir **self-evaluation bias**
(kendi çıktısına karşı yumuşak davranma) riski taşıyor — bkz. Sınırlamalar.

---

## ⚠️ Sınırlamalar

* **Sadece İngilizce'de iyi çalışan embedding modeli** — `all-MiniLM-L6-v2`, İngilizce
  olmayan sorgularda belirgin şekilde daha zayıf; aynı soruyu Türkçe/İngilizce sorarak doğrulandı
* **Küçük, elle hazırlanmış test seti** (5 retrieval sorusu, 4 generation sorusu) —
  istatistiksel olarak güçlü değil, sadece metodu göstermeye yetecek kadar
* **Veri setinde "deduped" (tekrarsız) denmesine rağmen kopya kayıtlar var** (bir testte
  aynı film başlığı 3 kere çıktı)
* **Self-evaluation bias** — LLM-as-judge, cevabı üreten modelin kendisini hakem olarak
  kullanıyor, bu da kendi çıktısına karşı toleranslı olmasına yol açabilir
* **Ücretsiz API kota limitleri** — Gemini'nin ücretsiz katmanı günlük istek sayısını
  sınırlıyor; geliştirme sırasında bu kota doğrudan tükendi
* **Chunk'lama stratejisi burada test edilmedi** — her döküman zaten küçük olduğu için
  bu proje RAG'ın chunk'lama zorluklarını hiç göstermiyor

## 🔭 Gelecek Çalışmalar

* Değerlendirme ground truth'unu, her soru için birden fazla geçerli başlık kabul edecek şekilde düzeltmek
* Retrieval'e özel eğitilmiş bir embedding modeli (örn. `multi-qa-mpnet-base-dot-v1`) deneyip Hit Rate/MRR'ı öncesi/sonrası karşılaştırmak
* İngilizce olmayan sorguları desteklemek için çok dilli bir embedding modeli eklemek
* Self-evaluation bias'ı azaltmak için generation hakemi olarak ikinci, farklı bir model kullanmak
* Semantik aramanın gözden kaçırdığı tam kelime eşleşmelerini yakalamak için hybrid retrieval (BM25 + embedding)
