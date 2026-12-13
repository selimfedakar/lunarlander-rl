# Showreel seslendirme metni — "Yapay zeka Ay'a inmeyi öğreniyor"

Video dosyası: `videos/showreel/showreel_full.mp4` (1:26, 1920x1080, sessiz).
Segmentler ayrı ayrı `videos/showreel/00..06_*.mp4` içinde; kurguda araya kendi
çekimini (terminal, README, kamera) koyarsan segmentleri tek tek de dizebilirsin.

İki yayın seçeneği:

- **Seçenek A — 1:30'luk tempolu kesim:** showreel_full'u olduğu gibi al, altına
  bu metni oku. AI Warehouse temposuna en yakın hali.
- **Seçenek B — 3-4 dakikalık "AI dersi" kesimi (önerilen):** Giriş (sen,
  terminal/repo ekranı, 0:45-1:00) + showreel (1:26) + kapanış (README ve
  figürler üzerinde, 1:00-1:30). Aşağıda üçü de var.

Okuma hızı ~2 kelime/sn varsayıldı; her blokta sözün, görüntünün süresinden
birkaç saniye kısa bitmesi normal — boşluk bırak, doldurmaya çalışma.

---

## B-GİRİŞ (senin çekimin, 0:00–~0:50 — ekranda: terminal + repo)

> Bu dönem yapay zeka dersinin projesinde bir sinir ağına Ay'a inmeyi öğrettik.
> Hazır kütüphane yok — replay buffer, target network, epsilon-greedy; hepsi
> sıfırdan, iki yüz altmış satır PyTorch. Ajan sekiz sayı görüyor: konum, hız,
> açı, bacak sensörleri. Dört tuşu var: hiçbir şey yapma, sol, ana, sağ motor.
> Ve başta bu sayıların hiçbirinin ne anlama geldiğini bilmiyor.
> Yüz elli bin adım boyunca, dört yüz yetmiş beş denemede neler olduğunu
> hızlandırıp izleyelim.

## SHOWREEL (showreel_full.mp4 — süreler videonun kendi sayacına göre)

**0:00–0:03 (başlık kartı)** — sessiz geç ya da tek cümle:
> Lunar Lander. Sıfırdan yazılmış bir DQN. Yüz elli bin adım.

**0:03–0:12 (2.000. adım, 3 deneme — çakılmalar)**
> İki bininci adımdayız. Ağ henüz hiçbir şey öğrenmedi; motorları rastgele
> ateşliyor. Üç deneme, üç çakılma. Eksi iki yüz yetmiş puan — tabela bu.

**0:12–0:27 (montaj: 5k → 30k, hep havada asılı kalıyor / inemiyor)**
> Beş binden otuz bine kadar ilginç bir şey oluyor: ajan çakılmamayı öğreniyor
> ama inmeyi değil. Havada asılı kalıyor, yakıt yakıyor, süre doluyor.
> Çakılmak eksi yüz; inmeye çalışmamak daha "güvenli" görünüyor. Yerel optimum
> dedikleri şey tam olarak bu.

**0:27–0:30 (40.000. adım — İLK İNİŞ, +204.9)**
> Kırk bininci adım. İlk gerçek iniş. Artı iki yüz dört puan.

**0:30–0:33 (50.000. adım — gerileme, −51.2)**
> Ama on bin adım sonra aynı ajan yine inemiyor. Öğrenme düz bir çizgi değil;
> keşif devam ettikçe politika sarsılıyor.

**0:33–0:48 (60k → 140k: sallanarak iniş → temiz inişler → 140k sert iniş)**
> Altmış binde sallanarak da olsa iniyor. Seksen binden sonra inişler
> güzelleşiyor: iki yüz elli, iki yüz yirmi, iki yüz kırk puan. Yüz kırk
> binde bir kez aceleye getirip sert iniyor — varyans hiç sıfırlanmıyor.

**0:48–0:54 (final, gerçek hızda — ×1, +258.7)**
> Ve yüz elli bininci adım. Hızlandırma yok, gerçek zaman: üç buçuk saniyede,
> bacaklarının üstüne, pedin ortasına. İki yüz elli dokuz puan.

**0:54–1:08 (split screen: hiç keşfetmeyen vs keşfedip söndüren — 3 arazi)**
> Soldaki ajan aynı ağ, tek farkla: hiç keşfetmedi, baştan beri hep en iyi
> bildiğini yaptı. Sağdaki önce rastgele denedi, sonra keşfi söndürdü.
> Üç farklı arazide izleyin — soldaki bazen şansına iniyor ama ortalaması
> doksan beş puan; sağdakinin ortalaması iki yüz on yedi. Denemediğin hamleyi
> öğrenemiyorsun.

**1:08–1:21 (öğrenme eğrisi çiziliyor)**
> Dört yüz yetmiş beş denemenin tamamı tek eğride. İnişli çıkışlı — çünkü bu
> eğri, hâlâ yüzde on rastgele oynayan ajanın puanı. Keşfin bir vergisi var ve
> bu vergi grafikte görünüyor. Keşfi kapatıp test edince: iki yüz on yedi.

**1:21–1:26 (kapanış kartı: 4 keşif stratejisi tablosu)**
> Aynı ağı dört keşif stratejisiyle eğittik. Sönümlü epsilon kazandı.
> Önce cesurca keşfet, sonra öğrendiğine güven.

## B-KAPANIŞ (senin çekimin, ~1:00 — ekranda: README, ablation figürleri)

> Projede bundan fazlası da var: target network'ü kapatınca Q değerlerinin on
> üzeri ona ıraksaması, replay buffer'ı küçültünce öğrenmenin bozulması, yakıt
> cezasını kaldırınca ajanın yine inmesi ama savurganlaşması... Hepsi beş
> seed'le koşuldu, ortalama ve standart sapmayla raporlandı. Kod, figürler ve
> raporun tamamı GitHub'da — bağlantı açıklamada.

---

## YouTube meta (öneri)

- **Başlık:** Sıfırdan yazdığımız yapay zeka Ay'a inmeyi öğrendi (DQN, 475 deneme)
- **Açıklama ilk satırı:** Üniversite yapay zeka dersi projemiz: kütüphanesiz,
  sıfırdan DQN ile LunarLander. Kod + rapor: https://github.com/selimfedakar/lunarlander-rl
- Görünürlük: herkese açık (kanal videosu) — README'ye bu linki koyacağız.

## Yükleme sonrası tek adım

README'deki `## Videos` bölümünde yorum satırıyla işaretli yere:

```markdown
**Narrated video (Turkish, ~3 min):** https://youtu.be/<VIDEO_ID> —
the same agent watched across 150k training steps, AI-Warehouse style.
```
