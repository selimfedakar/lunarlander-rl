# Showreel seslendirme metni: "Sıfırdan yazdığımız yapay zeka Ay'a inmeyi öğreniyor"

**Video:** `videos/showreel/showreel_full.mp4` (1:40, 1920x1080, 50 fps, sessiz).
`python src/make_showreel.py` ile üretilir. Her kare gerçek ajanın fizik durumundan
çizilir (üretken video yok). İNDİ / ÇAKILDI / SÜRE DOLDU etiketleri ortamın son
ödülünden okunur: +100 indi, −100 çakıldı, 1000 adım = süre doldu.

Segmentler `videos/showreel/00..08_*.mp4` olarak ayrı ayrı da duruyor. Kurguda
araya kendi çekimini (yüz kamerası, terminal, README) koymak istersen segmentleri
tek tek dizebilirsin.

**Hizalama ipucu:** Ekranda adım sayacı ve deneme numarası var. Cümleleri saniyeye
değil, **ekranda gördüğün sayıya** göre yerleştir. Okuma hızın ne olursa olsun
kurguda kaymaz. Sözün görüntüden birkaç saniye önce bitmesi normal; boşluğu
doldurmaya çalışma, sessiz iniş anları güçlüdür.

## Önerilen yapı (toplam ~3:30)

| Bölüm | Süre | Görüntü |
|---|---|---|
| A. Giriş | ~0:45 | sen + terminal/repo (kendi çekimin) |
| B. Showreel | 1:40 | `showreel_full.mp4` |
| C. Kapanış | ~1:00 | README, ablation figürleri (kendi ekran kaydın) |

---

## A. GİRİŞ (kendi çekimin, ~0:45)

> Bu dönem yapay zeka dersinin projesinde bir sinir ağına Ay'a inmeyi öğrettik.
> Hazır bir pekiştirmeli öğrenme kütüphanesi kullanmadık. Replay buffer, target
> network, epsilon-greedy keşif: hepsini sıfırdan, iki yüz altmış satır
> PyTorch'la yazdık.
>
> Ajan her an sekiz sayı görüyor: konum, hız, açı ve iki bacak sensörü. Elinde
> dört seçenek var: hiçbir şey yapmamak, sol motor, ana motor, sağ motor. "İn"
> diye bir tuş yok; iniş, doğru motoru doğru anda ateşlemenin sonucu.
>
> Başta bu sayıların ne anlama geldiğini bilmiyor. Şimdi göreceğiniz her kare
> ajanın gerçek denemesi; sadece hızlandırdık.

## B. SHOWREEL (1:40)

**0:00–0:03 · Başlık kartı.** Sessiz geç. İstersen:
> Yüz elli bin adım. Dört yüz yetmiş beş deneme.

**0:03–0:21 · Rakipler (sol üstte algoritma adı)**

*"RANDOM" görününce:*
> Önce rakipleri tanıyalım. Rastgele bir ajan: ne kural var ne öğrenme. Çakılıyor.

*"HAND-WRITTEN RULES" görününce:*
> Elle yazılmış kurallar. Bir mühendis "eğilirsen düzelt, hızlanırsan fren yap"
> diye her şeyi tek tek yazmış. Güzel iniyor, ama asla daha iyisini yapamaz.

*"TABULAR Q-LEARNING" / "SARSA" görününce:*
> Klasik Q-learning ve SARSA. Dünyayı yüz seksen altı bin kutucuğa bölüp her
> kutu için ayrı bir not tutuyorlar. Ama kutular fazla kaba: biri havada asılı
> kalıyor, öbürü çakılıyor.

*"DQN, STABILIZERS REMOVED" görününce:*
> Bu da bizim ağımız, ama iki dengeleyicisi sökülmüş hali. Q değerleri on üzeri
> ona kadar ıraksıyor ve ajan tek bir motora kilitleniyor.

*"OUR CONTENDER" kartı:*
> Ve bizim yarışmacımız: hiçbir şey bilmeyen bir sinir ağı.

**0:21–0:29 · Adım 2,000 · ATTEMPTS SO FAR #20 (aynı ağ, üç arazi, üç çakılma)**
> İki bininci adım. Ağ motorları neredeyse rastgele ateşliyor. Üç deneme, üç
> çakılma.

**0:29–0:41 · Montaj başlıyor: 5,000 → 30,000 (hep SÜRE DOLDU)**
> Beş binden otuz bine kadar ilginç bir şey oluyor: ajan çakılmamayı öğreniyor
> ama inmeyi öğrenmiyor. Havada asılı kalıyor, yakıt yakıyor, süre doluyor.
> Çakılmak eksi yüz puan; inmeye hiç yeltenmemek daha güvenli görünüyor.

**Ekranda 40,000 · #143 · LANDED +204.9** (#143 = o ana kadarki eğitim denemesi sayısı)
> Kırk bininci adım, yüz kırk üçüncü deneme: ilk gerçek iniş.

**Ekranda 50,000 · TIMED OUT**
> On bin adım sonra aynı ajan yine inemiyor. Öğrenme düz bir çizgi değil.

**Ekranda 60,000 → 120,000 (hepsi LANDED)**
> Altmış binde sallanarak da olsa iniyor. Seksen binden sonra inişler
> temizleşiyor: iki yüz altmış, iki yüz yirmi beş, iki yüz kırk dört.

**Ekranda 140,000 · CRASHED**
> Ve yüz kırk binde, sertçe bir çakılma. İyi bir ajan bile her denemede
> kusursuz değil.

**0:58–1:04 · 150,000 · "1x REAL TIME" · LANDED +258.7**
> Yüz elli bininci adım. Bu sefer hızlandırma yok, gerçek zaman. Üç buçuk
> saniyede, iki bacağının üstüne, bayrakların arasına.

**1:04–1:17 · Bölünmüş ekran (bu, Barış Hoca'nın istediği karşılaştırma)**
> Soldaki ajan, aynı ağ, aynı eğitim, tek bir farkla: hiç keşif yapmadı.
> Baştan beri hep en iyi bildiğini yaptı. Sağdaki önce rastgele denedi, sonra
> keşfi yavaş yavaş söndürdü. Üç farklı arazi. Soldaki bazen şansla iniyor ama
> çoğunlukla çakılıyor. Hiç denemediğiniz bir hamlenin iyi olduğunu
> öğrenemezsiniz.

**1:17–1:29 · Eğitim eğrisi çiziliyor**
> Dört yüz yetmiş beş denemenin hepsi tek bir eğride. İnişli çıkışlı, çünkü
> eğitim sırasında ajan hâlâ yüzde on oranında rastgele hamle yapıyor. Keşfin
> bir bedeli var ve o bedel bu grafikte görünüyor. Keşfi kapatıp test edince
> ortalama iki yüz on yedi.

**1:29–1:35 · Skor tablosu**
> Elle yazılmış kurallar hâlâ birinci. Ama o kurallara ne yapacağı tek tek
> söylendi. Bizim ağımıza hiçbir şey söylenmedi; aynı lige kendi başına çıktı.

**1:35–1:40 · Keşif tablosu (dört strateji)**
> Aynı ağı dört farklı keşif stratejisiyle eğittik. Kazanan: hiçbir şey
> bilmediğinizde cesurca keşfetmek, sonra öğrendiğinize güvenmek.

## C. KAPANIŞ (kendi ekran kaydın, ~1:00, ekranda README)

> Projenin geri kalanı GitHub'da. Target network'ü kapatınca neden her şeyin
> çöktüğü, replay buffer küçülünce ne olduğu, yakıt cezasını kaldırınca ajanın
> yine indiği ama savurganlaştığı... Hepsi birden fazla seed ile koşuldu,
> ortalama ve standart sapmayla raporlandı. Videodaki her sahneyi tek bir
> komutla yeniden üretebilirsiniz.
>
> Bu projeden aklımda kalan tek cümle şu: ajan, ona verdiğiniz sinyalden
> fazlasını öğrenemez. Ne ödüllendirirseniz onu öğrenir; ne denemesine izin
> verirseniz onu keşfeder.

---

## YouTube meta (öneri)

- **Başlık:** Sıfırdan yazdığımız yapay zeka Ay'a inmeyi öğrendi (475 deneme, DQN)
- **Açıklama, ilk satır:** Üniversite yapay zeka dersi projemiz: hazır kütüphane
  kullanmadan sıfırdan yazılmış bir Deep Q-Network ile LunarLander. Videodaki her
  kare gerçek ajan. Kod ve rapor: https://github.com/selimfedakar/lunarlander-rl
- **Bölümler (açıklamaya):** `0:00 Giriş` · `0:45 Rakipler` · `1:06 Eğitim` ·
  `1:49 Keşif karşılaştırması` · `2:25 Sonuçlar` · `2:35 Kapanış` (A bölümünün
  gerçek süresine göre kaydır)
- **Thumbnail:** `videos/showreel/03_montage.mp4` içinden 40,000 / #143 karesi ya
  da bölünmüş ekranın CRASHED/LANDED karesi.

## Yükleme sonrası README adımı

README'nin `## Videos` bölümündeki yorum satırının yerine:

```markdown
**Narrated video (Turkish, ~3.5 min):** https://youtu.be/<VIDEO_ID>
```
