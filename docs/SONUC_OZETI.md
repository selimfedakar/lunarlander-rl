# SONUÇ ÖZETİ — Sıfırdan DQN + target/buffer ablation'ları

CMP4501 · Group 9 · LunarLander-v3 · 2026-11-21

Bu dosya, kütüphanesiz (plain-PyTorch) DQN ajanımızın (`src/dqn_scratch.py`) ürettiği deney ailesinin
dürüst bir özetidir. Tüm sayılar `results/scratch/*.json` koşularından `src/analyze_scratch.py` ile üretildi;
figürler `figures/scratch/` altında. SB3 referans sayıları `results/main/` + `results/best/`'ten.

> Not: Bu bizim EK katkımız. SB3 sonucunun yerine geçmiyor — onu bağımsız bir implementasyonla DOĞRULUYOR
> (aynı ayar, iki implementasyon). Ayrıca iki ablation ailesiyle target network'ün ve replay buffer'ın NEDEN
> gerekli olduğunu ölçüyor.

---

## 1. Deney matrisi

| Grup | Seed | Buffer | Target net | Diğer | Amaç |
|---|---|---|---|---|---|
| `main` | 0–4 (5) | 50k | AÇIK (C=250) | SB3 ile birebir ayar | Kütüphanesiz DQN'in çözdüğünü göster (SB3 doğrulama) |
| `notarget_smallbuf` | 0–2 (3) | 2k | **KAPALI** (C=1) | agresif kombo | Target network'ü kaldırınca çöküşü göster |
| `buf2k` | 0–2 (3) | 2k | AÇIK | buffer küçültme | Replay buffer'ın izole etkisi |
| `buf500` | 0–2 (3) | 500 | AÇIK | buffer küçültme | Replay buffer'ın izole etkisi |

Ortak ayar: 150k env step, lr 6.3e-4, γ 0.99, batch 128, train_freq 4, ε 1→0.1 (18k step'te lineer),
her 10k step'te 10-episode greedy eval, sonda 100-episode greedy eval (sabit seed). Her koşu ~2 dk CPU.

---

## 2. Özet tablo (final greedy eval return, 100 episode/seed)

| Konfigürasyon | N | Final return (mean ± std) | Success % | Solved (≥200) |
|---|---|---|---|---|
| from-scratch DQN, 50k buffer [main] | 5 | **216.8 ± 40.2** | 73.2 ± 15.3 | 3/5 |
| 500 buffer, target net on | 3 | −20.0 ± 81.7 | 27.3 ± 13.1 | 0/3 |
| 2k buffer, target net on | 3 | −52.1 ± 4.5 | 12.3 ± 5.7 | 0/3 |
| no target net + 2k buffer (aggressive) | 3 | −587.0 ± 0.0 | 0.0 ± 0.0 | 0/3 |

Per-seed final return:
- `main`: 216.6 / 162.6 / 248.7 / 272.2 / 184.1
- `buf500`: 79.5 / −120.7 / −18.7
- `buf2k`: −46.3 / −57.4 / −52.7
- `notarget_smallbuf`: −587.0 / −587.0 / −587.0  (birebir aynı — bkz. §5)

LaTeX satırları (`report/` içine yapıştırılık):
```latex
from-scratch DQN, 50k buffer [main] & 5 & $216.8 \pm 40.2$ & $73.2 \pm 15.3$ & 3/5 \\
500 buffer, target net on & 3 & $-20.0 \pm 81.7$ & $27.3 \pm 13.1$ & 0/3 \\
2k buffer, target net on & 3 & $-52.1 \pm 4.5$ & $12.3 \pm 5.7$ & 0/3 \\
no target net + 2k buffer (aggressive) & 3 & $-587.0 \pm 0.0$ & $0.0 \pm 0.0$ & 0/3 \\
```

---

## 3. Figürler — her biri neyi anlatıyor

Dört figür (PNG + PDF), `figures/scratch/`:

- **`scratch_curves`** — "Aynı ayar, iki implementasyon." Bizim sıfırdan DQN'imizin 5-seed greedy-eval
  eğrisi (±1 std band) ile SB3'ün aynı konfigürasyondaki eğrisinin overlay'i. İkisi de aynı tırmanışı
  yapıyor → kütüphanesiz implementasyonumuz SB3 sonucunu bağımsızca doğruluyor. (Not: SB3 eğrisinde geç
  çöken seed-3'ün etkisi band alt sınırında görünür; biz last-net değil eğri bandı gösterdiğimiz için bu
  dürüstçe görünüyor.)
- **`ablation_target`** — Sunumun en vurucu görseli. `main` (target ON + 50k) yeşil çizgi solved'a tırmanırken,
  `notarget_smallbuf` (target OFF + 2k) kırmızı çizgi ~−580'e **çöküyor**; ~70k step civarında ikinci bir
  kademeli çöküş var (dejenere politikaya kilitlenme). y-ekseni −900'e kadar açık, çöküşün tamamı görünüyor.
- **`ablation_buffer`** — Replay-buffer sweep (target net üçünde de AÇIK): 50k çözer, 2k ve 500 çözemez.
  2k'nın eğitim eğrisi daha yüksek tepelere çıkıp şiddetle salınıyor; 500 daha alçak ve düz.
- **`ablation_final_bars`** — Dört grubun final mean'i (bar = seed mean ± std) + her seed ayrı nokta.
  Referans çizgileri: solved (+200), random (−180.8), SB3 best-ckpt (248.5). `notarget_smallbuf`'ın üç
  noktası −587'de üst üste biniyor (tek nokta gibi görünür) → §5.

---

## 4. `buf500 > buf2k` anomalisi — dürüst yorum

**Gözlem:** buf500 ortalaması (−20.0) buf2k'dan (−52.1) daha iyi *görünüyor*. Buffer küçüldükçe monoton
kötüleşme beklerdik; bu monoton değil.

**Kanıt-seviyeli yorum (iddia DEĞİL):**
1. Fark tek bir seed'den geliyor. buf500 std = 81.7 (buf2k'nın std'si sadece 4.5). buf500 per-seed:
   +79.5 / −120.7 / −18.7. Yani ortalamayı yukarı çeken tek şey s0'ın şanslı son-ağırlık inişi. Diğer iki
   seed buf2k kadar ya da daha kötü.
2. Eğitim/eval eğrilerine bakınca buf2k aslında daha yüksek *tepe* değerlere ulaşıyor (eval zirveleri
   ~205–221) ama şiddetle salınıp son ağırlıkta kötü bir noktada bitiyor. buf500'ün tepeleri daha düşük
   (~135–177) ama bitiş noktası bir seed'de iyi denk geliyor.
3. Dolayısıyla "buf500 buf2k'dan iyidir" demiyoruz. İkisi de solved değil, ikisi de kararsız; fark gürültü
   seviyesinde ve son-ağırlık (last-net) alma biçiminin bir artefaktı. Doğru özet: *her iki küçük buffer da
   çözemiyor; aralarındaki sıralama istatistiksel olarak anlamlı değil.*

**Hipotez (TAHMİN — kanıtlamadık):** 500-buffer neredeyse on-policy davranabilir (son ~birkaç yüz geçiş
sürekli taze), 2k ise "kötü ara bölge" olabilir — ne on-policy tazeliğinde ne de 50k'nın dekorelasyonunda.
Bunu test etmedik; bir hipotez olarak işaretliyoruz.

---

## 5. SANITY CHECK — `notarget_smallbuf` üç seed de neden birebir −587.0?

İlk tepki: "üç seed birebir aynı → bir bug var." Kontrol ettik, bug değil — çöküşün imzası.

**Mekanizma (kanıtlı):**
1. **Final eval sabit seed kullanıyor.** `src/dqn_scratch.py:185` → `evaluate(..., seed=20_000_000)`, ve
   `evaluate` içinde `env.reset(seed=seed + i)` (satır 88). Yani final 100-episode eval, *eğitim seed'inden
   bağımsız* olarak her koşuda **aynı 100 başlangıç durumunu** oynatıyor.
2. **Politika dejenere (duruma bakmıyor).** Üç modeli yükleyip (`*_model.pt`) gerçek LunarLander rollout'u
   aldık: üçü de her adımda **aynı tek aksiyonu** (action 1 = sol motor) seçiyor, 52 adım boyunca dönerek
   düşüyor, dönüş −388.9. Loss eğitimde ~1e9'a kadar patlıyor (`loss_mean` s0=2.0e9, s2=2.5e9); Q-değerleri
   1e10–1e11 aralığına ıraksıyor.
3. **Sabit başlangıç + duruma bakmayan politika ⇒ birebir aynı sonuç.** Politika stokastik değil (greedy,
   ε=0) ve state-independent (hep aksiyon 1) olduğu için, aynı 100 başlangıçta üç koşu da *birebir aynı* 100
   return dizisini üretiyor → aynı mean −587.0, aynı std (0.0 seed-ler arası). Hatta `eval_log` son değeri
   (−451.7) de üç seed'de aynı — aynı nedenle.

**İnce nokta (dürüstlük):** Üç ağın *ağırlıkları farklı* (first-layer weight norm 3567 / 2049 / 3666, üçü
eşit değil). 200 rastgele Gaussian state'te greedy aksiyon dağılımları da farklı. Ama bunlar dağılım-dışı
state'ler; LunarLander'ın gerçek state manifold'unda üç ağ da aynı dejenere tek-aksiyon politikasına kilitli.
Yani eşitlik ağların özdeş olmasından değil, hepsinin aynı çöküş desenine düşmesinden geliyor.

**Sunum değeri:** Bu altın bir öğrenme anı. "Üç özdeş sayı = bug mu?" sorusunu replay'le (modeli yükleyip
greedy rollout) cevapladık: öğrenme ölünce stokastiklik de ölüyor; sabit eval seed'i bunu birebir tekrar
ettiriyor. Sunum konuşma notu S8'de işlendi.

Tekrar üretmek için:
```
.venv/bin/python - <<'PY'
import torch, torch.nn as nn, gymnasium as gym
class QNet(nn.Module):
    def __init__(s): super().__init__(); s.net=nn.Sequential(nn.Linear(8,256),nn.ReLU(),nn.Linear(256,256),nn.ReLU(),nn.Linear(256,4))
    def forward(s,x): return s.net(x)
env=gym.make("LunarLander-v3")
for sd in [0,1,2]:
    net=QNet(); net.load_state_dict(torch.load(f"results/scratch/dqn_notarget_smallbuf_s{sd}_model.pt")); net.eval()
    obs,_=env.reset(seed=20_000_000); done=False; acts=[]
    while not done:
        a=int(net(torch.as_tensor(obs,dtype=torch.float32).unsqueeze(0)).argmax(1)); acts.append(a)
        obs,r,term,trunc,_=env.step(a); done=term or trunc
    print(sd, "actions:", set(acts), "len", len(acts))
PY
```
→ her seed için `{1}` (tek aksiyon), uzunluk 52.

---

## 6. SB3 vs scratch — karşılaştırma dürüstlüğü (best-checkpoint vs last-net)

İki implementasyonu karşılaştırırken hangi sayıyı aldığımız önemli; karıştırmak yanıltıcı olur.

| Sayı | Değer | Ne demek |
|---|---|---|
| SB3 **last-net** (son ağırlık) | 55.7 ± 326.1 | 5 seed'den biri (s3) geç çöküyor (−588.1); tek felaket seed std'yi 326'ya şişiriyor |
| SB3 **best-checkpoint** (validasyonla en iyi) | 248.5 | geç çöküşü eleyen tek-satırlık kural; 5/5 solved |
| **scratch** (bizim, last-net) | 216.8 ± 40.2 | 5 seed, 3/5 solved; `keep_best` KAPALI, yani son ağırlık |

**Adil karşılaştırma notu:** Bizim scratch 216.8'i **last-net** (best-checkpoint seçimi YOK — `keep_best=False`).
Onu SB3'ün **best-checkpoint** 248.5'iyle yan yana koymak tam elma-elma değil; SB3'ün kendi last-net'i 55.7.
Dürüst okuma: *scratch DQN last-net (216.8), SB3 last-net'ten (55.7) belirgin daha iyi ve SB3 best-ckpt'ye
(248.5) yakın.* scratch'in last-net'inin SB3 last-net'ten iyi çıkması, scratch koşularımızda geç-çöken bir
felaket seed olmadığından (en kötü seed 162.6); bu şans da olabilir (sadece 5 seed). Sunumda scratch'i
"SB3 best-ckpt'nin hemen altında" diye sunuyoruz ve best-vs-last ayrımını Q&A 3 + S13'te açıkça anlatıyoruz.

---

## 7. Tek cümlelik sonuçlar

- Kütüphanesiz DQN'imiz LunarLander'ı çözüyor (216.8 ± 40.2, 3/5 solved) → sonuç yöntemde, kütüphanede değil.
- Target network'ü kaldır + buffer'ı küçült → dejenere tek-aksiyon politikaya çöküş (−587.0); target network
  "kolay ayarda görünmeyen" ama gerçek bir stabilizatör.
- Replay buffer'ı tek başına küçültmek (target ON) de çözümü bozuyor (2k: −52, 500: −20); küçük-buffer
  sıralaması gürültü seviyesinde, "500 > 2k" bir iddia değil artefakt.
