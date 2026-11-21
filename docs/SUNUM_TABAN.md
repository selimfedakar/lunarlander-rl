# SUNUM TABAN — "Everything Is a Signal. Learning Is Following It."

CMP4501 Introduction to Artificial Intelligence and Expert Systems, Fall 2026
Instructor: Barış Özcan · Group 9 · LunarLander-v3 RL project

> **Sunum dili İngilizce.** Slaytlardaki her başlık / mesaj / konuşma notu İngilizce verilmiştir.
> Koçluk / strateji / hoca-kancası notları Türkçe. İranlı grup üyesi (Pedram) için de slaytlar İngilizce.
>
> **Durum notu (2026-11-21):** Bizim ek katkımız (sıfırdan, kütüphanesiz DQN + iki ablation ailesi) TAMAMLANDI.
> Tüm eski `[PLACEHOLDER: ...]` işaretleri gerçek sayılarla dolduruldu (koşular `results/scratch/`, figürler
> `figures/scratch/`). SB3 / tabular / baseline sayıları `report/main.tex`'ten ALINMIŞ ve GERÇEK; scratch DQN +
> ablation sayıları `results/scratch/` koşularından ALINMIŞ ve GERÇEK (bkz. `docs/SONUC_OZETI.md`).
>
> **Ton notu (ÖNCE OKU — Selim 11-21):** Biz son sınıf öğrencisiyiz, sektör profesyoneli değiliz, ve
> Barış bunu biliyor. Bu sunumun hedefi kusursuzluk taklidi DEĞİL — "bu çocuklar gerçekten anlamaya
> çalışmış" izlenimi. O yüzden TED-talk cilası değil, **sahici bir öğrenme hikâyesi** anlatıyoruz:
> önce kütüphaneyle çözdük, bir günde çalıştı; sonra "içinde ne dönüyor?" diye sorduk ve anlamak
> haftalarımızı aldı. Ne bilmediğimizi, neyi kırdığımızı, neyi deneye deneye öğrendiğimizi SAKLAMIYORUZ —
> çünkü hocanın değer verdiği şey o. Motto ve sinyal omurgası KALIYOR (o bizim çerçevemiz); değişen tek
> şey anlatan kişi: "uzman" değil, "merak etmiş öğrenci".

---

## 0. Doğruluk muhafızı (ÖNCE OKU — sunumda yanlış söyleme)

Bu üç cümleyi ezberleyin; sunumda tartışma çıkarsa buraya dönün:

1. **Reward SPARSE DEĞİL.** LunarLander reward'ı *shaped / dense*: her adımda $\Phi(s') - \Phi(s)$ sinyali var
   (`report/main.tex` §Reward Design, Ng 1999 potential-based shaping ile birebir kuruldu, $\gamma=1$).
   "Sparse reward problem" DEMEYİN. Zorluğu **credit assignment + exploration + nonstationarity** üzerinden anlatın.
2. **Target network farkı bizim raporda KÜÇÜK çıktı** (205.1 vs 199.5, std > 60). Bunun sebebi büyük replay buffer'ın
   (50k) kararsızlığı zaten maskelemesi. Bizim yeni agresif ablation (target OFF + küçük buffer) bu maskeyi kaldırıp
   dramatik çöküş gösterecek — ama o sayı gelene kadar "target network işe yaramadı" diye kesmeyin; "bu ayarda
   fark edilir olmadı, ayrıştırmak için agresif ablation yaptık" deyin.
3. **DQN ana sonucu SB3 ile.** Bizim sıfırdan DQN'imiz "aynı dersi kütüphanesiz de çıkarabildiğimizi" gösteren
   KATKI; SB3 sonucunun yerine geçmiyor, onu DOĞRULUYOR. İkisini karıştırmayın.

---

## 1. Tez cümlesi + hikâye yayı (3 perde)

### Tez (tek cümle, İngilizce — açılış ve kapanışta aynen tekrarlanacak)

> **"The world gives you one signal. Everything we built is just a better way to follow it."**

Barış Özcan'ın kendi dünya görüşü ("her şey sinyal aslında, sinyali takip etmek") sunumun omurgası.
Her teknik bileşen bu cümleye bağlanır — aşağıdaki "sinyal sözlüğü" slaytlarda sabit çerçeve:

| Bileşen | Sinyal çerçevesi (İngilizce slayt dili) |
|---|---|
| Reward | *The only signal the world gives you* — 8-number observation + 1 scalar, nothing else. |
| TD error | *The signal we actually chase* — gap between prediction and outcome = control theory's **error signal**. |
| Tabular failure | *Split one signal into 186,624 boxes and each box gets almost none* — no generalization. |
| Function approximation (NN) | *Spread the same signal over all similar states* — generalization = signal sharing. |
| Naive deep Q-learning blow-up | *Chasing a signal you yourself keep moving* — target comes from your own net → positive feedback → instability. |
| Target network | *Freeze the signal* — fixed reference / set-point held for C steps so tracking is possible. |
| Replay buffer | *Decorrelate the signal* — consecutive frames are nearly identical; SGD wants i.i.d., buffer breaks the correlation. |
| Epsilon-greedy / exploration | *You cannot follow a signal you never sampled.* |
| Credit assignment | *Of 400 tiny throttle decisions, which one saved the landing?* One scalar, responsibility must be spread. |

### Hikâye yayı — 3 perde (az slayt, çok vuruş; ama anlatan ÖĞRENCİ, konferansçı değil)

> **Çerçeveleme (sahnede açılışta söylenebilir):** "Biz de herkes gibi başladık: Stable-Baselines3'ü kurduk,
> bir günde ajan iniyordu. İşin kolay kısmı buydu. Asıl soru ondan sonra geldi — *içinde tam olarak ne dönüyor?*
> Onu anlamak üç haftamızı aldı, ve bu sunum o üç hafta." Bu cümle motivasyonu dürüstçe kurar:
> kütüphaneyi KULLANMAK değil, ANLAMAK istedik — derste gördüğümüz Q-learning'den DQN'e kendi elimizle köprü kurmak.

- **ACT I — There is only a signal.**
  MDP + reward = dünyanın verdiği tek sinyal. Random agent sinyali hiç takip etmiyor: **−180.8**.
  Heuristic controller (el yapımı, öğrenmiyor) sinyali mükemmel takip ediyor: **241.0** — "but it does not learn,
  and it does not generalize to anything we didn't hand-code."

- **ACT II — Follow it naively, and you fail.**
  İki naif takip biçimi çöküyor:
  (a) **Tabular** — sinyali kutulara böl: Q-learning **−4.6**, SARSA **−17.0**. Random'dan ~170 puan iyi ama
      çözemiyor; sinyal 186,624 kutuya dağılınca her kutuya düşen yok denecek kadar az.
  (b) **Naive deep** — tabloyu ağla değiştir ama hiçbir hile koyma: kendi hedefini kovalayan ağ patlıyor.
      *Burası tam da "anlamadığımız şeyi kapatıp görmek" anı:* target network'ü kaldırınca ne olduğunu okuyarak
      değil, kapatıp çökerterek anladık.
      Agresif ablation (target OFF + 2k buffer, sıfırdan DQN, 3 seed): final return **−587.0 ± 0.0**, %0 iniş.
      Loss ~1e9'a kadar patlıyor, eğitim return'ü −580 civarına çöküyor (bkz. `figures/scratch/ablation_target.png`).
      *(koşu tamam: `results/scratch/dqn_notarget_smallbuf_s{0,1,2}.json`; src/dqn_scratch.py --no-target --buffer-size 2000)*

- **ACT III — Engineer the following, and you land.**
  Sinyali takip edilebilir kıl: **freeze it** (target network) + **decorrelate it** (replay buffer) +
  **keep sampling it** (epsilon). Full DQN (SB3, best checkpoint): **248.5**, %87 iniş, heuristic'i geçiyor.
  Ve biz bunu kütüphanesiz de çıkardık — kütüphane bizim yerimize yapmasın, biz yapalım diye:
  sıfırdan DQN (5 seed, 50k buffer) final return **216.8 ± 40.2**, 5 seed'den 3'ü solved (≥200); SB3 best-checkpoint
  248.5'in hemen altında, aynı dersi kütüphanesiz de çıkardığımızın kanıtı. Buffer sweep (3 seed): 50k → **216.8**,
  2k → **−52.1 ± 4.5**, 500 → **−20.0 ± 81.7** (küçük buffer çözemiyor).
  *(koşu tamam: `results/scratch/` ; figür `figures/scratch/scratch_curves.pdf`, `figures/scratch/ablation_buffer.pdf`)*

**Yay tek cümlede:** random (hiç takip etmez) → heuristic (takip eder ama öğrenmez) → tabular (öğrenir ama sinyali
böler) → naive deep (kendi hareketli sinyalini kovalar, patlar) → full DQN (sinyali sabitleyip dekorele eder, iner).

---

## 2. Slayt iskeleti (15 slayt)

Her slayt: **başlık (EN)** · tek-cümle mesaj (EN) · görsel · konuşma notu (EN, 2-3 cümle) · [hoca kancası].

---

**S1 — Title: "Landing on the Moon by Following a Signal"**
- Mesaj: *One environment, one scalar signal, three ways to follow it.*
- Görsel: `figures/env.png` (lander + flags) tam ekran, arkaplan.
- Konuşma: "This is LunarLander. Eight numbers in, one scalar reward out. Everything in this talk is about one
  idea our instructor keeps coming back to: everything is a signal, and learning is just following it."
- [Kanca — açılışta motto'yu HOCAYA ait olduğunu belirtmeden, onun diliyle kur; herkes tanısın.]

**S2 — "The Only Signal: LunarLander as an MDP"**
- Mesaj: *The world hands the agent 8 numbers and 1 reward — and absolutely nothing else.*
- Görsel: MDP tablosu (states/actions/transitions/reward/γ) — `report/main.tex` Table 1'den sadeleştir.
- Konuşma: "State is 8-dimensional and continuous: position, velocity, angle, angular velocity, two leg flags.
  Four discrete actions. We never see the physics; we only see the reward. So the whole problem is: follow this
  one signal well enough to land."
- [Kanca — "fully model-free: we don't know P" vurgusu, kontrol teorisi diline köprü.]

**S3 — "The Reward Is Dense, Not Sparse — and That Matters"**
- Mesaj: *Every step gives a shaping signal; the challenge isn't sparsity, it's credit assignment.*
- Görsel: reward denklemi (3 case) + $\Phi(s')-\Phi(s)$ potential-based shaping satırı (Ng 1999 cite).
- Konuşma: "A common mistake is to call this a sparse-reward problem. It isn't. The non-terminal term is
  potential-based shaping — a dense signal at every frame. The hard part is credit assignment: 400 small throttle
  decisions, and one scalar has to tell each of them whether it helped."
- [Kanca — Barış tuzak soru sorabilir ("sparse mı?"); bu slaytla önden kapatıyoruz = hazırlıklı görünürüz.]

**S4 — "Baselines: The Floor and the Ceiling"**
- Mesaj: *Random never follows the signal (−180.8); the hand-coded heuristic follows it perfectly (241.0) but never learns.*
- Görsel: iki küçük video yan yana — `videos/random.mp4` (dönerek düşüyor) + `videos/heuristic.mp4` (yumuşak iniş).
- Konuşma (Pedram, kendi işini anlatıyor): "I set up the environment and the baselines, so let me start here.
  Random is our floor: it ignores the signal and crashes, −180. The heuristic is our ceiling: a hand-written
  controller that follows the signal beautifully, 241. Getting these two numbers first was useful — before any
  learning, we knew exactly what 'bad' and 'good' look like. But the heuristic is engineered by hand and
  generalizes to nothing. Learning has to climb to this ceiling on its own."
- [Konuşmacı: Pedram — SB3 + environment kurulumunu KENDİSİ yaptı; "I set it up" sahipliğiyle konuşsun, bu onun
  gerçek işi. Baseline'ları o koşturdu.]

**S5 — "Idea 1: Put the Signal in a Table (Tabular Q-learning / SARSA)"**
- Mesaj: *Discretize the state, learn one value per box — the Q-learning from this course, unchanged.*
- Görsel: grid şeması (continuous → bins) + Q-learning update denklemi, TD error bracket kırmızıyla.
- Konuşma: "This is exactly the Q-learning from our lectures. The only trick is turning a continuous state into
  a finite table: 6 bins per variable, 186,624 cells. The bracket here is the TD error — the signal we chase,
  the gap between what we predicted and what actually happened."
- [Kanca — "this is literally the course's Q-learning table" (Barış: uygulama + derste çözdüğümüz şeyler).]
- [Konuşmacı: Hatice Nur — tabular + MDP temeli.]

**S6 — "Splitting the Signal Thin: Why the Table Fails"**
- Mesaj: *186,624 boxes, but each one gets almost no signal — and no box learns from its neighbours.*
- Görsel: `figures/curves.pdf` (a/b) — tabular eğrileri 200 çizgisinin çok altında; ayrıca "visited 14,860 / 186,624 cells" rakamı.
- Konuşma: "Q-learning reaches −4.6, SARSA −17. Far better than random, but nowhere near solved. Two reasons:
  the agents only ever visit about 8% of the cells, and every cell learns alone — a lesson at one height says
  nothing about a slightly different height. Right before touchdown, a landing and a crash fall in the same box."
- [Kanca — credit assignment + no generalization; "sinyali böldük" cümlesi.]

**S7 — "Idea 2: Replace the Table with a Network (DQN)"**
- Mesaj: *Same Q-learning target, but a neural net shares the signal across all similar states.*
- Görsel: MLP şeması 8→256→256→4 + "function approximation = signal generalization" alt başlık.
- Konuşma: "DQN changes one thing: swap the table for a network. Same max-target, same off-policy update. But
  now similar states share weights, so the signal learned in one state spreads to its neighbours. This is the
  one thing the table could never do."
- [Kanca — "the only difference from the course's Q-learning table is replacing the table with a net."]
- [Konuşmacı: Selim — buradan itibaren DQN + ablation + kapanış.]

**S8 — "Chasing a Moving Signal: Why Naive Deep Q Blows Up"**
- Mesaj: *If your target comes from your own net, you're chasing a reference you keep moving — positive feedback, instability.*
- Görsel: diyagram — ağ → hedef → ağ (geri besleme döngüsü); yanında `figures/scratch/ablation_target.png`
  (yeşil main yukarı tırmanırken kırmızı no-target eğrisi ~−580'e çöküyor).
- Konuşma: "Honestly, when we first read about the target network, we didn't get why it mattered — the update
  equation looks almost the same with or without it. So we just turned it off and watched. The target is computed
  from the very network you're updating, so the reference keeps moving, and the net chases itself until it blows
  up. Reading it didn't teach us this; breaking it did."
- [Kanca — KONTROL TEORİSİ dili burada: "moving reference", "feedback loop". Barış mekatronik kökenli, ama
  cümleyi ÖĞRENCİ ağzından kur — "a control engineer would recognize this" DEME, "once we saw the collapse it
  looked like a feedback loop that never settles" gibi KENDİ gözlemimiz olarak söyle.]
- Not (koşu tamam): agresif ablation = target OFF + **2k buffer** (planladığımız 500 değil; 2k'da da zaten tamamen
  çöküyor, o yüzden en net çöküş kombosu olarak bunu kullandık), sıfırdan DQN, 3 seed. Final return **−587.0 ± 0.0**,
  %0 iniş. Figür: `figures/scratch/ablation_target.png`.
- Konuşma notu — ALTIN ÖĞRENME ANI (sahnede söylenebilir, çok sahici): "Üç seed de birbirinin AYNISI −587.0'a düştü,
  ve ilk tepkimiz 'bir bug var' oldu. Baktık: değilmiş. Ağ patlayınca (loss ~1e9'a çıkıyor) her durumda aynı tek
  motoru seçen bir *dejenere politikaya* çöküyor — 60 adım boyunca sadece sol motoru ateşleyip dönerek düşüyor.
  Final eval'i sabit bir seed ile yaptığımız için (her seed aynı 100 başlangıç durumunu görüyor) ve politika
  duruma bakmadan hep aynı aksiyonu seçtiği için, üç koşu da *birebir aynı* 100 return'ü üretti. Yani eşitlik
  bir hata değil — çökmenin kendisinin imzası: öğrenme ölünce stokastiklik de ölüyor." (Kanıt: üç modeli yükleyip
  greedy rollout aldık; üçü de her adımda aksiyon 1'i seçiyor. Ağırlıklar farklı ama hepsi aynı çöküş deseninde.)

**S9 — "Fix 1: Freeze the Signal (Target Network)"**
- Mesaj: *Hold the target fixed for C steps — a stable set-point you can actually track.*
- Görsel: set-point diyagramı (donuk hedef çizgisi, C adımda bir sıçrama) + target update denklemi.
- Konuşma: "The first fix: freeze the target network for C steps. Now the reference stops moving between
  updates — a fixed set-point. In control terms, you can only track a reference that holds still long enough."
- [Kanca — "set-point" kelimesi; mekatronik dinleyiciye birebir.]

**S10 — "Fix 2: Decorrelate the Signal (Replay Buffer)"**
- Mesaj: *Consecutive frames are nearly identical; the buffer breaks the correlation so SGD gets near-i.i.d. samples.*
- Görsel: ardışık kareler (neredeyse aynı) → buffer → karışık mini-batch şeması.
- Konuşma: "Second fix: the replay buffer. Consecutive frames are almost the same image, but gradient descent
  wants independent samples. The buffer stores the past and samples randomly, decorrelating the signal — and as
  a bonus, each transition is reused many times. That's how DQN wins with 41× fewer environment steps."
- [Kanca — sample efficiency rakamı (41×) burada; data reuse = signal reuse.]

**S11 — "Our Buffer Sweep: How Much Decorrelation Do You Need?"**
- Mesaj: *Sweeping buffer size 50k → 2k → 500 isolates exactly how much the decorrelation trick buys you.*
- Görsel: `figures/scratch/ablation_buffer.pdf` (50k/2k/500 eğitim eğrileri) + `figures/scratch/ablation_final_bars.pdf`
  (dört grubun final return'ü, seed noktalarıyla).
- Konuşma: "This is our own contribution, and it started from a confusion. When we first ran the target-network
  ablation, we barely saw a difference — and we didn't understand why a trick everyone calls essential looked
  useless. Figuring that out *was* the project: the big 50k buffer was already stabilizing things and masking the
  effect. So we swept the buffer down, 50k → 2k → 500. With the full 50k buffer the agent solves it (216.8 ± 40.2,
  3/5 seeds solved); drop to 2k and it falls apart (−52.1 ± 4.5); drop to 500 and it's still broken (−20.0 ± 81.7),
  just noisier. Once the buffer is small, the target network suddenly matters. The buffer isn't
  optional bookkeeping — it's the thing that makes the signal followable at all."
- Konuşma notu — DÜRÜST ANOMALİ (sahnede söylenebilir): "Garip bir şey: 500-buffer ortalaması (−20) 2k'dan (−52)
  *daha iyi* görünüyor — monoton değil. Ama buna 'daha iyi' demeyeceğiz: 500'ün std'si 81.7, yani bu farkı tek bir
  şanslı seed (s0: +79.5) taşıyor, diğer ikisi −120 ve −19. Eğrilere bakınca 2k aslında daha yüksek tepelere
  çıkıyor (eval zirvesi ~210) ama şiddetle salınıp son ağırlıkta kötü bir noktada bitiyor; 500 daha alçak ve düz.
  *Tahminimiz* (kanıtlamadık): 500-buffer neredeyse on-policy davranıyor, 2k ise 'kötü ara bölge' — yeterince
  taze değil ama yeterince dekorele de değil. Bunu bir iddia değil, bir hipotez olarak işaretliyoruz."
- Not (koşu tamam): `results/scratch/dqn_{main,buf2k,buf500}_s{0,1,2}.json`; final mean±std: main 216.8±40.2,
  buf2k −52.1±4.5, buf500 −20.0±81.7.

**S12 — "Exploration: You Can't Follow a Signal You Never Sampled"**
- Mesaj: *Epsilon-greedy matters — our ablation shows the decay schedule swings the tabular result by ~65 points.*
- Görsel: `figures/ablations.pdf` (orta panel: ε decay fast/medium/slow).
- Konuşma: "You can't reinforce a solution you never tried. For the tabular agent the epsilon schedule is
  decisive: too slow and it never commits (−71), too fast and it stops exploring too early (−27), medium is best
  (−4). Exploration is literally going out to sample signal you don't have yet."
- [Kanca — "stick to your script" punchline burada (bkz. §Punchline'lar, P1).]

**S13 — "Does the Signal Stay Followed? The Stability Problem"**
- Mesaj: *Take the last network and one seed collapses to −588; a simple best-checkpoint rule fixes it.*
- Görsel: `figures/final_dist.pdf` (DQN-last uzun kötü kuyruk) + `videos/dqn_collapse.mp4` (tek aksiyon, spin).
- Konuşma: "This was our most useful lesson, and we almost deleted it. Seed 3 collapses — it picks the right
  engine every single step and just spins. Our first instinct was to drop that seed and report a nicer number.
  We kept it instead, because it's the thing we argued about the most: why does one run die late when four
  succeed? The mean crashes to 55.7. A one-line fix — keep the best checkpoint by validation instead of the last
  network — brings all five seeds to solved, 248.5. Following a signal isn't enough; you have to keep following it."
- [Kanca — Karpathy recipe: "evaluate, keep the best, don't trust the last step" = recipe disiplini. Ama
  "we followed Karpathy's recipe" diye uzmanlık taslamak yerine, kendi hatamızdan bu kurala vardığımızı anlat.]

**S14 — "From Scratch: We Rebuilt DQN Without a Library"**
- Mesaj: *Same course Q-learning, no Stable-Baselines3 — and it still lands.*
- Görsel: `figures/scratch/scratch_curves.pdf` (sıfırdan DQN vs SB3, aynı ayar, iki implementasyon overlay) +
  final return tablosu (bkz. aşağıdaki Not) + örnek iniş videosu (yeni kayıt, `videos/dqn_scratch.mp4`).
- Konuşma: "The SB3 version worked on day one, but we couldn't honestly say we understood it — a library doing
  the work isn't the same as us doing it. So I rewrote DQN from scratch: no RL library, just the Q-learning target
  from class plus the two fixes we just saw. It was slower and I got the target update wrong twice before the loss
  stopped exploding. It reaches 216.8 ± 40.2 over five seeds — three of five solved — right under the SB3
  best-checkpoint number of 248.5. When it finally landed too, that's when we
  actually believed the result is the method, not the library."
- Not (koşu tamam): sıfırdan DQN ana sonuç `results/scratch/dqn_main_s{0..4}.json`; final per-seed
  [216.6, 162.6, 248.7, 272.2, 184.1], mean **216.8 ± 40.2**, solved 3/5. Figür: `figures/scratch/scratch_curves.pdf`.
  Video `videos/dqn_scratch.mp4` henüz çekilmedi (opsiyonel; scratch model `.pt`'leri `results/scratch/`'te hazır).

**S15 — "Everything Was a Signal. We Just Learned to Follow It."**
- Mesaj: *Random ignores it, tabular splits it, naive deep chases it moving, engineered DQN freezes and decorrelates it — and lands.*
- Görsel: tek özet tablo — Random −180.8 / Tabular Q −4.6 / SARSA −17.0 / DQN-last 55.7 / DQN-best **248.5** / Heuristic 241.0 / Scratch DQN (kütüphanesiz) **216.8 ± 40.2** (3/5 solved).
- Konuşma: "So here's the whole arc on one slide. Random never follows the signal. The table splits it too thin.
  Naive deep chases a signal it keeps moving. Engineer the following — freeze it, decorrelate it, keep sampling
  it — and the agent lands above a hand-written expert. Everything was a signal. We just learned to follow it."
- [Kanca — açılış tezini AYNEN tekrarla; motto ile kapat. Mikrofonu bırak.]

---

## 2b. "What we didn't know / what we broke / what we learned" (opsiyonel kısa slayt veya kapanış-öncesi sözlü)

Bu üç itiraf sunumun dürüstlük omurgası. İstersen tek bir "What surprised us" slaytı yap, istersen ilgili
slaytlarda sözlü serpiştir (yerleri yukarıda işaretli). Hepsi overclaim'in TERSİ — kanıt seviyesiyle konuşan
öğrenci sesi. Sahnede söylenişleri (EN):

1. **Target network (S8):** *"We didn't understand why the target network mattered — on paper the update barely
   changes. We turned it off, watched it diverge, and only then got it."* → anlamak için kırdık.
2. **Seed-3 collapse (S13):** *"One of our five runs collapses late. We almost cut it to show a cleaner number —
   we kept it, because it's the result we argued about the most."* → saklamadık.
3. **The ablation that showed nothing (S11):** *"Our first ablation showed almost no effect, and that confused us.
   Finding out why — the big replay buffer was masking it — taught us more than the experiment itself."* →
   null-sonucun nedenini bulmak işin kendisiydi.

> Not: bunlar zayıflık değil. Bir yüzeysel sunumda bu üç an gizlenir; biz onları sahneye koyuyoruz çünkü
> gerçekten bunlarla boğuştuk. Barış'a "bu grup kopyalamamış, çözmüş" diyen tam da bu üç cümle.

---

## 2c. "If we had more time" (kısa slayt — iddiasız)

Hocaların sevdiği klasik öğrenci slaytı: ne yapardık, dürüstçe, abartmadan. Tek slayt, madde madde, hepsi
"would" kipinde — bitmiş iş gibi SUNMA.

- **Double / Dueling DQN** — DQN-last'taki aşırı iyimser Q tahminlerinin geç çöküşü azaltıp azaltmadığını test etmek.
- **PPO karşılaştırması** — value-based (DQN) vs policy-gradient (PPO) aynı bütçede; şimdilik future work olarak listeledik.
- **Reward shaping deneyi** — shaping terimini açıp kapayarak credit-assignment zorluğunun ne kadarının ondan geldiğini ölçmek.
- **Daha çok seed + non-uniform tabular grid** — 5 seed büyük etki için yetti ama küçük farklar (Q vs SARSA) için değil;
  tabular tarafta touchdown çevresinde daha ince bölme denerdik.

Sahne cümlesi (EN): *"None of this is done — it's the list we'd start with if the semester were longer."*

---

## 3. Üç konuşmacı dağılımı + geçiş cümleleri

| Konuşmacı | Slaytlar | Konu | Gerekçe |
|---|---|---|---|
| **Pedram Sotoudeh** | S1–S4 | Environment, MDP, reward (dense), baselines + SB3 referans sonuçları | SB3 + environment'ı KENDİSİ kurdu; o parçayı o anlatır ("I set it up"). |
| **Hatice Nur Tanrıverdi** | S5–S6 | Tabular Q-learning / SARSA, MDP temeli, neden tablo çözemiyor | Tabular kodu + MDP formülasyonu onun; dersin Q-learning'ine bağlar, kendi yazdığını anlatır. |
| **Ahmet Selim Fedakar** | S7–S15 | DQN, naive-deep çöküşü, target/buffer fix, ablation'lar, scratch DQN, sinyal kapanışı | Sıfırdan DQN + ablation'ları KENDİSİ yazdı; "bunu ben yazdım, şunu anlamak için şunu kırdım" sahipliğiyle anlatır. |

> **Sahiplik kuralı:** herkes KENDİ yaptığı işi kendi ağzından anlatır — "we did" değil, uygun yerde "I set this
> up / I wrote this / I broke this to see what happens". Başkasının yaptığı parçayı sunan kişi onu üstlenmesin.

### Geçiş cümleleri (İngilizce, sahnede söylenecek)

- **Pedram → Hatice (S4 sonu):**
  "So that's the floor and the ceiling. The question is whether an agent can climb from the floor on its own —
  Hatice will start with the simplest way to try: a table. Hatice?"
- **Hatice → Selim (S6 sonu):**
  "The table learns, but it splits the signal too thin to land. What if, instead of boxes, we let the signal
  spread across similar states? That's where Selim takes over with the network. Selim?"
- **Selim açılış (S7 başı):**
  "Thanks Hatice. From here on this is the part I spent most of my time on — the network, and everything we had
  to add to make it actually work. We change exactly one thing from the table, and then spend the rest of the talk
  figuring out why that one change isn't enough by itself."

---

## 4. Soru-cevap hazırlığı (Barış'tan muhtemel sorular + kısa cevaplar)

Cevaplar İngilizce verildi (sahnede böyle söylenecek); parantez içi Türkçe koçluk.

> **Q&A ALTIN KURALI (ÖNCE OKU):** Biz öğrenciyiz, her şeyi bilmemize gerek yok ve Barış bunu bekliyor.
> Bir şeyi bilmiyorsak DÜRÜST söyle, sonra tahminimizi İŞARETLE: *"We don't know that for sure yet, but our
> guess would be..."* Uydurma kesin cevap vermek, "bilmiyoruz ama şöyle düşünüyoruz" demekten çok daha kötü.
> Dil "we tried X, we saw Y" olsun — konferans-uzmanı cümlesi değil, deneyip gördüğümüz şey.

1. **"Why DQN and not PPO / policy gradient?"**
   "We picked DQN because it's the direct neural step up from the Q-learning we did in class — same value-based
   target, so comparing it to the table is apples-to-apples for us. PPO is a different family; we didn't want to
   change two things at once. We'd genuinely like to run PPO next, it's on our future-work list." *(Barış: ders +
   uygulama felsefesi; Q-learning'e bağla; "we didn't want to change two things at once" = öğrenci mantığı, dürüst.)*

2. **"Is the reward sparse or dense?" (TUZAK)**
   "Dense. The non-terminal term is potential-based shaping, Ng 1999, a signal at every step. The difficulty is
   credit assignment and exploration, not sparsity." *(S3'te zaten önden kapattık.)*

3. **"Why is the seed variance so high for DQN-last?"**
   "Because one of five seeds collapses late in training — seed 3 drops to −588. A single catastrophic seed blows
   up the std to 326. Best-checkpoint selection removes that tail and the std falls to 20." *(final_dist.pdf göster.)*

4. **"Your target-network ablation showed almost no difference (205 vs 199). Doesn't DQN need it?"**
   "That result honestly confused us at first too. What we found is that in this setting the 50k replay buffer is
   already doing a lot of the stabilizing, so it was hiding the target network's effect. To check that, we ran a
   harsher ablation — target off AND a tiny 500-buffer — and there the agent collapses. So our read is: the target
   network does matter, the easy setting just masked it."
   (Agresif ablation sayısı: target OFF + 2k buffer, sıfırdan DQN, 3 seed → final **−587.0**, %0 iniş; main 50k
   buffer aynı kodda 216.8. Üç seed'in de birebir −587.0'a düşmesi dejenere politikanın imzası — sabit eval seed +
   duruma bakmayan tek-aksiyon politika; istenirse S8 konuşma notundaki açıklama kullanılır.)

5. **"Why does the tabular grid resolution behave irregularly (B=6 worst)?"**
   "We think the bin-edge positions matter as much as the count — especially near touchdown where a landing and a
   crash can share a cell. We didn't isolate edge placement, so we flag it as a limitation, not a claim." *(overclaim etme.)*

6. **"Q-learning vs SARSA — which is better?"**
   "We can't claim a winner. Q-learning's final lead (12 points) is smaller than the seed-to-seed std. Under greedy
   evaluation with ε=0.01 at the end, the two targets nearly coincide." *(dürüst cevap; Barış bunu sever.)*

7. **"How is your from-scratch DQN different from Stable-Baselines3?"**
   "Same algorithm — Q-learning target, target network, replay buffer, Huber loss. We wrote it without the library
   to prove we understood each component. It reaches 216.8 ± 40.2 over five seeds (3/5 solved), right under the
   SB3 best-checkpoint 248.5, confirming the result is the method, not the library." *(SB3'ü değil, anlamayı doğruluyor.)*

8. **"Why 5 seeds? Isn't that too few?"**
   "Five is enough for the big effect — DQN vs tabular is a 250-point gap, far above the 20-30 point std. It's not
   enough for the small ones, which is exactly why we don't claim Q-learning beats SARSA or that target-C=250 beats
   C=1 in the main setting." *(limitation'ı dürüst söyle.)*

9. **"What does the collapse actually look like?"**
   "The collapsed seed picks the right engine every single step, so the lander just spins and crashes in ~60 steps.
   We retrained the seed deterministically to confirm it. Video on the website." *(dqn_collapse.mp4 oynat.)*

10. **"Could you have beaten the heuristic by more?"**
    "We don't know for sure — we didn't run it. Our guess is yes: Double DQN and a decaying learning rate would
    probably kill the late collapses, and a non-uniform grid would help the tabular agents. But that's a
    hypothesis, not a result we can show today." *(mütevazı + "don't know, but our guess is" kuralını canlı uygula.)*

---

## 5. Hoca kancaları (ayrı bölüm — hangi slaytta nasıl)

Barış Özcan profiline özel; her kancanın yeri ve dozu:

- **Lane-tracking köprüsü (mekatronik / OTOKAR MSc, 2011 multi-sensor lane departure).**
  Yer: **S8 veya kapanış S15**, tek cümle, yalakasız. Önerilen cümle:
  > *"Lane keeping is signal-following too — we're just landing a craft instead of holding a lane; only the road is vertical."*
  Doz: BİR kez, geçerken. Zorlamayın; "biliyoruz ki siz..." demeyin, sadece paralel kurun.

- **Kontrol teorisi dili (error signal / set-point / feedback instability).**
  Yer: **S8 (feedback instability), S9 (set-point), S2 (model-free)**. Bu dil tüm teknik slaytların alt tonu.
  En güçlü kanca bu — mekatronik köküne doğrudan hitap; TD error'ı "error signal" diye adlandırmak bedava puan.

- **Karpathy "A Recipe for Training Neural Networks" (CMP4509 W6'da Barış atıf yapıyor).**
  Yer: **S13 (stability / best-checkpoint)**. Recipe'yi uzmanlık rozeti gibi takmak yerine, kendi sürecimizin
  ona DENK düştüğünü fark ettiğimizi söyle — bu çok daha sahici:
  > *"We didn't plan it this way, but looking back our process matched the 'recipe' from class: random baseline first,
  >  then one seed, then five seeds with variance — and after seed 3, we stopped trusting the last training step."*
  Doz: bir cümle; "we didn't plan it, but looking back" çerçevesi öğrenciyi uzman taklidinden kurtarır.

- **"Uygulama + derste çözdüğümüz şeyler" (Barış'ın ders/sınav felsefesi).**
  Yer: **S5 ve S7**. "This is literally the course's Q-learning table" (S5) ve "the only difference is replacing
  the table with a net" (S7). Dersle süreklilik = Barış'ın istediği çerçeve.

- **Motto sahipliği.**
  Yer: **S1 açılış + S15 kapanış**. Motto'yu Barış'ın diliyle kurun; ismini anmadan onun dünya görüşünü sahneye
  koyun. Kapanışta AYNEN tekrarlayın — çerçeve kapanır.

---

## 6. Punchline adayları (espri katmanı — ama öğrenci ağzına yakışan, TED-talk değil)

Her biri BİR teknik noktaya bağlı olmalı; bağlanmayan esprı yok. Ton kuralı: espri, öğrencinin kendi
gözleminden çıkmış gibi dursun ("şunu fark ettik ki...") — sahneden tebliğ eden motivasyon-konuşmacısı gibi
DEĞİL. Bir espri fazla cilalı / fazla "mikrofon-drop" duruyorsa yumuşat veya yedeğe al.
**[ÖNERİLEN]** işaretliler sahnede kullanılacak; gerisi yedek.

- **P1 [ÖNERİLEN] — "Stick to your script, and you'll never learn."**
  Bağlandığı nokta: **saf greedy policy / exploration (S12)**. Hiç keşfetmeyen ajan, denemediği çözümü
  pekiştiremez. Esprili ama tam yerinde: ε-greedy'nin neden şart olduğunu tek cümlede verir.

- **P2 [ÖNERİLEN] — "My way or the highway? Actually, the highway *is* how you learn."**
  Bağlandığı nokta: **exploration (S12)** veya **off-policy (S5)**. Rastgele sapmalar (highway) olmadan öğrenme yok.
  P1 ile aynı slaytta ikisini arka arkaya kullanmayın — birini seçin; P2 daha güçlü, P1 yedek.

- **P3 [ÖNERİLEN] — "The hardest part isn't the fall. It's not moving once you've landed."**
  Bağlandığı nokta: **tabular "never finishing" failure (S6)** — lander iner ama motoru kapatmayı öğrenemez,
  1000 adım boyunca durur, +100 hiç gelmez. Hem esprili hem gerçek bir failure mode'u anlatır. Çok güçlü, gerçek
  videoyla (`sarsa.mp4`) eşlenir.

- **P4 [YEDEK] — "You can't chase a target that keeps running away from you."**
  Bağlandığı nokta: **naive-deep instability / moving target (S8)**. Net ama P3/P2 kadar sürpriz değil; S8'de
  kontrol-teorisi dili zaten bunu söylüyor, tekrar riski var.

- **P5 [YEDEK] — "The hand-written expert scored 241. The thing that taught itself scored 248 — and honestly that surprised us."**
  Bağlandığı nokta: **DQN > heuristic (S15)**. Öğrenen ajanın el yapımı uzmanı geçmesi. ESKİ hali ("248 points.
  The expert we were supposed to imitate scored 241.") fazla Jobs "one more thing" mikrofon-drop'uydu; "honestly
  that surprised us" ekiyle öğrenci gözlemine indirdik — aynı nokta, taklit cilası yok. Kapanışta motto'dan önce.
  ÖNCE/SONRA: *önce* mikrofon-drop iddiası; *sonra* dürüst şaşkınlık.

**Sahne önerisi:** P2 (S12) + P3 (S6) + P5 (S15 kapanış). Üçü yeter; fazlası espriyi ucuzlatır. Hepsi öğrenci
gözleminden çıkmış gibi söylenmeli, tebliğ gibi değil.

---

## 7. Yapılacaklar listesi (placeholder → gerçek sayı haritası)

### Placeholder'lar hangi koşudan doldu (HEPSİ TAMAM — 2026-11-21)
- `notarget_smallbuf` (S8) → **agresif ablation** TAMAM: sıfırdan DQN, target OFF + buffer **2k** (plan 500'dü;
  2k'da da tamamen çöktüğü için en net çöküş kombosu olarak bu kullanıldı), 3 seed → final **−587.0 ± 0.0**, %0.
  Çıktı: `results/scratch/dqn_notarget_smallbuf_s{0,1,2}.json`; figür `figures/scratch/ablation_target.{png,pdf}`.
- `buffer sweep` (S11) → **buffer-size taraması** 50k / 2k / 500, 3 seed TAMAM: 216.8 / −52.1 / −20.0.
  Çıktı: `results/scratch/dqn_{main,buf2k,buf500}_s{0,1,2}.json`; figür `figures/scratch/ablation_buffer.{png,pdf}` +
  `figures/scratch/ablation_final_bars.{png,pdf}`.
- `scratch_dqn ana sonuç` (S14, S15, Q&A 7) → **sıfırdan DQN** final **216.8 ± 40.2** (5 seed, 3/5 solved) vs SB3 248.5.
  Çıktı: `results/scratch/dqn_main_s{0..4}.json`; figür `figures/scratch/scratch_curves.{png,pdf}`.

### Yeniden çekilecek videolar
- Scratch DQN'in başarılı inişi (S14) — yeni kayıt, `videos/dqn_scratch.mp4`.
- **Before/after AYNI ajan** prensibi: agresif ablation çöküşü (S8) ile fix'li iniş (S14) karşılaştırması aynı
  seed/ajandan gösterilmeli ki fark inandırıcı olsun. (Mevcut `dqn_collapse.mp4` SB3 seed-3; scratch için ayrı kayıt gerek.)

### Rapordaki `[fill in]` hatırlatmaları (`report/main.tex`)
- **§Team Contributions** (satır ~405): Selim / Hatice / Pedram katkıları `[fill in]` — sunumdaki dağılımla (bkz. §3)
  tutarlı doldur: Selim=scratch DQN+ablation, Hatice=tabular+MDP, Pedram=env+baseline+SB3.
- **§AI Use Declaration** (satır ~416): `[fill in honestly]` — dürüst doldur (kod/debug/rapor/website yardımı),
  imza + tarih. Her üye tüm parçaları açıklayabilmeli (raporun kendi notu).
- `report/main.tex` repourl/websiteurl placeholder (satır 40-41) gerçek GitHub kullanıcı adıyla değişecek.

### Sunum öncesi son kontrol
- Doğruluk muhafızı (§0) üç cümlesini üç konuşmacı da ezberledi mi.
- Her placeholder ya gerçek sayıyla dolu ya da slayttan çıkarılmış (boş `[PLACEHOLDER]` sahnede GÖRÜNMESİN).
- Motto açılış (S1) ve kapanış (S15) birebir aynı cümle.
- Üç dürüstlük anı (§2b: target-off, seed-3, maskelenen ablation) ya slaytta ya sözlü yerinde duruyor mu.
- "If we had more time" slaytı (§2c) eklendi mi, ve "would" kipinde / iddiasız mı.
- Q&A altın kuralı (§4 başı): bilmediğimizde "we don't know yet, but our guess is..." — üç konuşmacı da biliyor mu.
- Her konuşmacı KENDİ yaptığı işi "I" diliyle sahipleniyor mu (§3 sahiplik kuralı); başkasının işini üstlenmiyor mu.
- Ton kontrolü: hiçbir cümle "sektör uzmanı" gibi durmuyor; hepsi "merak edip deneyen öğrenci" sesinde.
