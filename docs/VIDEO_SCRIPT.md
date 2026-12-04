# CMP4501 — YouTube Anlatim Videosu Metni (~6-7 dk, Ingilizce)

Amac: README'nin "insan sesli" hali — Baris'in actiginda "hmm iyimis" diyecegi video.
Format: Selim kamera + ekran kaydi karisik (QuickTime/OBS; ya da tek kisilik Zoom/Teams ekran+yuz baloncugu).
Ekranda gezilecek seyler SIRAYLA: repo README · figures/scratch/ grafikleri · videos/ klipleri.
Yukleme: YouTube **unlisted** → link README'nin Videos bolumune.
Metni okuma, anlat; takilinca cumle basindan tekrar al, kurguda kesilir.

---

*(ACILIS — KAMERA; arkada ekranda videos/stage_final_150k.mp4 dongude oynasin)*

> Hi, I am Ahmet Selim Fedakar. What you see behind me is a neural network landing a spacecraft — a clean, three-and-a-half-second descent. Ninety minutes of training earlier, the same network could not do this at all. This video is the story of how it learns, what breaks it, and what we measured along the way — all from a DQN we wrote from scratch, no RL library. Everything in this video is in our README; I will just walk you through it.

*(EKRANA GEC — repo README en ustte; mermaid semaya kadar yavas scroll)*

> This is our project for CMP4501, by Hatice Nur Tanriverdi, Pedram Sotoudeh and me. The environment is Gymnasium's LunarLander: the agent sees eight numbers — position, velocity, angle, leg contact — and picks one of four actions every frame: fire left, fire main, fire right, or do nothing. Landing is not an action; it is a consequence. The task counts as solved at an average return of plus two hundred.

*(README "Method" bolumune scroll; denklem ekranda)*

> The agent is a Deep Q-Network. One sentence of theory: the network learns the value of each action in each state by pushing its prediction toward reward plus the discounted value of the next state — the Bellman target. The gap between prediction and reality is the TD error, and following that signal is literally all the learning there is. Our course motto fits in one line: everything the agent gets is a signal, and learning is the discipline of following it.
>
> We wrote all of it in about two hundred sixty lines of plain PyTorch — replay buffer, target network, exploration, the loop. And we used the exact hyperparameters of the Stable-Baselines3 reference, for one reason:

*(figures/scratch/scratch_curves.png ac — iki egri ust uste)*

> if our curve overlaps the library's curve, our implementation is probably correct. It does. Final score: two hundred sixteen point eight, averaged over five seeds, three of five solved — same league as the library's own last-network result.

*(figures/scratch/ablation_target.png ac — cokus egrisi)*

> Then we started removing parts, to show what each part is for. This is the fun one: take away the target network and shrink the replay buffer, and the agent does not just get worse — it collapses to minus five hundred eighty-seven. Here is the detail I love: all three seeds collapse to the exact same number. That is not a bug. The Q-values diverge toward ten to the tenth, the policy degenerates to firing a single engine forever, and on a fixed evaluation seed, three differently-broken networks replay the identical disaster. When you remove the part that stabilizes learning, you do not get a weaker student — you get the same wreck, every time.

*(figures/scratch/ablation_exploration.png ac — DORT egri; bu bolum videonun kalbi, acele etme)*

> Our instructor asked in class to see exploration strategies compared, so here are four, same network underneath, three seeds each. Green: epsilon-greedy with decay — explore everything at the start, settle to ten percent randomness. It wins, two sixteen. Blue: constant epsilon — never commits fully; it keeps paying an exploration tax forever, a random thruster firing during final approach is expensive — one ninety-six. Red: pure greedy, no exploration at all — ninety-five, and it never recovers from its first wrong beliefs, because a policy cannot be improved by data it never generates. And purple: Boltzmann exploration, which weights actions by their estimated value. On paper the smartest of the four; in our table, the worst — minus eight point seven, with one seed at minus one seventy. The reason is instructive: softmax is scale-sensitive, and LunarLander's Q-values grow into the hundreds, so the policy turns near-deterministic long before its estimates deserve that confidence. A method with more knobs is not better until its knobs are set.

*(figures/scratch/ablation_reward.png ac)*

> One more experiment, on reward design. LunarLander charges fuel: every main-engine frame costs zero point three. We cancelled that penalty in the training signal only, and evaluated both agents under the native rules. Result: the fuel-blind agent still lands almost as often — seventy-one versus seventy-three percent — but it burns fuel freely on the way down, and the waste drops it below the solved line. So the fuel penalty is not what teaches landing. It is what makes landing efficient. That is reward design in one sentence: the big terminal rewards say what to achieve; the small penalties say how not to waste.

*(videos/ klasorunden SIRAYLA oynat: stage_early_15k.mp4 → stage_mid_60k.mp4 → stage_final_150k.mp4; konusma kliplerin ustune)*

> And here is all of that as a picture — the same agent, the same terrain, three moments of training. Fifteen thousand steps: it hovers, afraid to commit, and times out without landing. Sixty thousand: it lands — slowly, wobbling, burning fuel for nineteen seconds. One hundred fifty thousand: a clean, confident descent in three and a half seconds. Nothing changed except ninety minutes of following a signal.

*(KAMERAYA DON — kapanis)*

> Everything here reproduces on a laptop CPU — one run is nine minutes, the README has every command. The code, the twenty-six runs, the figures and these clips are all in the repository, linked below. Thanks for watching.

---

## Cekim notlari
- Sure hedefi 6:00-7:00. En uzun bolum exploration (~1:30) — orasi Baris'in derste actikca actigi konu, kisaltma.
- Sayilar ezber: 216.8 / 196.3 / 95.8 / -8.7 · cokus -587 uc seed ayni · yakit 71% vs 73% · asamalar -34.9 / +175.3 / +258.7.
- Yanlis soyleme muhafizlari: reward "sparse" DEGIL (shaped) — "sparse" kelimesini hic kullanma; Boltzmann "kotu yontem" degil "ayarsiz knob"; SB3 karsilastirmasi "yenmek icin degil eslemek icin".
- Video bitince: YouTube'a unlisted yukle → README Videos bolumunun sonuna "Narrated walkthrough (7 min): <link>" satiri ekle.
