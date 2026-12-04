# CMP4501 — Sunum Konusma Metni (13 slayt, ~12-13 dk)

---

## AHMET SELIM — Slide 1 (~0:45)

*(SLAYT 1 — baslik ekranda; kameraya bak, slayti okumadan)*

> Hello everyone. I am Ahmet Selim Fedakar, and with Hatice Nur Tanriverdi and Pedram Sotoudeh, this is our reinforcement learning project for CMP4501: teaching an agent to land on the moon. Our one-line summary is on the screen: everything the agent gets is a signal, and learning is the discipline of following it. We wrote a Deep Q-Network from scratch — no RL library — made it land, and then took it apart, piece by piece, to show what every part is for. Pedram starts with the environment.

---

## PEDRAM — Slides 2–3 (~3:00)

*(SLAYT 2 — sol sutundaki uc maddeyi sirayla; sagdaki reward listesinde yakit satirini ozellikle goster)*

> Thank you, Selim. I am Pedram Sotoudeh, and my part is the environment and our reference points.
>
> The environment is Gymnasium's LunarLander. Every frame, the agent sees eight numbers — position, velocity, angle, angular velocity, and two flags for leg contact. And every frame it picks one of four actions: do nothing, left engine, main engine, right engine. Notice what is missing: there is no "land" action. Landing is not something the agent does — it is a consequence of firing the right engines at the right times. An episode ends on landing, crashing, flying out of bounds, or after a thousand steps, and the task counts as solved at an average return of plus two hundred.
>
> The reward, on the right, is dense and shaped: every frame rewards getting closer, slower and straighter; each leg on the ground pays plus ten; landing pays plus one hundred, crashing minus one hundred; and fuel costs — zero point three per main-engine frame. So one signal carries two kinds of teaching: the terminal rewards say what to achieve, and the small penalties say how not to waste. Keep that sentence in mind — Selim will test it with an experiment later.

*(SLAYT 3'e gec — tabloyu yukaridan asagi; son iki satirda yavasla)*

> Before any learning, we fixed our reference points. A random agent scores about minus one eighty. A hand-written heuristic controller — rules, no learning — scores two forty-one. And the industry library, Stable-Baselines3 DQN, gives us two numbers, and this is important: its best checkpoint scores two forty-eight, but its last network only fifty-five, because one seed collapses late in training. Which number you quote is a reporting decision. We quote both — and when Selim shows our own agent, we compare it at its last state, the harder test. Now, why is learning this hard at all? Hatice.

---

## HATICE — Slides 4–5 (~3:00)

*(SLAYT 4 — uc zorlugu teker teker, acele etmeden)*

> Thank you, Pedram. I am Hatice Nur Tanriverdi, and my part is the learning problem itself — and the first, failed, attempt to solve it.
>
> Reinforcement learning is hard for three reasons, and our project meets all three. First, credit assignment: the agent acts hundreds of times and the big reward arrives at the end — which of those actions earned it? Second, exploration: a policy can only be improved by experience it generates. A solution you never sample can never be reinforced. And third, the moving target: we learn the value of a state from our own estimate of the next state — a guess from a guess — while our own improving policy keeps shifting the data underneath us. Formally, all of this lives in a Markov Decision Process, and everything circles one fixed point: the Bellman equation.

*(SLAYT 5'e gec — once sol madde listesi, sonra sagdaki kucuk tablo)*

> Our first attempt was the course's classic: tabular Q-learning and SARSA, written by hand. The state is continuous, so we discretized: six bins per dimension — one hundred eighty-six thousand boxes, each with its own Q-row. The result is on the table: Q-learning minus four point six, SARSA minus seventeen. Not even close to solved. And the reason matters more than the number: splitting a continuous signal into boxes leaves almost no data per box. Most of the table is never visited, and a box learns nothing from its neighbors. The lesson that motivates deep RL: we do not need a bigger table — we need generalization. Similar states should share what they learn. And that is exactly what a neural network adds. Selim, over to you.

---

## AHMET SELIM — Slides 6–12 (~5:00)

*(SLAYT 6 — denklemi goster, sonra dort maddeyi sirayla)*

> Thank you, Hatice. My part: the Deep Q-Network itself, written from scratch in about two hundred sixty lines of plain PyTorch. One sentence of theory, on the screen: the network learns the value of each action by pushing its prediction toward reward plus the discounted value of the next state — the Bellman target. The gap between prediction and reality is the TD error, and following it is all the learning there is.
>
> Three engineering choices make that stable. The replay buffer — consecutive frames are nearly identical, but gradient descent assumes independent samples, so we store transitions and sample random batches to decorrelate the signal. And this is only legal because Q-learning is off-policy: it can learn from any past experience. The target network — a frozen copy, refreshed every two hundred fifty steps, because without it the agent chases a reference that moves every update. And epsilon-greedy exploration, decaying from one to zero point one over the first eighteen thousand steps. One more choice, on purpose: we used the exact hyperparameters of the library reference.

*(SLAYT 7'ye gec — grafikte iki egrinin ust uste bindigini goster)*

> Because that gives us a correctness check: same settings, two implementations. If our curve overlaps the library's, our code is probably right. It does. Final score: two hundred sixteen point eight, averaged over five seeds, three of five solved. And note the shaded band — RL is seed-sensitive, so we always report mean and standard deviation, never a lucky single run.

*(SLAYT 8'e gec — cokus egrisini goster; "-587" sayisinda dur)*

> Then we started removing parts. Take away the target network and shrink the buffer, and the agent does not get worse — it collapses to minus five hundred eighty-seven. Here is my favorite detail: all three seeds collapse to the exact same number. That is not a bug. The Q-values diverge toward ten to the tenth, the policy degenerates to firing one engine forever, and on a fixed evaluation seed, three differently-broken networks replay the identical disaster. Breaking it this cleanly taught us more than the version that worked.

*(SLAYT 9'a gec — videonun kalbi; once grafigi, sonra tabloyu yukaridan asagi)*

> You asked in class to see exploration strategies compared — here are four, same network underneath, three seeds each. Decaying epsilon wins: explore everything while you know nothing, then exploit. Constant epsilon comes close but pays an exploration tax forever — a random thruster during final approach is expensive. Pure greedy never recovers from its first wrong beliefs, exactly Hatice's point: data you never generate cannot improve you. And Boltzmann — sampling actions by their estimated value — looks the smartest and performs the worst, minus eight point seven with huge variance. The reason is instructive: softmax is scale-sensitive. Our Q-values grow into the hundreds, so the policy turns near-deterministic long before its estimates deserve that confidence. A method with more knobs is not better until its knobs are set.

*(SLAYT 10'a gec — Pedram'in cumlesine geri baglan)*

> And Pedram's claim about the reward — we tested it. We cancelled the fuel penalty in the training signal only, and scored both agents under the native rules. The fuel-blind agent still lands almost as often, seventy-one versus seventy-three percent — but it burns fuel freely, and the waste drops it below the solved line. So the fuel penalty is not what teaches landing; it is what makes landing efficient. That is reward design in one experiment.

*(SLAYT 11'e gec — GIF'ler oynuyor; soldan saga)*

> Here is the whole project as a picture: the same agent, the same terrain, three moments of training. Fifteen thousand steps: it hovers, afraid to commit, and times out. Sixty thousand: it lands — slowly, wobbling, burning fuel for nineteen seconds. One hundred fifty thousand: a clean descent in three and a half seconds. Nothing changed between these except ninety minutes of following a signal.

*(SLAYT 12'ye gec — tabloda kendi satirimizi ve SB3'un iki satirini goster)*

> Everything on one table. Our from-scratch DQN at its last state sits between the library's two numbers — and we did not tune to beat the library, we tuned to match it. Twenty-six scratch runs, thirty-six baseline runs, all reproducible on a laptop CPU at nine minutes per run. The repository README is the full report, with every command.

---

## KAPANIS — Slide 13 (~0:45)

*(SLAYT 13 — sirayla, kisa ve tempolu)*

**Selim:**

> Each of us takes one lesson home.

**Pedram:**

> Mine: which number you report is itself a decision — quote both checkpoints.

**Hatice:**

> Mine: a bigger table is not learning — generalization is.

**Selim:**

> And mine: remove a part to learn what it was for — and explore before you exploit.

**Biri (kim denk gelirse):**

> Thanks for watching.

*(3 sn sessiz bekle — kurgu payi. KAYIT BITTI.)*
