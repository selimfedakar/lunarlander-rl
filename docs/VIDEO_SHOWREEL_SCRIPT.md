# Narration script: "Teaching a neural network to land on the Moon"

**Video:** `videos/showreel/showreel_full.mp4` (5:02, 1920x1080, silent). Built by
`python src/make_showreel.py`. The timecodes below come from
`videos/showreel/timeline.md`, which the same script generates. They are exact,
not estimates.

Every frame shows the real agent: the renderer draws the environment's actual
physics state. LANDED / CRASHED / TIMED OUT come from the terminal reward (+100
landed, −100 crashed, 1000 steps = timed out).

**Pace:** each block fits ~140 words per minute with room to breathe. If you finish
early, stay quiet; the landings carry the silence. **Bold lines** belong to a
specific on-screen moment, so wait for it.

**Face camera:** the top-right circle is kept empty for you (see "Recording" at the
end).

---

### 0:00 – 0:09 · Title card
> For our AI course, we taught a neural network to land on the Moon. Every frame
> is the real agent.

### 0:09 – 0:17.6 · RANDOM
> First, the competition. A random agent: no rules, no learning.
> **(0:15, CRASHED)** Eighty points below zero.

### 0:17.6 – 0:30.6 · HAND-WRITTEN RULES
> Next, hand-written rules. An engineer wrote exactly what to do: if you tilt,
> correct; if you fall fast, brake.
> **(0:28, LANDED)** It can't outgrow its author.

### 0:30.6 – 0:44.3 · TABULAR Q-LEARNING
> Tabular Q-learning from our lectures splits the world into a hundred
> eighty-six thousand boxes, too coarse to tell "almost landed" from "about to
> crash."
> **(0:42, TIMED OUT)** It just hovers.

### 0:44.3 – 0:54.7 · SARSA
> SARSA, its on-policy sibling: same table, same problem.
> **(0:52, CRASHED)** Off the pad, tipped over.

### 0:54.7 – 1:02.9 · DQN, STABILIZERS REMOVED
> Our own network, with its two stabilizers removed.
> **(1:00, CRASHED)** Its value estimates exploded during training.

### 1:02.9 – 1:08.9 · OUR CONTENDER (card)
> Our contender: a small network, written from scratch, that knows nothing.

### 1:08.9 – 1:27.6 · Step 2,000 · three crashes
> Step two thousand. It sees eight numbers: position, speed, angle, two leg
> sensors.
> **(1:15, crash)** Four buttons: nothing, left, main, or right engine. No "land"
> button.
> **(1:20, crash)** Landing is just the right buttons at the right time.
> **(1:26, crash)**

### 1:27.6 – 2:15.0 · Steps 5,000 → 30,000 · the hovering plateau (five TIMED OUTs)
> Over the next thirty thousand steps, it stops crashing, but it doesn't land. It
> hovers and waits for the clock.
>
> Every frame, the game scores it: points for approaching the pad and slowing
> down, plus a hundred for landing, minus a hundred for crashing. It learned that
> crashing is expensive before it learned how to land.
>
> Underneath, the network estimates Q of s and a: how much future reward each
> button is worth. After each move, it nudges that guess toward the reward plus
> its own discounted estimate of what comes next. That's the Bellman update we
> traced in class.

### 2:15.0 – 2:28.1 · Step 40,000 · attempt #143 · FIRST LANDING (real time)
> Step forty thousand, attempt one hundred forty-three. Real time.
> **(2:24, LANDED)** Its first real landing: two hundred five points.

### 2:28.1 – 2:42.1 · Step 50,000 · the relapse (TIMED OUT)
> Ten thousand steps later, it's hovering again. The network chases its own
> predictions, and every update moves the target.
> **(2:38, TIMED OUT)** That's the instability we had to fix.

### 2:42.1 – 3:20.0 · Steps 60,000 → 120,000 · the landings get clean
> Two parts fixed that instability.
> **(2:48, LANDED)** Sixty thousand: it lands, wobbly but on the pad. First, a
> target network: a frozen copy that holds the target still.
> **(2:57.6)** Eighty thousand: two sixty.
> And a replay buffer: fifty thousand past moves, sampled at random, so it
> doesn't only learn from the last few seconds.
> **(3:08.6)** A hundred thousand: two twenty-five.
> Remove both parts, and you get the agent that crashed earlier.
> **(3:17.2)** A hundred twenty: two forty-four.

### 3:20.0 – 3:26.1 · Step 140,000 · CRASHED
> One forty thousand. **(3:22, CRASHED)** A hard crash. Good isn't perfect.

### 3:26.1 – 3:37.1 · Step 150,000 · final agent · real time
> One fifty thousand. Real time.
> **(3:28.6, lift-off)** Three and a half seconds.
> **(3:32.1, LANDED)** Both legs down, between the flags.

### 3:37.1 – 4:14.8 · Split screen · the exploration comparison our instructor asked for
> The experiment our instructor asked for. Left: never explored. Right: explored,
> then faded.
> **(3:43.6)** Left crashes, right lands.
> The left one always pressed its current best guess. The right one started
> fully random, then dropped to ten percent.
> **(3:58.1)** Here, both land. Never exploring isn't hopeless, just unreliable.
> Across three training runs: ninety-six for never explored, two seventeen for
> explored.
> **(4:10.3)** You can't learn what you never try.

### 4:14.8 – 4:39.8 · The training curve draws itself
> All four hundred seventy-five attempts in one curve. It's noisy because during
> training it still presses a random button one time in ten. That's the price of
> exploring. Even late in training, it still has bad runs.
> With exploration off, it averages two seventeen, above the solved line.

### 4:39.8 – 4:50.8 · THE SCOREBOARD
> Hand-written rules still win. But they were told exactly what to do. Our
> network was told nothing, and reached the same league.

### 4:50.8 – 5:01.8 · SAME NETWORK, FOUR WAYS TO EXPLORE
> Four ways to explore, one winner: explore boldly while you know nothing, then
> trust what you've learned. Code and report are linked below.

## Recording (face camera + voice)

1. Open `videos/showreel/showreel_full.mp4` fullscreen.
2. Start your camera recording (QuickTime: File → New Movie Recording; choose
   the best mic in the dropdown next to the record button).
3. **Clap once at the exact moment you press play on the showreel.** That clap is
   the sync point.
4. Read the script while watching. If you stumble, keep going; we can cut later.
5. Stop the recording after the last card.

Then one command combines them (no re-render, ~2–3 minutes):

```bash
cd /Users/selimfedakar/bau_2026_2027_guz/CMP4501/lunarlander-rl
.venv/bin/python src/add_facecam.py --camera ~/Desktop/narration.mov --offset <clap time in seconds> --mirror
```

Output: `videos/showreel/showreel_narrated.mp4`. Send me the camera file and I
will find the clap and set `--offset`.

## YouTube (suggested)

- **Title:** I taught a neural network to land on the Moon (DQN from scratch, 475 attempts)
- **Description, first lines:** Course project for CMP4501 Introduction to AI
  (Bahçeşehir University). A Deep Q-Network written from scratch, no RL library,
  learns LunarLander. Every frame is the real agent. Code and report:
  https://github.com/selimfedakar/lunarlander-rl
- **Chapters:** `0:00 The competition` · `1:08 Step 2,000` · `1:27 The hovering
  plateau` · `2:15 First landing` · `2:42 Clean landings` · `3:26 Final agent` ·
  `3:37 Exploration experiment` · `4:14 Training curve` · `4:39 Results`
- **Thumbnail:** the 40,000 / #143 LANDED frame, or the split-screen
  CRASHED vs LANDED frame.

## After upload

Replace the comment line in the README `## Videos` section with:

```markdown
**Narrated video (~5 min):** https://youtu.be/<VIDEO_ID>
```
