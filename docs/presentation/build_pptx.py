"""CMP4501 LunarLander sunumunu uretir (13 slayt, 16:9) — sade Office stili
(beyaz zemin, Calibri/Calibri Light, accent 4472C4), isim chip'i YOK, canli demo YOK:
tum sonuclar slaytta (figurler + GIF'ler). Konusmaci dagilimi script PDF'inde.

Kosum: cd <repo>/docs/presentation && <repo>/.venv/bin/python build_pptx.py
Girdiler: ../../figures/scratch/*.png + ../../videos/stage_*.gif
Cikti: CMP4501_Sunum.pptx
"""
import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FIG = os.path.join(REPO, "figures", "scratch")
VID = os.path.join(REPO, "videos")

DARK = RGBColor(0x1A, 0x1D, 0x23)
BODY = RGBColor(0x2B, 0x2F, 0x38)
ACC = RGBColor(0x44, 0x72, 0xC4)
GRAY = RGBColor(0x6B, 0x72, 0x80)
LGRAY = RGBColor(0x9A, 0xA1, 0xAD)
OKG = RGBColor(0x2E, 0x7D, 0x32)
BADR = RGBColor(0xC0, 0x39, 0x2B)
CALL_BG = RGBColor(0xF3, 0xF6, 0xFB)
AMB_BG = RGBColor(0xFD, 0xF4, 0xEC)
AMB_BAR = RGBColor(0xED, 0x7D, 0x31)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def R(t, b=False, i=False, c=None, mono=False, sz=None):
    return {"t": t, "b": b, "i": i, "c": c, "mono": mono, "sz": sz}


def add_runs(p, runs, size, color):
    for r in runs:
        run = p.add_run()
        run.text = r["t"]
        f = run.font
        f.size = Pt(r["sz"] or size)
        f.bold = r["b"]
        f.italic = r["i"]
        f.name = "Menlo" if r["mono"] else "Calibri"
        f.color.rgb = r["c"] if r["c"] is not None else color


def tbox(slide, x, y, w, h):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    return tf


def paras(tf, items, size=15, color=BODY, space=8, line=1.18):
    first = True
    for runs in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(space)
        p.line_spacing = line
        p.alignment = PP_ALIGN.LEFT
        add_runs(p, runs, size, color)


def title(slide, runs, size=27):
    tf = tbox(slide, 0.7, 0.42, 12.0, 0.75)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    for r in runs:
        run = p.add_run()
        run.text = r["t"]
        f = run.font
        f.size = Pt(size - 3 if r["mono"] else size)
        f.name = "Menlo" if r["mono"] else "Calibri Light"
        f.color.rgb = r["c"] if r["c"] is not None else DARK


def pagenum(slide, n):
    tf = tbox(slide, 12.35, 7.08, 0.8, 0.35)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    add_runs(p, [R(f"{n} / 13", c=LGRAY)], 10, LGRAY)


def footer(slide, text):
    tf = tbox(slide, 0.7, 7.08, 11.0, 0.35)
    paras(tf, [[R(text, c=LGRAY)]], 10, LGRAY, space=0)


def callout(slide, x, y, w, h, items, amber=False, size=14):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(0.055), Inches(h))
    bar.fill.solid()
    bar.fill.fore_color.rgb = AMB_BAR if amber else ACC
    bar.line.fill.background()
    bar.shadow.inherit = False
    box = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x + 0.055), Inches(y), Inches(w - 0.055), Inches(h))
    box.shadow.inherit = False
    box.fill.solid()
    box.fill.fore_color.rgb = AMB_BG if amber else CALL_BG
    box.line.fill.background()
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left, tf.margin_right = Inches(0.16), Inches(0.14)
    tf.margin_top, tf.margin_bottom = Inches(0.1), Inches(0.1)
    paras(tf, items, size, BODY, space=4)


def table(slide, x, y, col_w, header, rows, size=13, hsize=12.5, row_h=0.42):
    shp = slide.shapes.add_table(len(rows) + 1, len(header), Inches(x), Inches(y),
                                 Inches(sum(col_w)), Inches(row_h * (len(rows) + 1)))
    tbl = shp.table
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for j, txt in enumerate(header):
        cell = tbl.cell(0, j)
        cell.text = ""
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        add_runs(p, [R(txt, b=True)], hsize, RGBColor(0xFF, 0xFF, 0xFF))
    for i, row in enumerate(rows, 1):
        for j, content in enumerate(row):
            cell = tbl.cell(i, j)
            cell.text = ""
            runs = content if isinstance(content, list) else [R(content)]
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT
            add_runs(p, runs, size, BODY)
    return tbl


def bullets(items):
    return [[R("•  ", c=ACC, b=True)] + runs for runs in items]


MONO = dict(mono=True)

# ---------- 1 : TITLE ----------
s = prs.slides.add_slide(BLANK)
tf = tbox(s, 0.75, 1.3, 11.8, 0.5)
paras(tf, [[R("CMP4501 INTRODUCTION TO ARTIFICIAL INTELLIGENCE AND EXPERT SYSTEMS  ·  FALL 2026  ·  GROUP 9", b=True, c=ACC)]], 13.5, ACC)
tf = tbox(s, 0.72, 1.8, 12.2, 1.9)
p = tf.paragraphs[0]
p.line_spacing = 1.05
p.alignment = PP_ALIGN.LEFT
for r in [R("Landing on the Moon\n", c=DARK), R("with "), R("Reinforcement Learning", c=ACC)]:
    run = p.add_run()
    run.text = r["t"]
    run.font.size = Pt(40)
    run.font.name = "Calibri Light"
    run.font.color.rgb = r["c"] if r["c"] else DARK
tf = tbox(s, 0.75, 3.7, 11.5, 0.8)
paras(tf, [[R("A Deep Q-Network written from scratch, then taken apart piece by piece.  ", c=GRAY)],
           [R("“Everything the agent gets is a signal — learning is the discipline of following it.”", i=True, c=GRAY)]], 16, GRAY, space=4)
names = [("Ahmet Selim Fedakar", "from-scratch DQN · ablations"), ("Hatice Nur Tanrıverdi", "MDP grounding · tabular agents"), ("Pedram Sotoudeh", "environment · library reference")]
for k, (nm, role) in enumerate(names):
    tf = tbox(s, 0.75 + k * 4.1, 5.0, 4.0, 0.9)
    paras(tf, [[R(nm, b=True)], [R(role, c=GRAY, sz=12)]], 14, BODY, space=2)
footer(s, "github.com/selimfedakar/lunarlander-rl")
pagenum(s, 1)

# ---------- 2 : ENVIRONMENT (PEDRAM) ----------
s = prs.slides.add_slide(BLANK)
title(s, [R("The environment: "), R("LunarLander-v3", c=ACC)])
tf = tbox(s, 0.7, 1.35, 6.6, 3.1)
paras(tf, bullets([
    [R("Observation = 8 numbers", b=True), R(" per frame: x/y position, x/y velocity, angle, angular velocity, two leg-contact flags")],
    [R("Actions = 4", b=True), R(", one per frame: do nothing, left engine, main engine, right engine — "), R("landing is not an action, it is a consequence", i=True)],
    [R("Episode ends on landing, crashing, flying out, or 1000 steps; "), R("solved at +200", b=True), R(" average return (random ≈ −180)")],
]), 15)
tf = tbox(s, 7.6, 1.35, 5.1, 2.6)
paras(tf, [[R("The reward is dense and shaped:", b=True)]] + bullets([
    [R("every frame: closer, slower, straighter = better")],
    [R("+10 per leg touching ground")],
    [R("+100 landing · −100 crashing")],
    [R("fuel: −0.3/frame main, −0.03 side engines")],
]), 14.5, space=5)
callout(s, 7.6, 4.2, 5.1, 1.5, [
    [R("Two kinds of teaching in one signal: ", b=True), R("terminal rewards say "), R("what", i=True), R(" to achieve, per-frame penalties say "), R("how not to waste", i=True), R(". We will test this claim later.")],
], size=13.5)
pagenum(s, 2)

# ---------- 3 : BASELINES (PEDRAM) ----------
s = prs.slides.add_slide(BLANK)
title(s, [R("Before learning anything: "), R("the reference points", c=ACC)])
table(s, 0.7, 1.4, [4.6, 2.6, 1.6, 1.4], ["Method", "Return (100-ep test)", "Success", "Learns?"], [
    ["Random agent", "−180.8", "0%", "no"],
    ["Heuristic controller (hand-written)", "241.0", "90%", "no"],
    [[R("DQN — Stable-Baselines3, "), R("best", i=True), R(" checkpoint")], "248.5", "87%", "yes"],
    [[R("DQN — Stable-Baselines3, "), R("last", i=True), R(" network")], "55.7", "—", "yes"],
], 13.5, row_h=0.5)
callout(s, 0.7, 4.1, 11.9, 1.75, [
    [R("An honest note we will reuse: ", b=True), R("the library's headline 248.5 is its "), R("best checkpoint", i=True), R("; its "), R("last", i=True), R(" network averages 55.7, dragged down by one seed collapsing late.")],
    [R("Which number you quote is a reporting decision — we quote both, and compare our own agent at its "), R("last", i=True), R(" state.")],
], size=14)
footer(s, "36 baseline runs · SB3 used only as reference — the learning in this project is our own code")
pagenum(s, 3)

# ---------- 4 : WHY HARD (HATICE) ----------
s = prs.slides.add_slide(BLANK)
title(s, [R("Why is this hard? "), R("Three difficulties of RL", c=ACC)])
tf = tbox(s, 0.7, 1.45, 11.9, 3.7)
paras(tf, bullets([
    [R("One scalar, delayed. ", b=True), R("The agent acts 200+ times, then the big reward arrives at the end — "), R("credit assignment", b=True), R(": which of those actions earned it?")],
    [R("The data depends on the policy. ", b=True), R("A policy can only be improved by experience it "), R("generates", i=True), R(" — a solution you never sample can never be reinforced ("), R("exploration", b=True), R(")")],
    [R("The target moves. ", b=True), R("We learn Q from our own next-state estimate — a guess from a guess ("), R("bootstrapping", b=True), R(") — while the data distribution shifts under us")],
]), 16, space=12)
callout(s, 0.7, 5.3, 11.9, 1.1, [
    [R("Framed as an MDP: states, actions, transitions, reward, γ — and the Bellman equation as the one fixed point all of this circles around.")],
], size=15)
pagenum(s, 4)

# ---------- 5 : TABULAR FAILS (HATICE) ----------
s = prs.slides.add_slide(BLANK)
title(s, [R("First attempt: "), R("memorize the signal", c=ACC), R(" — tabular Q-learning & SARSA")])
tf = tbox(s, 0.7, 1.4, 6.7, 4.0)
paras(tf, bullets([
    [R("The state is continuous → discretize: 6 bins per dimension = "), R("186,624 boxes", b=True), R(", one Q-row each")],
    [R("Hand-written Q-learning and SARSA updates — no library, same as the course traces")],
    [R("Result: "), R("Q-learning −4.6, SARSA −17.0", b=True), R(" — far from solved, barely above hovering")],
    [R("Why: ", b=True), R("a continuous signal split into boxes leaves "), R("almost no data per box", b=True), R(" — most of the table is never visited, and nothing is shared between neighboring boxes")],
]), 15)
table(s, 7.7, 1.5, [2.6, 1.4, 1.0], ["Agent", "Return", "Success"], [
    ["Tabular Q-learning", "−4.6", "8%"],
    ["Tabular SARSA", "−17.0", "6%"],
], 13, row_h=0.46)
callout(s, 7.7, 3.2, 5.0, 1.9, [
    [R("The lesson that motivates deep RL: ", b=True), R("we do not need a bigger table — we need "), R("generalization", b=True), R(": similar states should share what they learn.")],
    [R("That is exactly what a neural network adds.")],
], size=13.5)
pagenum(s, 5)

# ---------- 6 : DQN FROM SCRATCH (SELIM) ----------
s = prs.slides.add_slide(BLANK)
title(s, [R("Our core: "), R("a DQN written from scratch", c=ACC), R(" (~260 lines, no RL library)")])
tf = tbox(s, 0.7, 1.35, 6.9, 1.1)
paras(tf, [[R("The network learns Q(s, a) by pushing its prediction toward the Bellman target — the TD error is the signal:", sz=15)],
           [R("y = r + γ · max Q(s', a')      loss = Huber(Q(s,a) − y)", mono=True, sz=14, c=DARK)]], 15, BODY, space=6)
tf = tbox(s, 0.7, 2.75, 11.9, 2.6)
paras(tf, bullets([
    [R("Replay buffer", b=True), R(" — consecutive frames are nearly identical, but SGD assumes independent samples; storing transitions and sampling random batches "), R("decorrelates", b=True), R(" the signal")],
    [R("Target network", b=True), R(" — a frozen copy refreshed every 250 steps; without it the agent chases a reference that moves every update")],
    [R("ε-greedy exploration", b=True), R(" — decaying from 1.0 to 0.1 over the first 18k steps: start as a pure explorer, end as a mostly-greedy pilot")],
    [R("Same hyperparameters as the SB3 reference — "), R("on purpose", i=True), R(": matching its curve is our correctness check")],
]), 14.5)
callout(s, 0.7, 5.5, 11.9, 0.95, [
    [R("Off-policy bonus: Q-learning learns from "), R("any", i=True), R(" past experience — that is what makes a replay buffer legal at all.")],
], size=14)
pagenum(s, 6)

# ---------- 7 : CORRECTNESS (SELIM) ----------
s = prs.slides.add_slide(BLANK)
title(s, [R("Does our implementation work? "), R("The overlap test", c=ACC)])
s.shapes.add_picture(os.path.join(FIG, "scratch_curves.png"), Inches(0.6), Inches(1.35), width=Inches(7.3))
tf = tbox(s, 8.2, 1.5, 4.5, 2.4)
paras(tf, bullets([
    [R("Same settings, two implementations: ours vs Stable-Baselines3")],
    [R("The learning curves "), R("overlap", b=True), R(" — strong evidence the scratch code is right")],
    [R("Final: "), R("216.8 ± 40.2", b=True), R(" over 5 seeds, "), R("3/5 solved", b=True), R(", 73% success")],
]), 14)
callout(s, 8.2, 4.2, 4.5, 1.9, [
    [R("Note the seed band: ", b=True), R("RL training is seed-sensitive — exploration is stochastic and small differences compound. We report "), R("mean ± std", b=True), R(", never a lucky single run.")],
], size=13.5)
pagenum(s, 7)

# ---------- 8 : COLLAPSE (SELIM) ----------
s = prs.slides.add_slide(BLANK)
title(s, [R("Removing a part to see what it was for: "), R("the collapse", c=ACC)])
s.shapes.add_picture(os.path.join(FIG, "ablation_target.png"), Inches(0.6), Inches(1.35), width=Inches(7.3))
tf = tbox(s, 8.2, 1.4, 4.5, 2.7)
paras(tf, bullets([
    [R("Drop the target net + shrink the buffer → "), R("−587.0", b=True, c=BADR), R(" — and "), R("all three seeds land on the exact same number", b=True)],
    [R("Not a bug: Q-values diverge toward 10¹⁰, the policy degenerates to one action, and on a fixed eval seed three broken networks replay the identical disaster")],
    [R("Buffer alone: 2k buffer → −52.1 ± 4.5 — correlated samples degrade learning before they destroy it")],
]), 13.5)
callout(s, 8.2, 4.4, 4.5, 1.6, [
    [R("Breaking it this cleanly taught us more than the version that worked.", b=True)],
], size=14)
pagenum(s, 8)

# ---------- 9 : EXPLORATION (SELIM) ----------
s = prs.slides.add_slide(BLANK)
title(s, [R("Exploration compared: "), R("four ways to not know yet", c=ACC)])
s.shapes.add_picture(os.path.join(FIG, "ablation_exploration.png"), Inches(0.6), Inches(1.35), width=Inches(7.0))
table(s, 7.85, 1.45, [2.9, 1.9], ["Scheme", "Return"], [
    [[R("decaying ε (ours)", b=True)], [R("216.8 ± 40.2", b=True)]],
    ["constant ε = 0.1", "196.3 ± 29.3"],
    ["pure greedy (ε = 0)", "95.8 ± 39.7"],
    ["Boltzmann softmax(Q/τ)", "−8.7 ± 115.3"],
], 12.5, 12, row_h=0.44)
callout(s, 7.85, 3.9, 4.8, 2.5, [
    [R("Explore hard, then exploit", b=True), R(" wins. Constant ε pays an exploration tax forever; greedy never escapes its first wrong beliefs.")],
    [R("Boltzmann looks smarter but is "), R("scale-sensitive", b=True), R(": Q grows into the hundreds, softmax saturates, confidence arrives before competence. More knobs ≠ better until the knobs are set.")],
], size=12.5, amber=True)
pagenum(s, 9)

# ---------- 10 : REWARD DESIGN (SELIM) ----------
s = prs.slides.add_slide(BLANK)
title(s, [R("Reward design, tested: "), R("what is the fuel penalty for?", c=ACC)])
s.shapes.add_picture(os.path.join(FIG, "ablation_reward.png"), Inches(0.6), Inches(1.35), width=Inches(7.0))
table(s, 7.85, 1.45, [2.9, 1.9], ["Training signal", "Return"], [
    [[R("native (penalty on)", b=True)], [R("216.8 · 73%", b=True)]],
    ["fuel penalty cancelled", "180.1 · 71%"],
], 12.5, 12, row_h=0.44)
callout(s, 7.85, 2.95, 4.8, 2.3, [
    [R("The fuel-blind agent still lands almost as often — but burns fuel freely, and the waste drops it below the solved line.")],
    [R("The penalty is not what teaches landing; it is what makes landing efficient.", b=True)],
], size=13)
pagenum(s, 10)

# ---------- 11 : THREE MOMENTS (SELIM) ----------
s = prs.slides.add_slide(BLANK)
title(s, [R("The same agent, the same terrain, "), R("three moments of training", c=ACC)])
stages = [("stage_early_15k.gif", "15k steps — hovers, times out", "−34.9"),
          ("stage_mid_60k.gif", "60k — lands, wobbling, 19 s", "+175.3"),
          ("stage_final_150k.gif", "150k — clean descent, 3.5 s", "+258.7")]
for k, (g, cap, ret) in enumerate(stages):
    s.shapes.add_picture(os.path.join(VID, g), Inches(0.6 + k * 4.15), Inches(1.6), width=Inches(3.9))
    tf = tbox(s, 0.6 + k * 4.15, 4.35, 3.9, 0.9)
    paras(tf, [[R(cap, sz=13)], [R(ret, b=True, c=ACC, sz=16)]], 13, BODY, space=2)
callout(s, 0.7, 5.5, 11.9, 0.95, [
    [R("Nothing changed between these three except 90 minutes of following a signal. (GIFs animate in slideshow mode.)")],
], size=14)
pagenum(s, 11)

# ---------- 12 : RESULTS (SELIM) ----------
s = prs.slides.add_slide(BLANK)
title(s, [R("Results — "), R("everything on one table", c=ACC)])
table(s, 0.7, 1.4, [5.3, 2.7, 1.5, 1.4], ["Method", "Return (mean ± std)", "Success", "Solved"], [
    [[R("DQN from scratch (ours, 5 seeds)", b=True)], [R("216.8 ± 40.2", b=True)], "73%", [R("3 / 5", b=True)]],
    ["DQN — SB3 reference, best checkpoint", "248.5", "87%", "5 / 5"],
    ["DQN — SB3 reference, last network", "55.7", "—", "—"],
    ["Heuristic controller (no learning)", "241.0", "90%", "—"],
    ["Tabular Q-learning (186k states)", "−4.6", "8%", "0 / 5"],
    ["Tabular SARSA", "−17.0", "6%", "0 / 5"],
    ["Random agent", "−180.8", "0%", "—"],
], 13, row_h=0.46)
callout(s, 0.7, 5.1, 11.9, 1.2, [
    [R("We did not tune to beat the library; we tuned to "), R("match", b=True), R(" it — and we compare our "), R("last", i=True), R(" network against both of its numbers, honestly.")],
    [R("26 scratch runs + 36 baseline runs · all reproducible on a laptop CPU, ~9 min per run.")],
], size=14)
pagenum(s, 12)

# ---------- 13 : CLOSING (ALL) ----------
s = prs.slides.add_slide(BLANK)
title(s, [R("What we learned, "), R("one line each", c=ACC)])
tf = tbox(s, 0.7, 1.5, 7.3, 3.4)
paras(tf, [[R("One lesson per member:", b=True)]] + bullets([
    [R("Pedram: ", b=True), R("which number you report is itself a decision — quote "), R("both", b=True), R(" checkpoints")],
    [R("Hatice: ", b=True), R("a bigger table is not learning — "), R("generalization", b=True), R(" is")],
    [R("Ahmet Selim: ", b=True), R("remove a part to learn what it was for — and "), R("explore before you exploit", b=True)],
]), 15.5, space=9)
tf = tbox(s, 8.3, 1.5, 4.4, 4.6)
paras(tf, [
    [R("216.8", b=True, c=ACC, sz=34), R("  3 / 5 solved", b=True, c=OKG, sz=18)],
    [R("from-scratch DQN, 5 seeds, last network", c=GRAY, sz=12)],
    [R("−587 × 3", b=True, c=BADR, sz=30)],
    [R("the collapse that taught us the most", c=GRAY, sz=12)],
    [R("4 + 2", b=True, c=ACC, sz=30)],
    [R("exploration schemes + reward signals compared", c=GRAY, sz=12)],
], 14, BODY, space=7)
footer(s, "Thank you.  —  A. S. Fedakar · H. N. Tanrıverdi · P. Sotoudeh  ·  github.com/selimfedakar/lunarlander-rl")
pagenum(s, 13)

prs.save("CMP4501_Sunum.pptx")
print("OK: CMP4501_Sunum.pptx, 13 slides")
