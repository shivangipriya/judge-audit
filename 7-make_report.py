import json
r = json.load(open("results.json"))
pc = lambda x: f"{x*100:.1f}%"

def bar(label, e, color):
    x0, x1 = e["ci_question_bootstrap"]; v = e["estimate"]
    return f'''<div class="row"><div class="lab">{label}</div><div class="track">
<div class="fill" style="width:{v*100:.1f}%;background:{color}"></div>
<div class="ci" style="left:{x0*100:.1f}%;width:{(x1-x0)*100:.1f}%"></div></div>
<div class="num">{pc(v)}<span> ({pc(x0)} to {pc(x1)})</span></div></div>'''

def turns(s, k):
    return f'turn 1 {pc(r[s][k+"_turn1"]["estimate"])}, turn 2 {pc(r[s][k+"_turn2"]["estimate"])}'

def block(s, title, note):
    g, h = r[s]["gpt_human_pooled"], r[s]["human_human_pooled"]
    return f'''<section><h2>{title}</h2><p class="note">{note}</p>
{bar("GPT-4 vs human", g, "#1f5f4a")}
{bar("Human vs human", h, "#8a6d3b")}
<p class="small">Vote pairs counted: GPT-4 vs human {g["n_vote_pairs"]:,}; human vs human {h["n_vote_pairs"]:,}.<br>
By turn, GPT-4 vs human: {turns(s,"gpt_human")}. Human vs human: {turns(s,"human_human")}.</p></section>'''

inc = r["gpt4_inconsistent"]; rw = r["rows"]
html = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AI Judge Audit</title><style>
body{{font:16px/1.5 Georgia,serif;color:#1d2b25;background:#faf8f3;margin:0}}
main{{max-width:760px;margin:0 auto;padding:28px 18px 48px}}
h1{{font-size:30px;margin:0 0 6px}} h2{{font-size:19px;margin:30px 0 4px}}
.sub{{color:#5b6b63;margin:0 0 18px}} .note,.small{{color:#5b6b63;font-size:14px;margin:2px 0 10px}}
.row{{display:grid;grid-template-columns:120px 1fr 190px;gap:10px;align-items:center;margin:8px 0}}
.lab{{font-size:14px}} .track{{position:relative;height:22px;background:#e8e3d6;border-radius:4px}}
.fill{{height:100%;border-radius:4px}} .ci{{position:absolute;top:8px;height:6px;background:#0008;border-radius:3px}}
.num{{font-size:15px;font-variant-numeric:tabular-nums}} .num span{{color:#5b6b63;font-size:12px}}
.box{{background:#fff;border:1px solid #ddd6c4;border-radius:8px;padding:14px 16px;margin-top:22px;font-size:15px}}
@media(max-width:560px){{.row{{grid-template-columns:1fr}} }}
</style></head><body><main>
<h1>AI Judge Audit</h1>
<p class="sub">A partial reanalysis of the public MT-Bench human-judgment data (Zheng et al., 2023). It counts how often GPT-4's pairwise verdicts match human expert votes, and how often human experts match each other.</p>
{block("S2","Ties removed (setup S2)","Only vote pairs where both judges picked a winner.")}
{block("S1","Ties included (setup S1)","GPT-4 verdicts that changed when answer order was swapped are counted as ties.")}
<p class="small">Bars are the estimate. The dark line is a 95% interval from resampling the 80 questions. The intervals overlap, and I did not test the difference between the two judges.</p>
<section><h2>GPT-4 order inconsistency</h2>
<p class="note">GPT-4 judged each pair twice with the answers swapped. The dataset marks verdicts that changed with the order as inconsistent.</p>
<p>{inc["all"][0]} of {inc["all"][1]:,} verdicts ({inc["all"][0]/inc["all"][1]*100:.1f}%). Turn 1: {inc["turn 1"][0]} of {inc["turn 1"][1]:,}. Turn 2: {inc["turn 2"][0]} of {inc["turn 2"][1]:,}.</p></section>
<div class="box"><b>Method.</b> The counting follows the dataset authors' public notebook (pooled vote pairs, by turn, expert-named judges only: {rw["human_votes_expert"]:,} of {rw["human_votes_all"]:,} human votes; the other {rw["human_votes_author"]} are from judges labelled "author" in the data and are left out, as in the notebook). The paper's text reports 85% (GPT-4 vs human) and 81% (human vs human) for the ties-removed case; this run gives {pc(r["S2"]["gpt_human_pooled"]["estimate"])} and {pc(r["S2"]["human_human_pooled"]["estimate"])}. Several vote-pair counts equal the paper's table counts.</div>
<div class="box"><b>Limits.</b> This is a reanalysis of the released votes, not a new experiment. No new GPT-4 calls were made. Single-answer grading and the Chatbot Arena part are not covered. Agreement with these annotators on these 80 questions does not show that GPT-4 is a correct judge.</div>
<p class="small">Data: lmsys/mt_bench_human_judgments, CC-BY-4.0. Paper: arXiv 2306.05685.</p>
</main></body></html>'''
open("report.html", "w").write(html)
