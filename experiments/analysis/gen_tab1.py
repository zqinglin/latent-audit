
# Resolve repository paths after directory reorganization.
from pathlib import Path as _RepoPath
import sys as _repo_sys
import os as _repo_os
_REPO_ROOT = _RepoPath(__file__).resolve().parents[2]
_repo_os.chdir(_REPO_ROOT)

import statistics
def load(f):
    d={}
    for l in open(f):
        p=l.rstrip("\n").split("\t")
        if len(p)<2 or p[1]=="NA": continue
        d.setdefault(p[0].rsplit("_s",1)[0],[]).append(float(p[1]))
    return d
base=load("authorcfg_baseline_results.tsv"); text=load("authorcfg_text_results.tsv")
lat=load("bs1_stack_results.tsv"); lat14=load("authorcfg_results.tsv")
# override 14B text aime/gpqa with clean bs=1 values
text["14B_text_aime2024"]=[0.7333,0.7333,0.70]
text["14B_text_gpqa"]=[0.5909,0.5808]   # s3 pending (2-seed provisional)
TASKS=[("GPQA","gpqa"),("GSM8K","gsm8k"),("MBPP+","mbppplus"),("AIME24","aime2024"),
       ("ARC-C","arc_challenge"),("HumanEval+","humanevalplus"),("MedQA","medqa")]
MODELS=["4B","14B","DS"]
BS="\\"  # backslash
def get(m,meth,t):
    if meth=="base": return base.get(m+"_baseline_"+t)
    if meth=="text": return text.get(m+"_text_"+t)
    return (lat14.get("14B_latent_"+t) if m=="14B" else lat.get(m+"_"+t))
def std_str(sd):
    return "." + ("%.3f" % sd).split(".")[1]
def cell(m,t):
    vals={}
    for meth in ["base","text","latent"]:
        v=get(m,meth,t); vals[meth]=(statistics.mean(v), statistics.pstdev(v)) if v else None
    present=[vals[k][0] for k in vals if vals[k]]
    mx=max(present) if present else None
    out=[]
    for meth in ["base","text","latent"]:
        if vals[meth] is None: out.append("NA"); continue
        mu,sd=vals[meth]; s="%.3f" % mu
        num = (BS+"textbf{"+s+"}") if (mx is not None and abs(mu-mx)<1e-9) else s
        out.append(num + BS+"std{" + std_str(sd) + "}")
    return out
rowend = BS+BS
for lab,t in TASKS:
    row=[]
    for m in MODELS: row += cell(m,t)
    print(lab + " & " + " & ".join(row) + rowend)
