
# Resolve repository paths after directory reorganization.
from pathlib import Path as _RepoPath
import sys as _repo_sys
import os as _repo_os
_REPO_ROOT = _RepoPath(__file__).resolve().parents[2]
_repo_os.chdir(_REPO_ROOT)

import statistics as st
def load(f):
    d={}
    for l in open(f):
        p=l.rstrip("\n").split("\t")
        if len(p)<2 or p[1]=="NA": continue
        d.setdefault(p[0].rsplit("_s",1)[0],[]).append(float(p[1]))
    return {k:sum(v)/len(v) for k,v in d.items()}
base=load("authorcfg_baseline_results.tsv"); text=load("authorcfg_text_results.tsv")
latDS4B=load("bs1_stack_results.tsv"); lat14=load("authorcfg_results.tsv")
TASKS=["medqa","gsm8k","humanevalplus","mbppplus","arc_challenge","gpqa","aime2024"]
MODELS=["4B","14B","DS"]
def bacc(m,t): return base.get(m+"_baseline_"+t)
def tacc(m,t): return text.get(m+"_text_"+t)
def lacc(m,t): return lat14.get("14B_latent_"+t) if m=="14B" else latDS4B.get(m+"_"+t)
fl={}
for l in open("authorcfg_eff_results.tsv"):
    p=l.split("\t")
    for f in p[1:]:
        if f.startswith("flops="): fl[p[0]]=float(f.split("=")[1])
def flop(m,meth,t): return fl.get(m+"_"+meth+"_"+t)
def s(x,p):
    return p.format(x) if x is not None else " NA  "
print("MODEL TASK          | BASE   LAT    TEXT   | dLAT    dTEXT  | Flat/b Ftxt/b")
for m in MODELS:
    dl=[];dt=[];rl=[];rt=[]
    for t in TASKS:
        b=bacc(m,t); la=lacc(m,t); te=tacc(m,t)
        fb=flop(m,"baseline",t); flt=flop(m,"latent_mas",t); ft=flop(m,"text_mas",t)
        rlv=flt/fb if (fb and flt) else None; rtv=ft/fb if (fb and ft) else None
        dlv=(la-b) if (la is not None and b is not None) else None
        dtv=(te-b) if (te is not None and b is not None) else None
        print("%-3s %-14s| %s %s %s | %s %s | %s %s"%(m,t,s(b,"{:.3f}"),s(la,"{:.3f}"),s(te,"{:.3f}"),s(dlv,"{:+.3f}"),s(dtv,"{:+.3f}"),s(rlv,"{:.2f}x"),s(rtv,"{:.2f}x")))
        if dlv is not None: dl.append(dlv)
        if dtv is not None: dt.append(dtv)
        if rlv: rl.append(rlv)
        if rtv: rt.append(rtv)
    print("--> %s MEAN dLAT=%+.3f dTEXT=%+.3f Flat=%.2fx Ftxt=%.2fx\n"%(m,st.mean(dl),st.mean(dt),st.mean(rl),st.mean(rt)))
