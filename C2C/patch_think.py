import os, ast
for fn in ["script/evaluation/unified_evaluator.py","rosetta/utils/evaluate.py"]:
    s=open(fn).read()
    bak=fn+".preThink"
    if not os.path.exists(bak): open(bak,"w").write(s)
    if "import os" not in s[:600]: s="import os\n"+s
    n=s.count("enable_thinking=False")
    s=s.replace("enable_thinking=False",'enable_thinking=(os.environ.get("C2C_THINK")=="1")')
    open(fn,"w").write(s)
    ast.parse(open(fn).read())
    print(fn,"patched",n,"occ OK")
