import torch, glob, os, re, sys
from rosetta.model.projector import load_projector
gen=sys.argv[1]; rand=sys.argv[2]
js=[j for j in glob.glob(gen+'/projector_*.json') if re.match(r'projector_\d+\.json$', os.path.basename(j))]
js=sorted(js, key=lambda p:int(re.search(r'projector_(\d+)',os.path.basename(p)).group(1)))
n=0
for j in js:
    idx=re.search(r'projector_(\d+)',os.path.basename(j)).group(1)
    proj=load_projector(j)
    torch.save(proj.state_dict(), os.path.join(rand, 'projector_%s.pt'%idx))
    n+=1
print('wrote',n,'random .pt; total=',len(glob.glob(rand+'/projector_*.pt')))
