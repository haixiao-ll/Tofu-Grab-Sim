# -*- coding: utf-8 -*-
"""加载纯 GNN 模型做 rollout（修正特征归一化维度）。"""

import sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from p2_pure_gnn2 import Net  # noqa: E402

ck=torch.load(ROOT/"artifacts/p2/phys/pure_gnn2.pt",map_location="cpu",weights_only=False)
model=Net(); model.load_state_dict(ck["state"]); model.eval()
rest=np.asarray(ck["rest"]); tets=ck["tets"]; edges=ck["edges"]; Hm=ck["Hm"].reshape(-1); Hs=ck["Hs"].reshape(-1); Em=ck["Em"].reshape(-1); Es=ck["Es"].reshape(-1); dv_s=ck["dv_s"]
z=np.load(ROOT/"artifacts/p2/phys/control_xpbd.npz"); fr=z["frames"]; vel=(fr[1:]-fr[:-1])/0.02
ctrl=np.array([[sx,y,zc] for sx in (-.011,.011) for zc in (.004,.010,.016) for y in (-.006,0,.006)],np.float32)
ce=[]
for ci,c in enumerate(ctrl):
    for j in np.argsort(np.linalg.norm(rest-c,axis=1))[:6]: ce.append((ci,int(j)))
ce=np.asarray(ce); crest=np.linalg.norm(ctrl[ce[:,0]]-rest[ce[:,1]],axis=1)
def ext_at(x):
    f=np.zeros_like(x)
    for ci,j in ce:
        d=x[j]-ctrl[ci]; L=np.linalg.norm(d)
        if L>1e-9: f[j]+=5000*(L-crest[np.where((ce[:,0]==ci)&(ce[:,1]==j))[0][0]])*d/L
    return f
ei=torch.tensor(np.stack([edges[:,0],edges[:,1]]),dtype=torch.long)
x=torch.tensor(fr[0]); v=torch.tensor(vel[0]); out=[x.numpy().copy()]
with torch.no_grad():
    for k in range(1,60):
        hn=(np.concatenate([x.numpy()-rest,rest*50,v.numpy()*100,ext_at(x.numpy())*20],1)-Hm)/Hs
        d=x[edges[:,1]]-x[edges[:,0]]; dr=torch.tensor(rest[edges[:,1]]-rest[edges[:,0]])
        he=(np.concatenate([d.numpy()*100,dr.numpy()*100,(d.norm(dim=1)/dr.norm(dim=1))[:,None].numpy()],1)-Em)/Es
        vp,_=model(torch.tensor(hn,dtype=torch.float32),torch.tensor(he,dtype=torch.float32),ei); v=v+vp*dv_s; x=x+v*0.02; x[:,2]=torch.clamp(x[:,2],0,0.2); out.append(x.numpy().copy())
out=np.asarray(out); np.savez(ROOT/"artifacts/p2/phys/pure_gnn2_rollout.npz",rest=rest,frames=out,tets=tets)
print("rollout",out[-1][:,2].min(),out[-1][:,2].max())
