# -*- coding: utf-8 -*-
"""XPBD+GNN 残差自主 rollout（带稳定化）。"""
import sys
from pathlib import Path
import numpy as np, torch, meshio
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src")); sys.path.insert(0,str(ROOT/"data/extracted/model_training"))
from p2_xpbd_gnn import GNN
sys.path.insert(0,str(ROOT/"src")); sys.path.insert(0,str(ROOT/"data/extracted/model_training"))
from tofu_sim.sim.icann_fem import ICANNFem, FemState
ck=torch.load(ROOT/"artifacts/p2/phys/xpbd_gnn.pt",map_location="cpu",weights_only=False)
model=GNN(); model.load_state_dict(ck["state"]); model.eval()
rest=np.asarray(ck["rest"]); edges=ck["edges"]; Hm=np.asarray(ck["Hm"]).reshape(-1); Hs=np.asarray(ck["Hs"]).reshape(-1); Em=np.asarray(ck["Em"]).reshape(-1); Es=np.asarray(ck["Es"]).reshape(-1); rs=ck["rs"]; f_s=ck.get("f_s",1.0)
z=np.load(ROOT/"artifacts/p2/phys/control_xpbd.npz"); fr=z["frames"]
m=meshio.read(ROOT/"assets/mujoco/tofu_block_coarse.msh"); tets=np.asarray([c.data for c in m.cells if c.type=="tetra"][0],int)
n=len(rest); dt=.02; L0=np.linalg.norm(rest[edges[:,1]]-rest[edges[:,0]],axis=1)
import json
_cal=json.loads((ROOT/"artifacts/p2/phys/icann_calib.json").read_text()); _E=abs(_cal["firm"]["E_MPa"])
_alpha=np.clip(1.0/(_E*1e6*0.000225/L0*dt*dt),0.0,10.0)
ctrl0=np.array([[sx,y,zc] for sx in (-.011,.011) for zc in (.004,.010,.016) for y in (-.006,0,.006)],np.float32)
ce=[]
for side in (-1,1):
 for j in np.where((np.sign(rest[:,0])==side)&(np.abs(rest[:,0])>.012)&(rest[:,2]>.001)&(rest[:,2]<.019)&(np.abs(rest[:,1])<.008))[0]:
  cand=np.where(np.sign(ctrl0[:,0])==side)[0]; ci=cand[np.argmin(np.linalg.norm(ctrl0[cand]-rest[j],axis=1))]; ce.append((int(ci),int(j)))
ce=np.asarray(ce); crest=np.linalg.norm(ctrl0[ce[:,0]]-rest[ce[:,1]],axis=1)
def ctrl_at(k):
 ph=k/(len(fr)-1); lift=.035*max(0,(ph-.30)/.70); sq=.004*min(1,k/12); c=ctrl0.copy(); c[:,0]-=np.sign(c[:,0])*sq; c[:,2]+=lift; return c
fem=ICANNFem("firm"); fem.elem=tets; fem.rest=rest
_X=rest[tets]; _Dm=np.stack([_X[:,1]-_X[:,0],_X[:,2]-_X[:,0],_X[:,3]-_X[:,0]],2); fem.Dm_inv=np.linalg.inv(_Dm); fem.V0=np.abs(np.linalg.det(_Dm))/6
fem.free=np.ones(n,bool); fem.bodyid=np.arange(n); fem.dofadr=np.arange(3*n).reshape(n,3)
fem.state=FemState(np.repeat(np.eye(3)[None],len(tets),0),np.repeat(np.eye(3)[None],len(tets),0))
f_s=float(np.std([fem.forces_at(x)[0] for x in fr[:10]])+1e-6)
def xpbd_step(x,v,c):
 xp=x+v*dt
 for _ in range(15):
  for k,(i,j) in enumerate(edges):
   d=xp[j]-xp[i]; L=np.linalg.norm(d)
   if L>1e-9: corr=(L-L0[k])/(1.0+_alpha[k])/L*d*.5; xp[i]+=corr; xp[j]-=corr
  for k,(ci,j) in enumerate(ce):
   d=xp[j]-c[ci]; L=np.linalg.norm(d)
   if L>1e-9: xp[j]-=(L-crest[k])/L*d*.5
  xp[:,2]=np.maximum(xp[:,2],0)
 return xp
ei=torch.tensor(np.stack([edges[:,0],edges[:,1]]),dtype=torch.long)
x=fr[0].copy(); v=(fr[1]-fr[0])/dt; out=[x.copy()]
with torch.no_grad():
 for k in range(1,80):
  c=ctrl_at(k); xprev=x.copy()
  xb=xpbd_step(x,v,c)
  fc=np.asarray(fem.forces_at(x)[0])/f_s
  u=x-rest; hn=(np.concatenate([u,rest*50,v*100,np.tile(c.mean(0),(n,1)),fc],1)-Hm)/Hs
  d=x[edges[:,1]]-x[edges[:,0]]; dr=rest[edges[:,1]]-rest[edges[:,0]]
  he=(np.concatenate([d*100,dr*100,(np.linalg.norm(d,axis=1)/np.linalg.norm(dr,axis=1))[:,None]],1)-Em)/Es
  r=np.clip(model(torch.tensor(hn,dtype=torch.float32),torch.tensor(he,dtype=torch.float32),ei).numpy()*rs,-0.001,0.001)
  x=xb+0.5*r; x[:,2]=np.clip(x[:,2],0,0.2)
  v=0.5*v+0.5*(x-xprev)/dt; v=np.clip(v,-1,1)
  out.append(x.copy())
out=np.asarray(out); np.savez(ROOT/"artifacts/p2/phys/xpbd_gnn_auto.npz",rest=rest,frames=out,tets=tets)
print("final",out[-1][:,2].min(),out[-1][:,2].max())
