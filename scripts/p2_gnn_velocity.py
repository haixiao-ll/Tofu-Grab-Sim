# -*- coding: utf-8 -*-
"""iCANN 特征 + GNN 速度修正，扫描 λ 找平衡点。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data/extracted/model_training"))
from tofu_sim.sim.icann_fem import ICANNFem, FemState  # noqa: E402


class GNN(nn.Module):
    def __init__(self, nin=15, ein=7, h=96, L=4):
        super().__init__(); self.ne = nn.Linear(nin,h); self.ee = nn.Linear(ein,h)
        self.msg = nn.Sequential(nn.Linear(3*h,h), nn.SiLU(), nn.Linear(h,h))
        self.upd = nn.Sequential(nn.Linear(2*h,h), nn.SiLU(), nn.Linear(h,h))
        self.out = nn.Linear(h,3); self.L=L
    def forward(self,hn,he,ei):
        h=self.ne(hn); e=self.ee(he); s,d=ei
        for _ in range(self.L):
            m=self.msg(torch.cat([h[s],h[d],e],-1)); a=torch.zeros_like(h).index_add_(0,d,m)
            h=h+self.upd(torch.cat([h,a],-1))
        return self.out(h)


def main():
    import meshio
    z=np.load(ROOT/"artifacts/p2/phys/control_xpbd.npz"); frames=z["frames"].astype(np.float32); rest=z["rest"].astype(np.float32)
    m=meshio.read(ROOT/"assets/mujoco/tofu_block_coarse.msh"); tets=np.asarray([c.data for c in m.cells if c.type=="tetra"][0],int)
    es=set()
    for t in tets:
        for a in range(4):
            for b in range(a+1,4): es.add((min(int(t[a]),int(t[b])),max(int(t[a]),int(t[b]))))
    edges=np.asarray(sorted(es)); ei=torch.tensor(np.stack([edges[:,0],edges[:,1]])); n=len(rest)
    fem=ICANNFem("firm"); fem.elem=tets; fem.rest=rest
    X=rest[tets]; Dm=np.stack([X[:,1]-X[:,0],X[:,2]-X[:,0],X[:,3]-X[:,0]],2); fem.Dm_inv=np.linalg.inv(Dm); fem.V0=np.abs(np.linalg.det(Dm))/6
    fem.free=np.ones(n,bool); fem.bodyid=np.arange(n); fem.dofadr=np.arange(3*n).reshape(n,3)
    fem.state=FemState(np.repeat(np.eye(3)[None],len(tets),0),np.repeat(np.eye(3)[None],len(tets),0))
    dt=0.02
    fic=np.asarray([fem.forces_at(f)[0] for f in frames],np.float32)
    ctrl=np.array([[sx,y,zc] for sx in (-.011,.011) for zc in (.004,.010,.016) for y in (-.006,0,.006)],np.float32)
    cedges=[]
    for ci,c in enumerate(ctrl):
        for j in np.argsort(np.linalg.norm(rest-c,axis=1))[:6]: cedges.append((ci,int(j)))
    cedges=np.asarray(cedges); crest=np.linalg.norm(ctrl[cedges[:,0]]-rest[cedges[:,1]],axis=1)
    def ext_at(x):
        f=np.zeros_like(x)
        for ci,j in cedges:
            d=x[j]-ctrl[ci]; L=np.linalg.norm(d)
            if L>1e-9: f[j]+=5000*(L-crest[np.where((cedges[:,0]==ci)&(cedges[:,1]==j))[0][0]])*d/L
        return f
    vels=np.stack([(frames[k+1]-frames[k])/dt for k in range(len(frames)-1)])
    exts=np.stack([ext_at(frames[k]) for k in range(len(frames)-1)])
    def feats(k):
        u=frames[k]-rest; v=vels[k]
        hn=np.concatenate([u,rest*50,v*100,exts[k]*20,fic[k]*20],1)
        d=frames[k,edges[:,1]]-frames[k,edges[:,0]]; dr=rest[edges[:,1]]-rest[edges[:,0]]
        he=np.concatenate([d*100,dr*100,(np.linalg.norm(d,axis=1)/np.linalg.norm(dr,axis=1))[:,None]],1)
        return hn,he
    H=[]; E=[]; V=[]
    for k in range(len(frames)-1):
        hn,he=feats(k); H.append(hn); E.append(he); V.append(vels[k])
    H=np.asarray(H); E=np.asarray(E); V=np.asarray(V)
    vmu=float(V.mean()); vsig=float(V.std()+1e-6); print("v std",vsig)
    model=GNN(); opt=torch.optim.Adam(model.parameters(),2e-3); mse=nn.MSELoss()
    Ht=torch.tensor(H); Et=torch.tensor(E); Vt=torch.tensor((V-vmu)/vsig)
    for ep in range(300):
        model.train(); opt.zero_grad(); loss=0
        for i in range(len(Ht)):
            loss=loss+mse(model(Ht[i],Et[i],ei),Vt[i])
        loss=loss/len(Ht); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        if ep%50==0: print(ep,float(loss),flush=True)
    model.eval(); torch.save({"state":model.state_dict(),"rest":rest,"tets":tets,"edges":edges,"vmu":vmu,"vsig":vsig},ROOT/"artifacts/p2/phys/gnn_vel.pt")
    # 扫描 λ：v = (1-λ) v_prev + λ v_gnn
    for lam in (0.0,0.1,0.25,0.5,0.75,1.0):
        x=frames[0].copy(); v=vels[0].copy(); errs=[]; saved=[]
        with torch.no_grad():
            for k in range(1,40):
                hn,he=feats(k); vg=model(torch.tensor(hn),torch.tensor(he),ei).numpy()*vsig+vmu
                v=(1-lam)*v+lam*vg; x=x+v*dt; x[:,2]=np.maximum(x[:,2],0)
                errs.append(np.linalg.norm(x-frames[k+1])/np.sqrt(n)); saved.append(x.copy())
        print("lambda",lam,"mean err",float(np.mean(errs)),"final z",float(x[:,2].min()),float(x[:,2].max()),flush=True)
        if abs(lam-0.25)<1e-9:
            np.savez(ROOT/"artifacts/p2/phys/vel_rollout.npz",rest=rest,frames=np.asarray(saved),tets=tets,lam=lam)


if __name__ == "__main__":
    main()
