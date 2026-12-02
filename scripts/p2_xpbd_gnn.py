# -*- coding: utf-8 -*-
"""XPBD 骨架 + GNN 残差：稳定豆腐控制点拖拽。"""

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
        super().__init__(); self.ne=nn.Linear(nin,h); self.ee=nn.Linear(ein,h)
        self.msg=nn.Sequential(nn.Linear(3*h,h),nn.SiLU(),nn.Linear(h,h))
        self.upd=nn.Sequential(nn.Linear(2*h,h),nn.SiLU(),nn.Linear(h,h))
        self.out=nn.Linear(h,3); self.L=L
    def forward(self,hn,he,ei):
        h=self.ne(hn); e=self.ee(he); s,d=ei
        for _ in range(self.L):
            m=self.msg(torch.cat([h[s],h[d],e],-1)); a=torch.zeros_like(h).index_add_(0,d,m)
            h=h+self.upd(torch.cat([h,a],-1))
        return self.out(h)


def main():
    import meshio
    z=np.load(ROOT/"artifacts/p2/phys/control_xpbd.npz"); fr=np.asarray(z["frames"],np.float32); rest=np.asarray(z["rest"],np.float32)
    m=meshio.read(ROOT/"assets/mujoco/tofu_block_coarse.msh"); tets=np.asarray([c.data for c in m.cells if c.type=="tetra"][0],int)
    n=len(rest); dt=0.02
    es=[]
    for i in range(n):
        for j in range(i+1,n):
            if np.linalg.norm(rest[j]-rest[i])<0.011: es.append((i,j))
    edges=np.asarray(es); L0=np.linalg.norm(rest[edges[:,1]]-rest[edges[:,0]],axis=1)
    import json
    _cal=json.loads((ROOT/"artifacts/p2/phys/icann_calib.json").read_text())
    _E=abs(_cal["firm"]["E_MPa"])
    _k=_E*1e6*0.000225/L0
    _alpha=np.clip(1.0/(_k*dt*dt),0.0,10.0)
    ctrl0=np.array([[sx,y,zc] for sx in (-.011,.011) for zc in (.004,.010,.016) for y in (-.006,0,.006)],np.float32)
    ce=[]
    for side in (-1,1):
        for j in np.where((np.sign(rest[:,0])==side)&(np.abs(rest[:,0])>.012)&(rest[:,2]>.001)&(rest[:,2]<.019)&(np.abs(rest[:,1])<.008))[0]:
            cand=np.where(np.sign(ctrl0[:,0])==side)[0]; ci=cand[np.argmin(np.linalg.norm(ctrl0[cand]-rest[j],axis=1))]; ce.append((int(ci),int(j)))
    ce=np.asarray(ce); crest=np.linalg.norm(ctrl0[ce[:,0]]-rest[ce[:,1]],axis=1)
    vels=(fr[1:]-fr[:-1])/dt
    fem=ICANNFem("firm"); fem.elem=tets; fem.rest=rest
    X=rest[tets]; Dm=np.stack([X[:,1]-X[:,0],X[:,2]-X[:,0],X[:,3]-X[:,0]],2); fem.Dm_inv=np.linalg.inv(Dm); fem.V0=np.abs(np.linalg.det(Dm))/6
    fem.free=np.ones(n,bool); fem.bodyid=np.arange(n); fem.dofadr=np.arange(3*n).reshape(n,3)
    fem.state=FemState(np.repeat(np.eye(3)[None],len(tets),0),np.repeat(np.eye(3)[None],len(tets),0))
    fic=np.asarray([fem.forces_at(x)[0] for x in fr[:-1]],np.float32); f_s=float(np.std(fic)+1e-6)
    def ctrl_at(k):
        ph=k/(len(fr)-1); lift=.035*max(0,(ph-.30)/.70); sq=.004*min(1,k/12)
        c=ctrl0.copy(); c[:,0]-=np.sign(c[:,0])*sq; c[:,2]+=lift; return c
    def xpbd_step(x,v,ctrl,iters=15):
        xp=x+v*dt
        for _ in range(iters):
            for k,(i,j) in enumerate(edges):
                d=xp[j]-xp[i]; L=np.linalg.norm(d)
                if L<1e-9: continue
                corr=(L-L0[k])/(1.0+_alpha[k])/L*d*.5; xp[i]+=corr; xp[j]-=corr
            for k,(ci,j) in enumerate(ce):
                d=xp[j]-ctrl[ci]; L=np.linalg.norm(d)
                if L<1e-9: continue
                xp[j]-=(L-crest[k])/L*d*.5
            xp[:,2]=np.maximum(xp[:,2],0)
        return xp,(xp-x)/dt
    # 基线残差
    base=[]; res=[]
    for k in range(len(vels)):
        xb,vb=xpbd_step(fr[k],vels[k],ctrl_at(k)); base.append(xb); res.append(fr[k+1]-xb)
    res=np.asarray(res); rs=float(res.std()+1e-8); print("res std mm",rs*1000)
    H=[];E=[]
    for k in range(len(vels)):
        u=fr[k]-rest; H.append(np.concatenate([u,rest*50,vels[k]*100,np.tile(ctrl_at(k).mean(0),(n,1)),fic[k]/f_s],1))
        d=fr[k,edges[:,1]]-fr[k,edges[:,0]]; dr=rest[edges[:,1]]-rest[edges[:,0]]
        E.append(np.concatenate([d*100,dr*100,(np.linalg.norm(d,axis=1)/np.linalg.norm(dr,axis=1))[:,None]],1))
    H=np.asarray(H);E=np.asarray(E); Hm=H.mean((0,1));Hs=H.std((0,1))+1e-6;Em=E.mean((0,1));Es=E.std((0,1))+1e-6
    Ht=torch.tensor((H-Hm)/Hs,dtype=torch.float32);Et=torch.tensor((E-Em)/Es,dtype=torch.float32);Rt=torch.tensor(res/rs,dtype=torch.float32)
    ei=torch.tensor(np.stack([edges[:,0],edges[:,1]]),dtype=torch.long)
    model=GNN();opt=torch.optim.Adam(model.parameters(),1e-3);mse=nn.MSELoss()
    for ep in range(500):
        opt.zero_grad();loss=0
        for i in range(len(Ht)): loss=loss+mse(model(Ht[i],Et[i],ei),Rt[i])
        loss=loss/len(Ht);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        if ep%100==0: print(ep,float(loss),flush=True)
    torch.save({"state":model.state_dict(),"rest":rest,"tets":tets,"edges":edges,"Hm":Hm,"Hs":Hs,"Em":Em,"Es":Es,"rs":rs,"f_s":f_s},ROOT/"artifacts/p2/phys/xpbd_gnn.pt")
    # 闭环：XPBD + 残差
    x=fr[0].copy();v=vels[0].copy();out=[x.copy()]
    with torch.no_grad():
        for k in range(1,60):
            c=ctrl_at(k); xprev=x.copy()
            xb,vb=xpbd_step(x,v,c)
            fc=np.asarray(fem.forces_at(x)[0])/f_s
            u=x-rest; hn=(np.concatenate([u,rest*50,v*100,np.tile(c.mean(0),(n,1)),fc],1)-Hm)/Hs
            d=x[edges[:,1]]-x[edges[:,0]];dr=rest[edges[:,1]]-rest[edges[:,0]]
            he=(np.concatenate([d*100,dr*100,(np.linalg.norm(d,axis=1)/np.linalg.norm(dr,axis=1))[:,None]],1)-Em)/Es
            r=model(torch.tensor(hn,dtype=torch.float32),torch.tensor(he,dtype=torch.float32),ei).numpy()*rs
            x=xb+r; x[:,2]=np.clip(x[:,2],0,0.2); v=(x-xprev)/dt; out.append(x.copy())
    out=np.asarray(out);np.savez(ROOT/"artifacts/p2/phys/xpbd_gnn_rollout.npz",rest=rest,frames=out,tets=tets)
    print("rollout",out[-1][:,2].min(),out[-1][:,2].max())


if __name__=="__main__": main()
