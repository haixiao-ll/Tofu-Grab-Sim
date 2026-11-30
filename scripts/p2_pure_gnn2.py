# -*- coding: utf-8 -*-
"""纯 GNN 分阶段训练：速度残差 + 少量主物理约束。"""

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


class Net(nn.Module):
    def __init__(self, nin=12, ein=7, h=128, L=5):
        super().__init__(); self.ne=nn.Linear(nin,h); self.ee=nn.Linear(ein,h)
        self.msg=nn.Sequential(nn.Linear(3*h,h),nn.SiLU(),nn.Linear(h,h))
        self.upd=nn.Sequential(nn.Linear(2*h,h),nn.SiLU(),nn.Linear(h,h))
        self.vh=nn.Linear(h,3); self.fh=nn.Linear(h,3); self.L=L
    def forward(self,hn,he,ei):
        h=self.ne(hn); e=self.ee(he); s,d=ei
        for _ in range(self.L):
            m=self.msg(torch.cat([h[s],h[d],e],-1)); a=torch.zeros_like(h).index_add_(0,d,m)
            h=h+self.upd(torch.cat([h,a],-1))
        return self.vh(h), self.fh(h)


def main():
    import meshio
    z=np.load(ROOT/"artifacts/p2/phys/control_xpbd.npz"); fr=np.asarray(z["frames"],np.float32); rest=np.asarray(z["rest"],np.float32)
    m=meshio.read(ROOT/"assets/mujoco/tofu_block_coarse.msh"); tets=np.asarray([c.data for c in m.cells if c.type=="tetra"][0],int)
    es=set()
    for t in tets:
        for a in range(4):
            for b in range(a+1,4): es.add((min(int(t[a]),int(t[b])),max(int(t[a]),int(t[b]))))
    edges=np.asarray(sorted(es)); ei=torch.tensor(np.stack([edges[:,0],edges[:,1]]),dtype=torch.long); n=len(rest); dt=0.02
    vels=(fr[1:]-fr[:-1])/dt
    vprev=np.concatenate([vels[0][None], vels[:-1]], axis=0)
    dv=vels-vprev; dv_s=float(dv.std()+1e-8)
    ctrl=np.array([[sx,y,zc] for sx in (-.011,.011) for zc in (.004,.010,.016) for y in (-.006,0,.006)],np.float32)
    ce=[]
    for ci,c in enumerate(ctrl):
        for j in np.argsort(np.linalg.norm(rest-c,axis=1))[:6]: ce.append((ci,int(j)))
    ce=np.asarray(ce); crest=np.linalg.norm(ctrl[ce[:,0]]-rest[ce[:,1]],axis=1)
    def ext_at(x):
        f=np.zeros_like(x); 
        for ci,j in ce:
            d=x[j]-ctrl[ci]; L=np.linalg.norm(d)
            if L>1e-9: f[j]+=5000*(L-crest[np.where((ce[:,0]==ci)&(ce[:,1]==j))[0][0]])*d/L
        return f
    exts=np.stack([ext_at(x) for x in fr[:-1]])
    fem=ICANNFem("firm"); fem.elem=tets; fem.rest=rest
    X=rest[tets]; Dm=np.stack([X[:,1]-X[:,0],X[:,2]-X[:,0],X[:,3]-X[:,0]],2); fem.Dm_inv=np.linalg.inv(Dm); fem.V0=np.abs(np.linalg.det(Dm))/6
    fem.free=np.ones(n,bool); fem.bodyid=np.arange(n); fem.dofadr=np.arange(3*n).reshape(n,3)
    fem.state=FemState(np.repeat(np.eye(3)[None],len(tets),0),np.repeat(np.eye(3)[None],len(tets),0))
    fic=np.asarray([fem.forces_at(x)[0] for x in fr[:-1]],np.float32); f_s=float(np.std(fic)+1e-6)
    H=[];E=[]
    for k in range(len(vels)):
        u=fr[k]-rest
        H.append(np.concatenate([u,rest*50,vels[k]*100,exts[k]*20],1))
        d=fr[k,edges[:,1]]-fr[k,edges[:,0]]; dr=rest[edges[:,1]]-rest[edges[:,0]]
        E.append(np.concatenate([d*100,dr*100,(np.linalg.norm(d,axis=1)/np.linalg.norm(dr,axis=1))[:,None]],1))
    H=np.asarray(H);E=np.asarray(E)
    Hm, Hs = H.mean((0,1),keepdims=True), H.std((0,1),keepdims=True)+1e-6
    Em, Es = E.mean((0,1),keepdims=True), E.std((0,1),keepdims=True)+1e-6
    Ht=torch.tensor((H-Hm)/Hs); Et=torch.tensor((E-Em)/Es)
    Vt=torch.tensor(dv/dv_s); Ft=torch.tensor(fic/f_s)
    model=Net(); opt=torch.optim.Adam(model.parameters(),5e-4); mse=nn.MSELoss(); tt=torch.tensor(tets)
    for ep in range(600):
        opt.zero_grad(); loss=0.0; dl=0.0; pl=0.0
        for i in range(len(Ht)):
            vp,fp=model(Ht[i],Et[i],ei)
            lv=mse(vp,Vt[i]); lf=mse(fp,Ft[i])
            xnext=torch.tensor(fr[i])+ (torch.tensor(vprev[i])+vp*dv_s)*dt
            Xe=xnext[tt]; Ds=torch.stack([Xe[:,1]-Xe[:,0],Xe[:,2]-Xe[:,0],Xe[:,3]-Xe[:,0]],2)
            Fm=Ds@torch.tensor(fem.Dm_inv); J=torch.det(Fm).clamp_min(1e-6)
            lJ=((J-1)**2).mean()+torch.relu(-J+0.5).mean()
            d=xnext[edges[:,1]]-xnext[edges[:,0]]; L0=torch.tensor(np.linalg.norm(rest[edges[:,1]]-rest[edges[:,0]],axis=1))
            lstrain=((d.norm(dim=1)/L0-1)**2).mean()
            loss=loss+lv+0.02*lf+0.01*lJ+0.01*lstrain
            dl+=float(lv); pl+=float(lJ+lstrain)
        loss=loss/len(Ht); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        if ep%100==0: print(ep,float(loss),"vel",dl/len(Ht),"phys",pl/len(Ht),flush=True)
    torch.save({"state":model.state_dict(),"rest":rest,"tets":tets,"edges":edges,"Hm":Hm,"Hs":Hs,"Em":Em,"Es":Es,"dv_s":dv_s},ROOT/"artifacts/p2/phys/pure_gnn2.pt")
    # pure rollout
    model.eval(); x=torch.tensor(fr[0]); v=torch.tensor(vels[0]); out=[x.numpy().copy()]
    with torch.no_grad():
        for k in range(1,60):
            u=x-torch.tensor(rest); hn=torch.tensor((np.concatenate([u.numpy(),rest*50,v.numpy()*100,ext_at(x.numpy())*20],1)-Hm)/Hs)
            d=x[edges[:,1]]-x[edges[:,0]]; dr=torch.tensor(rest[edges[:,1]]-rest[edges[:,0]])
            he=torch.tensor((np.concatenate([d.numpy()*100,dr.numpy()*100,(d.norm(dim=1)/dr.norm(dim=1))[:,None].numpy()],1)-Em)/Es)
            vp,_=model(hn,he,ei); dvp=vp*dv_s; v=v+dvp; x=x+v*dt; x[:,2]=torch.clamp(x[:,2],0,0.2); out.append(x.numpy().copy())
    out=np.asarray(out); np.savez(ROOT/"artifacts/p2/phys/pure_gnn2_rollout.npz",rest=rest,frames=out,tets=tets)
    print("rollout",out[-1][:,2].min(),out[-1][:,2].max())


if __name__=="__main__": main()
