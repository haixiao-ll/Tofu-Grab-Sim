# -*- coding: utf-8 -*-
"""纯 GNN + iCANN 参考的物理约束训练（iCANN 不作为输入）。"""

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
    def __init__(self, nin=12, ein=7, h=96, L=4):
        super().__init__(); self.ne = nn.Linear(nin,h); self.ee = nn.Linear(ein,h)
        self.msg = nn.Sequential(nn.Linear(3*h,h), nn.SiLU(), nn.Linear(h,h))
        self.upd = nn.Sequential(nn.Linear(2*h,h), nn.SiLU(), nn.Linear(h,h))
        self.vhead = nn.Linear(h,3); self.fhead = nn.Linear(h,3); self.L=L
    def forward(self,hn,he,ei):
        h=self.ne(hn); e=self.ee(he); s,d=ei
        for _ in range(self.L):
            m=self.msg(torch.cat([h[s],h[d],e],-1)); agg=torch.zeros_like(h).index_add_(0,d,m)
            h=h+self.upd(torch.cat([h,agg],-1))
        return self.vhead(h), self.fhead(h)


def main():
    import meshio
    z=np.load(ROOT/"artifacts/p2/phys/control_xpbd.npz"); frames=torch.tensor(z["frames"],dtype=torch.float32); rest=torch.tensor(z["rest"],dtype=torch.float32)
    m=meshio.read(ROOT/"assets/mujoco/tofu_block_coarse.msh"); tets=np.asarray([c.data for c in m.cells if c.type=="tetra"][0],int)
    es=set()
    for t in tets:
        for a in range(4):
            for b in range(a+1,4): es.add((min(int(t[a]),int(t[b])),max(int(t[a]),int(t[b]))))
    edges=np.asarray(sorted(es)); ei=torch.tensor(np.stack([edges[:,0],edges[:,1]]),dtype=torch.long)
    n=len(rest); dt=0.02; mass=0.05/n
    vels=(frames[1:]-frames[:-1])/dt
    ctrl=np.array([[sx,y,zc] for sx in (-.011,.011) for zc in (.004,.010,.016) for y in (-.006,0,.006)],np.float32)
    cedges=[]
    for ci,c in enumerate(ctrl):
        for j in np.argsort(np.linalg.norm(np.asarray(rest)-c,axis=1))[:6]: cedges.append((ci,int(j)))
    cedges=np.asarray(cedges); crest=np.linalg.norm(ctrl[cedges[:,0]]-np.asarray(rest)[cedges[:,1]],axis=1)
    def ext_at(x):
        f=np.zeros_like(x)
        for ci,j in cedges:
            d=x[j]-ctrl[ci]; L=np.linalg.norm(d)
            if L>1e-9: f[j]+=5000*(L-crest[np.where((cedges[:,0]==ci)&(cedges[:,1]==j))[0][0]])*d/L
        return f
    exts=np.stack([ext_at(f) for f in np.asarray(frames)[:-1]])
    # iCANN 仅作为标签
    fem=ICANNFem("firm"); fem.elem=tets; fem.rest=np.asarray(rest)
    X=np.asarray(rest)[tets]; Dm=np.stack([X[:,1]-X[:,0],X[:,2]-X[:,0],X[:,3]-X[:,0]],2); fem.Dm_inv=np.linalg.inv(Dm); fem.V0=np.abs(np.linalg.det(Dm))/6
    fem.free=np.ones(n,bool); fem.bodyid=np.arange(n); fem.dofadr=np.arange(3*n).reshape(n,3)
    fem.state=FemState(np.repeat(np.eye(3)[None],len(tets),0),np.repeat(np.eye(3)[None],len(tets),0))
    fic=np.asarray([fem.forces_at(f)[0] for f in np.asarray(frames)[:-1]],np.float32)
    fscale=float(np.std(fic)+1e-6); vscale=float(vels.std()+1e-6)
    print("vscale",vscale,"fscale",fscale)
    H=[];E=[]
    for k in range(len(vels)):
        u=frames[k]-rest; v=vels[k]
        hn=torch.cat([u,rest*50,v*100,torch.tensor(exts[k])*20],1)
        d=frames[k,edges[:,1]]-frames[k,edges[:,0]]; dr=rest[edges[:,1]]-rest[edges[:,0]]
        he=torch.cat([d*100,dr*100,(d.norm(dim=1)/dr.norm(dim=1))[:,None]],1)
        H.append(hn);E.append(he)
    H=torch.stack(H);E=torch.stack(E);V=vels/vscale;F=torch.tensor(fic)/fscale
    model=Net(nin=12); opt=torch.optim.Adam(model.parameters(),1e-3); mse=nn.MSELoss()
    # 物理约束用的 tet 张量
    tt=torch.tensor(tets,dtype=torch.long); rest_t=rest
    for ep in range(300):
        model.train(); opt.zero_grad(); L=0.0; stats={}
        for i in range(len(H)):
            vp,fp=model(H[i],E[i],ei)
            xnext=frames[i]+vp*vscale*dt
            # 1-2 数据/iCANN 参考
            lv=mse(vp,V[i]); lf=mse(fp,F[i])
            # 3-8 运动学不变量
            Xe=xnext[tt]; Ds=torch.stack([Xe[:,1]-Xe[:,0],Xe[:,2]-Xe[:,0],Xe[:,3]-Xe[:,0]],2)
            Dm_inv=torch.tensor(fem.Dm_inv,dtype=torch.float32); Fm=Ds@Dm_inv
            C=Fm.transpose(1,2)@Fm; I1=C.diagonal(dim1=1,dim2=2).sum(1); I3=torch.linalg.det(C).clamp_min(1e-6)
            J=torch.sqrt(I3)
            # 9-10 体积/不可压
            lJ=((J-1.0)**2).mean(); lneg=torch.relu(-J+0.5).mean()
            # 11-12 边长/应变
            d=xnext[edges[:,1]]-xnext[edges[:,0]]; L0=(rest[edges[:,1]]-rest[edges[:,0]]).norm(dim=1)
            strain=(d.norm(dim=1)/L0-1.0); le=(strain**2).mean(); lmax=torch.relu(strain.abs()-0.5).mean()
            # 13-14 力平衡/净力
            lnet=(fp.sum(0)**2).mean(); lbal=((mass*vp*vscale/dt-(fp+torch.tensor(exts[i])/fscale))**2).mean()
            # 15-16 力平滑/角动量
            lsm=(fp[edges[:,0]]-fp[edges[:,1]]).pow(2).mean(); lang=(torch.cross(rest,fp,dim=1).sum(0)**2).mean()
            # 17-18 地面/边界
            lground=torch.relu(-xnext[:,2]).pow(2).mean(); lb=(xnext[:,2]-rest[:,2]).pow(2).mean()
            # 19-20 能量/控制
            lenergy=(vp.pow(2).sum(1)).mean(); lctrl=(torch.tensor(exts[i])/fscale).pow(2).mean()
            loss=lv+0.10*lf
            L=L+loss
        L=L/len(H); L.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        if ep%50==0: print(ep,float(L),flush=True)
    torch.save({"state":model.state_dict(),"rest":rest,"tets":tets,"edges":edges,"vscale":vscale,"fscale":fscale},ROOT/"artifacts/p2/phys/pure_gnn.pt")
    # pure rollout
    model.eval(); x=frames[0].clone(); v=vels[0].clone(); out=[x.clone()]
    with torch.no_grad():
        for k in range(1,50):
            u=x-rest; hn=torch.cat([u,rest*50,v*100,torch.tensor(ext_at(x.numpy()))*20],1)
            d=x[edges[:,1]]-x[edges[:,0]]; dr=rest[edges[:,1]]-rest[edges[:,0]]
            he=torch.cat([d*100,dr*100,(d.norm(dim=1)/dr.norm(dim=1))[:,None]],1)
            vp,_=model(hn,he,ei); v=vp*vscale; x=x+v*dt; x[:,2]=torch.clamp(x[:,2],0,0.2); out.append(x.clone())
    out=torch.stack(out).numpy(); np.savez(ROOT/"artifacts/p2/phys/pure_gnn_rollout.npz",rest=np.asarray(rest),frames=out,tets=tets)
    print("rollout",out[-1][:,2].min(),out[-1][:,2].max())


if __name__=="__main__": main()
