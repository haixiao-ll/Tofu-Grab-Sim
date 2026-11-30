# -*- coding: utf-8 -*-
"""从 iCANN 单轴压缩估计等效杨氏模量。"""
import sys, json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src")); sys.path.insert(0,str(ROOT/"data/extracted/model_training"))
from tofu_sim.sim.icann_fem import ICANNFem, FemState
import meshio
m=meshio.read(ROOT/"assets/mujoco/tofu_block_coarse.msh"); pts=np.asarray(m.points,float); tets=np.asarray([c.data for c in m.cells if c.type=="tetra"][0],int)
X=pts[tets]; Dm=np.stack([X[:,1]-X[:,0],X[:,2]-X[:,0],X[:,3]-X[:,0]],2); Dm_inv=np.linalg.inv(Dm); V0=np.abs(np.linalg.det(Dm))/6
out={}
for tofu in ("silken","firm","extrafirm"):
 fem=ICANNFem(tofu); fem.elem=tets; fem.rest=pts; fem.Dm_inv=Dm_inv; fem.V0=V0
 fem.free=np.ones(len(pts),bool); fem.bodyid=np.arange(len(pts)); fem.dofadr=np.arange(3*len(pts)).reshape(len(pts),3)
 fem.state=FemState(np.repeat(np.eye(3)[None],len(tets),0),np.repeat(np.eye(3)[None],len(tets),0))
 eps=0.02; x=pts.copy(); x[:,2]*=1-eps
 f,_=fem.forces_at(x)
 top=pts[:,2]>0.019; area=0.03*0.03
 stress=abs(f[top,2].sum())/area; E=stress/eps
 out[tofu]={"E_kPa":float(E/1000),"stress_kPa":float(stress/1000),"eps":eps}
 print(tofu,out[tofu])
(ROOT/"artifacts/p2/phys").mkdir(parents=True,exist_ok=True)
(ROOT/"artifacts/p2/phys/icann_modulus.json").write_text(json.dumps(out,indent=2))
