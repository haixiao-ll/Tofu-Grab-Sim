# -*- coding: utf-8 -*-
"""iCANN PK2 单轴标定，输出等效切线模量。"""
import sys, json
from pathlib import Path
import numpy as np, meshio
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src")); sys.path.insert(0,str(ROOT/"data/extracted/model_training"))
from tofu_sim.sim.icann_fem import ICANNFem, FemState
m=meshio.read(ROOT/"assets/mujoco/tofu_block_coarse.msh"); pts=np.asarray(m.points); tets=np.asarray([c.data for c in m.cells if c.type=="tetra"][0],int)
out={}
for tofu in ("silken","firm","extrafirm"):
 fem=ICANNFem(tofu); fem.elem=tets; fem.rest=pts
 X=pts[tets]; Dm=np.stack([X[:,1]-X[:,0],X[:,2]-X[:,0],X[:,3]-X[:,0]],2); fem.Dm_inv=np.linalg.inv(Dm); fem.V0=np.abs(np.linalg.det(Dm))/6
 fem.free=np.ones(len(pts),bool); fem.bodyid=np.arange(len(pts)); fem.dofadr=np.arange(3*len(pts)).reshape(len(pts),3)
 fem.state=FemState(np.repeat(np.eye(3)[None],len(tets),0),np.repeat(np.eye(3)[None],len(tets),0))
 eps=[]; P=[]
 for e in np.linspace(0.01,0.15,8):
  x=pts.copy(); x[:,2]*=1-e; _,pk2=fem.forces_at(x); eps.append(e); P.append(float(np.mean(pk2[:,2,2])))
 E=np.polyfit(eps,P,1)[0]
 out[tofu]={"E_MPa":float(E),"P_MPa":P,"eps":eps}
 print(tofu,E)
(ROOT/"artifacts/p2/phys/icann_calib.json").write_text(json.dumps(out,indent=2))
