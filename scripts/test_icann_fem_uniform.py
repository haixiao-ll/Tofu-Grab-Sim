# -*- coding: utf-8 -*-
"""单 tet / 全网格均匀压缩：直接设 qpos，验证 iCANN-FEM 应力。"""
import argparse, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
import mujoco
from tofu_sim.sim.icann_fem import ICANNFem

def main():
    p=argparse.ArgumentParser(); p.add_argument('--tofu',default='silken'); p.add_argument('--lam',type=float,nargs='+',default=[0.98,0.95,0.90]); args=p.parse_args()
    m=mujoco.MjModel.from_xml_path(str(ROOT/'assets/mujoco/tofu_icann_fem.xml')); d=mujoco.MjData(m); mujoco.mj_forward(m,d)
    fem=ICANNFem(args.tofu); fem.bind_model(m,d)
    rest=fem.rest.copy(); bodyid=fem.bodyid; free=fem.free
    for lam in args.lam:
        target=rest.copy(); target[:,0]*=np.sqrt(lam); target[:,1]*=np.sqrt(lam)
        # pinned vertices: bodyid still >=0 but no dof; skip qpos write via free mask
        q=np.zeros_like(d.qpos)
        for v in np.where(free)[0]:
            adr=fem.dofadr[v]; q[adr:adr+3]=target[v]-m.body_pos[bodyid[v]]
        d.qpos[:]=q; mujoco.mj_forward(m,d)
        x,F,C=fem._kinematics(d)
        PK2,Uv=fem.step_batch(fem.jnp.asarray(fem.state.C_prev),fem.jnp.asarray(fem.state.Uv),fem.jnp.asarray(C),fem.jnp.full((len(fem.elem),),1e-3))
        PK2=np.asarray(PK2); cmean=np.mean([np.diag(c) for c in C],axis=0)
        s11=float(np.mean(PK2[:,0,0]))*fem.norm
        f=fem.nodal_forces(F,PK2)
        print(f'lam={lam:.3f} Cmean={cmean} PK2_11_mean={np.mean(PK2[:,0,0]):.6f} S11={s11:.4f} kPa sumf={f.sum(axis=0)}')
    return 0
if __name__=='__main__': raise SystemExit(main())
