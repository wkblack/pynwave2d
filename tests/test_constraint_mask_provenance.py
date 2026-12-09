"""Stock solver.main event/CSV replay with injected states, not a physical evolution."""
from pathlib import Path
import csv
import math
import unittest
import sys
from unittest.mock import patch
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'bssn'),str(root)]
import solver
from tempfile import TemporaryDirectory

def case(interval,initial):
    step=0
    horizon_checks=[]
    masks=[]
    original_mask=solver.butil.set_bhmask
    class ClockOnly:
        def __init__(self,e,g):
            pass
        def step(self,e,g,dt):
            nonlocal step
            step+=1
    def source(self,u,g):
        r=g.xi[0]
        self.C[0][:]=4.*(r==.375)
        self.C[1][:]=self.C[0]
        self.C[2][:]=self.C[0]
    def fake_h(self,g,guess):
        horizon_checks.append(step)
        z={0:initial,3:.50}.get(step)
        return z,(1. if z is not None else None),np.zeros_like(g.xi[0])
    def record_mask(out,r,rin,rout):
        original_mask(out,r,rin,rout)
        n=int(np.sum(out[3:-3]))
        masks.append((step,rin,n,int(np.sum(out))))
    with TemporaryDirectory() as tmp:
        par=Path(tmp)/"config.toml"
        par.write_text(f"""Nx=16
Nt=4
NGhost=3
Xmin=0.0
Xmax=4.0
cfl=0.1
eta=2.0
D1="E642"
D2="E642"
BHMask=false
Mass=1.0
collapsed_lapse=true
initial_data="Puncture"
output_interval={interval}
print_interval=2
bhmask_outer_radius=0.9
output_dir="{tmp}/run"
""")
        with patch.object(solver,'RK4',ClockOnly), patch.object(solver.bssn.BSSN,'cal_constraints',source), patch.object(solver.bssn.BSSN,'find_horizon',fake_h), patch.object(solver.butil,'set_bhmask',record_mask):
            solver.main(par)
        f=Path(tmp)/"run_0/bssn_constraints.dat"
        data=list(csv.DictReader(f.open()))
    assert len(data)==3 and float(data[-1]['time'])==.1 and data[-1]['horizon_found']=='False'
    return data[-1], horizon_checks, masks

class ConstraintMaskProvenanceTests(unittest.TestCase):
    def test_snapshot_refresh_changes_only_accounted_support(self):
        plan = [(10,.25,2.,3,[0,2,4],0), (3,.25,0.,2,[0,2,3,4],3),
                (10,1.,None,0,[0,2,4],0), (10,None,2.,4,[0,2,4],-1)]
        for interval,initial,h,n,event_steps,source in plan:
            with self.subTest(interval=interval,initial=initial):
                saved,steps,masks=case(interval,initial)
                self.assertEqual(event_steps, steps)
                self.assertEqual(n,masks[-1][2])
                self.assertEqual(n,int(saved['constraint_physical_count']))
                self.assertEqual(source,int(saved['mask_source_step']))
                for key in ('Ham','Mom','Gamcon'):
                    if h is None:
                        self.assertTrue(math.isnan(float(saved[key])))
                    else:
                        self.assertEqual(h,float(saved[key]))

    def test_reduction_ignores_ghost_values(self):
        c=np.array([100.,2.,0.,100.])
        self.assertEqual((1.,1.,1.,2),solver.constraint_norms([c,c,c],.25,np.ones(4),1))
