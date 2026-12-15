"""Clean-directory import checks and a tiny CPU execution check, no real data."""
from pathlib import Path
import ast
import importlib
import json
import os
import platform
import runpy
import sys
import time
import warnings

ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
os.environ['MPLBACKEND']='Agg'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
sys.dont_write_bytecode=True
start=time.time()
report={'python':platform.python_version(),'source_modules':[],
        'driver_checks':[],'driver_import_statements':{},'environment':{}}
for p in sorted((ROOT/'src').glob('*.py')):
    if p.name=='__init__.py':continue
    mod=importlib.import_module('src.'+p.stem)
    assert Path(mod.__file__).resolve().is_relative_to(ROOT)
    report['source_modules'].append('src.'+p.stem)

# Execute import statements, including imports within driver functions, while
# avoiding data reading or training code at module/function level.
for p in sorted((ROOT/'scripts').glob('*.py')):
    tree=ast.parse(p.read_text(),filename=str(p))
    imports=[n for n in ast.walk(tree) if isinstance(n,(ast.Import,ast.ImportFrom))
             and not (isinstance(n,ast.ImportFrom) and n.module=='__future__')]
    ns={}
    for n in imports:
        exec(compile(ast.fix_missing_locations(ast.Module(body=[n],type_ignores=[])),str(p),'exec'),ns)
    report['driver_import_statements'][p.name]=len(imports)

original=['hidden_twohead.py','rotating_twohead.py','dr_grid_variants.py',
          'dr_grid_twitch.py','fb100_heatmap.py','multisource_panel.py']
for name in original:
    runpy.run_path(str(ROOT/'scripts'/name),run_name='_package_import_check_'+Path(name).stem)
    report['driver_checks'].append({'driver':name,'importable':True,
          'executed_experiment':False})

import numpy as np
import torch
torch.set_num_threads(2)
from src.data import make_context,simulate_outcomes
from src.crossfit_gnn import gnn_crossfit_transport
from src.determinism import set_global_determinism
set_global_determinism()
n=24
edges=sorted({(i,(i+j)%n) for i in range(n) for j in [1,-1,2,-2]})
ei=torch.tensor(edges).T.contiguous()
g=torch.Generator().manual_seed(20261031)
zs=torch.randn(n,6,generator=g)
zt=torch.randn(n,6,generator=g)
zt[:,0]+=.25
def domain(z,seed,interventional):
    c=make_context(z,ei)
    s=simulate_outcomes(c,ei,seed=seed,interventional=interventional,
                        exp_edges=(1/3,2/3),beta_curv=1.,deg_ref=(4.,1.))
    return {**c,**s,'n':n,'name':'package_cpu_smoke','edge_index':ei}
s,t=domain(zs,11,True),domain(zt,29,False)
report['cpu_smoke']={}
for corrupt in [False,True]:
    ans=gnn_crossfit_transport(s,t,n_folds=2,seed=3,gnn_epochs=2,pi_s_epochs=2,
                hidden=8,mu_kind='twohead',corrupt_weights=corrupt,device='cpu')
    vals={k:float(v) for k,v in ans.items() if k.startswith('tau_') or k.startswith('se_')}
    assert vals and all(np.isfinite(v) for v in vals.values())
    for effect in ['dir','spill','total']:
        for key in ['plug','dr','sn','snshr','snshr2']:
            assert 'tau_'+effect+'_'+key in vals
    report['cpu_smoke']['corrupt_'+str(corrupt).lower()]={'finite':True,'outputs':vals}
for name in ['torch','torch_geometric','numpy','scipy','sklearn','pandas','matplotlib']:
    m=importlib.import_module(name)
    report['environment'][name]=m.__version__
report['status']='PASS'
report['elapsed_seconds']=time.time()-start
print(json.dumps(report,indent=2))
