"""V8-closed: immutable V8 geometry, fresh grayscale fluid evidence."""
from __future__ import annotations
import os, sys, json, hashlib
from pathlib import Path
from datetime import datetime, timezone
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
sys.dont_write_bytecode = True
import numpy as np
from scipy import ndimage as ndi
from am_io_register_V8 import mmap_am, parse_am, allocate_partial, finalize
from pilot_common_V8 import make_label_header
from reaction_pilot_common_V8 import normalize_reaction_to_wet, gmm2, component_log_odds, PARAMETERS
REVISION = 'V8-closed-r1'
S6 = ndi.generate_binary_structure(3, 1)
S26 = np.ones((3, 3, 3), bool)
SIX = [('Exterior',0,'0 0 0'),('Rock',1,'0.32 0.72 0.28'),
       ('CO2_initial_pore',2,'0.96 0.16 0.12'),('Brine_initial_pore',3,'0.15 0.65 1'),
       ('CO2_new_pore',4,'0.72 0.03 0.02'),('Brine_new_pore',5,'0.1 0.9 0.85')]
THREE = [('Exterior',0,'0 0 0'),('Rock',1,'0.32 0.72 0.28'),('CO2',2,'0.96 0.16 0.12'),('Brine',3,'0.15 0.65 1')]
def now(): return datetime.now(timezone.utc).isoformat()


def jsonable(x):
    if isinstance(x, Path): return str(x)
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, np.dtype): return str(x)
    raise TypeError(type(x).__name__)


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(str(path)+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=jsonable), encoding='utf-8')
    os.replace(temp, path)


def close_all(arrays):
    for a in arrays:
        if hasattr(a,'_mmap') and a._mmap is not None: a._mmap.close()


def source_signature(paths):
    return {k:dict(path=str(p), size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns) for k,p in paths.items()}


def fit_fluid(norm, p0, rock):
    values = norm[p0][::6]
    if len(values) > 20000: values = values[::int(np.ceil(len(values)/20000))]
    fit = gmm2(values)
    # BIC is a diagnostic, not proof that either component represents a phase.
    x = np.asarray(values, float)
    std = max(float(x.std()),1.) if x.size else 1.
    mean = float(x.mean()) if x.size else 0.
    ll1 = float(np.sum(-np.log(std)-.5*((x-mean)/std)**2-.5*np.log(2*np.pi)))
    terms=np.column_stack([np.log(fit['weights'][k]+1e-12)-np.log(fit['stds'][k])
        -.5*((x-fit['means'][k])/fit['stds'][k])**2-.5*np.log(2*np.pi) for k in (0,1)])
    ll2=float(np.logaddexp(terms[:,0],terms[:,1]).sum())
    bic1=2*np.log(max(x.size,1))-2*ll1; bic2=5*np.log(max(x.size,1))-2*ll2
    rock_vals=norm[rock][::8]
    rmedian=float(np.median(rock_vals)) if rock_vals.size else mean
    fit.update(bic_advantage_two=bic1-bic2, rock_median=rmedian,
               separated=bool(bic1-bic2>10 and fit['separation']>=1.0 and fit['means'][0]<rmedian))
    return fit


