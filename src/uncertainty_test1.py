from __future__ import annotations
import os, sys, json, hashlib, platform, time, argparse, shutil
from pathlib import Path
from dataclasses import asdict, replace
from closed_common import *
import scipy
import initial_state_common_V8 as initial_code
import reaction_pilot_common_V8 as reaction_code
import fluid_evidence_V8_closed as fluid_code
from components_exact_V8 import filter_components_inplace
from components_V8_closed import filter_seeded
from porosity_dry_wet_V8 import scan, smooth
ORIGINAL_GMM=reaction_code.gmm2
BASE_SEEDS={'Exp3':26092403,'Exp1':26092401,'Exp4':26092404}
P0_MATS=[('Exterior',0,'0 0 0'),('Rock',1,'0.32 0.72 0.28'),('Pore',2,'0.15 0.65 1')]
PROVENANCE_MATS=[('Exterior',0,'0 0 0'),('Rock0',1,'0.32 0.72 0.28'),
                 ('Dry_baseline_pore',2,'0.15 0.65 1'),('Wet_added_pore',3,'0.1 0.9 0.85')]
def bootstrap_weights(shape,seed,z,realization):
    """Pairs block bootstrap: integer multiplicities shared by all modalities.
    64x64 XY blocks, 32 Z planes per block. Stratify by four radial bands.
    This is a prespecified sensitivity scale, not a measured independence scale.
    """
    if realization==0:return np.ones(shape,np.uint8)
    by,bx=(int(np.ceil(s/64)) for s in shape)
    yy,xx=np.mgrid[:by,:bx]
    radius=np.sqrt(((yy+.5)*64-shape[0]/2)**2+((xx+.5)*64-shape[1]/2)**2)/(min(shape)/2)
    strata=np.minimum((radius*4).astype(int),3)
    rng=np.random.default_rng(np.random.SeedSequence([seed,realization,z//32]))
    multiplicity=np.zeros((by,bx),np.uint8)
    for group in range(4):
        ids=np.flatnonzero(strata.ravel()==group)
        if len(ids):multiplicity.ravel()[ids]=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)))
    return np.repeat(np.repeat(multiplicity,64,axis=0),64,axis=1)[:shape[0],:shape[1]]


def repeated(values,weights):
    out=np.repeat(np.asarray(values,float),np.asarray(weights,int))
    if out.size<32:raise RuntimeError('Too few bootstrap calibration observations; do not silently reuse nominal model')
    return out


def fitted(values,mask,weights,step=6):
    s=mask[::step,::step]
    return ORIGINAL_GMM(repeated(values[::step,::step][s],weights[::step,::step][s]))


def normalize(reference,target,stable,weights,kind):
    support=stable & ndi.binary_erosion(stable,structure=np.ones((3,3),bool))
    if support.sum()<64:support=stable
    small=support[::4,::4]
    fit_sample=support[::3,::3]
    fit_weights=weights[::3,::3][fit_sample][::3]
    x=repeated(reference[::3,::3][fit_sample][::3],fit_weights)
    y=repeated(target[::3,::3][fit_sample][::3],fit_weights)
    keep=np.ones(x.size,bool); slope=1.;offset=float(np.median(y-x))
    for _ in range(5):
        if keep.sum()<32:raise RuntimeError('Insufficient robust affine support')
        slope,offset=np.polyfit(x[keep],y[keep],1)
        residual=y-slope*x-offset
        centre=np.median(residual[keep]);sigma=1.4826*np.median(abs(residual[keep]-centre))+1
        keep=abs(residual-centre)<2.5*sigma
    if not np.isfinite(slope):raise RuntimeError(f'Nonfinite calibration slope {slope}')
    slope=float(slope);offset=float(offset)
    res=target[::4,::4].astype(np.float32)-(slope*reference[::4,::4].astype(np.float32)+offset)
    vals=repeated(res[small],weights[::4,::4][small])
    c=float(np.median(vals));s=float(1.4826*np.median(abs(vals-c))+1)
    support_small=small & (abs(res-c)<2.5*s)
    w=support_small*weights[::4,::4].astype(np.float32)
    kernel=18. if kind=='initial' else 15.
    den=ndi.gaussian_filter(w,kernel)
    local=ndi.gaussian_filter(res*w,kernel)/np.maximum(den,1e-4)
    local[den<.02]=c
    local=ndi.zoom(local,(reference.shape[0]/local.shape[0],reference.shape[1]/local.shape[1]),order=1,prefilter=False)[:reference.shape[0],:reference.shape[1]]
    # Preserve the production estimator for an apples-to-apples sensitivity
    # experiment, but explicitly FLAG its floor activation as poor calibration.
    # This is not evidence that a negative fitted gain is physically meaningful.
    norm=ndi.gaussian_filter((target.astype(np.float32)-offset-local)/max(slope,.05),.8)
    diff=norm-reference.astype(np.float32)
    vals=repeated(diff[support],weights[support])
    c=float(np.median(vals));s=float(1.4826*np.median(abs(vals-c))+1)
    report=dict(slope=float(slope),offset=float(offset),local_correction_min=float(local.min()),
                local_correction_max=float(local.max()),stable_rock_voxels=int(support.sum()),
                bootstrap_sample_count=int(len(vals)),rock_residual_centre=c,rock_residual_sigma=s,
                stable_rock_residual_centre=c,stable_rock_residual_sigma=s,
                calibration_warning=bool(slope<=.05),normalization_denominator=max(slope,.05))
    return norm,diff,report


def initial_plane(dry,wet,core,w):
    p=initial_code.PARAMETERS
    # Historical calibration domain only, deterministic from immutable dry.
    # This never replaces the fixed common analysis mask in any output.
    fit_core,_=initial_code.specimen_core(dry)
    fit=fitted(dry,fit_core,w);odds=-reaction_code.component_log_odds(dry,fit)
    dp=initial_code.hysteresis_components(fit_core&(odds>p.dry_weak_log_odds),fit_core&(odds>p.dry_seed_log_odds),4)
    r=fit_core&~dp
    stable=r&(odds<p.stable_rock_log_odds)&~ndi.binary_dilation(dp,structure=np.ones((3,3),bool),iterations=2)
    norm,diff,report=normalize(dry,wet,stable,w,'initial')
    wf=fitted(norm,fit_core,w);wo=reaction_code.component_log_odds(norm,wf)
    safe=ndi.distance_transform_cdt(fit_core,metric='chessboard')>p.core_edge_guard_pixels
    c,s=report['rock_residual_centre'],report['rock_residual_sigma']
    weak=r&safe&(diff>c+p.wet_override_weak_sigma*s)&(wo>p.wet_absolute_weak_log_odds)
    seed=r&safe&(diff>c+p.wet_override_seed_sigma*s)&(wo>p.wet_absolute_seed_log_odds)
    grown=initial_code.hysteresis_components(weak,seed,p.minimum_override_component_pixels)
    override=initial_code.select_wet_override_components(grown,seed,dp,p)
    provenance=np.zeros(dry.shape,np.uint8);provenance[core]=1;provenance[dp&core]=2;provenance[override&core]=3
    report.update(dry_fit=fit,wet_fit=wf)
    return provenance,report


def reaction_plane(name,reaction,wet,initial,w):
    # Only the estimator is replaced; the published V8 evidence rules are reused.
    norm,diff,nr=normalize(wet,reaction,initial==1,w,'reaction')
    p0=initial==2
    fit=ORIGINAL_GMM(repeated(norm[p0][::6],w[p0][::6]))
    previous_norm=reaction_code.normalize_reaction_to_wet;previous_gmm=reaction_code.gmm2
    try:
        reaction_code.normalize_reaction_to_wet=lambda *args:(norm,diff,nr)
        reaction_code.gmm2=lambda values:fit
        return reaction_code.reaction_plane_from_initial_r4(name,reaction,wet,initial,replace(reaction_code.PARAMETERS[name],core_edge_guard_pixels=0))
    finally:
        reaction_code.normalize_reaction_to_wet=previous_norm;reaction_code.gmm2=previous_gmm


def fluid_plane(name,reaction,wet,initial,geometry,w):
    norm,diff,nr=normalize(wet,reaction,initial==1,w,'reaction')
    def fit_phase(n,p0,rock):
        vals=n[p0][::6];ws=w[p0][::6]
        if len(vals)>20000:
            stride=int(np.ceil(len(vals)/20000));vals=vals[::stride];ws=ws[::stride]
        x=repeated(vals,ws);f=ORIGINAL_GMM(x)
        sd=max(float(x.std()),1);mu=float(x.mean())
        ll1=float((-np.log(sd)-.5*((x-mu)/sd)**2-.5*np.log(2*np.pi)).sum())
        t=[np.log(f['weights'][k]+1e-12)-np.log(f['stds'][k])-.5*((x-f['means'][k])/f['stds'][k])**2-.5*np.log(2*np.pi) for k in (0,1)]
        advantage=float(2*(np.logaddexp(*t).sum()-ll1)-3*np.log(len(x)))
        rv=n[rock][::8];rm=float(np.median(rv)) if len(rv) else mu
        f.update(bic_advantage_two=advantage,rock_median=rm,separated=bool(advantage>10 and f['separation']>=1 and f['means'][0]<rm))
        return f
    pn=fluid_code.normalize_reaction_to_wet;pf=fluid_code.fit_fluid
    try:
        fluid_code.normalize_reaction_to_wet=lambda *args:(norm,diff,nr)
        fluid_code.fit_fluid=fit_phase
        return fluid_code.evidence_plane(name,reaction,wet,initial,geometry)
    finally:fluid_code.normalize_reaction_to_wet=pn;fluid_code.fit_fluid=pf


