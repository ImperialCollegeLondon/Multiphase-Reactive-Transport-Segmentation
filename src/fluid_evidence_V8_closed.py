from closed_common import *
PARAMS = {
    'Exp3': dict(weak_odds=-0.10, seed_odds=-1.0, weak_rock_sigma=0.15, seed_rock_sigma=1.2, minimum=256),
    'Exp1': dict(weak_odds=-0.15, seed_odds=-1.1, weak_rock_sigma=0.20, seed_rock_sigma=1.3, minimum=256),
    'Exp4': dict(weak_odds=-0.20, seed_odds=-1.4, weak_rock_sigma=0.60, seed_rock_sigma=2.0, minimum=384),
}
def evidence_plane(name, reaction, wet, initial, pore_geometry):
    core=initial>0; p0=initial==2; r0=initial==1; pore=pore_geometry==2
    p=PARAMS[name]; old=PARAMETERS[name]
    norm,diff,norm_report=normalize_reaction_to_wet(reaction,wet,r0)
    stable=ndi.binary_erosion(r0 & (pore_geometry==1),structure=np.ones((3,3),bool))
    if stable.sum()<64: stable=r0
    st=stable[::4,::4]; sn=norm[::4,::4]; sd=diff[::4,::4]
    denom=ndi.gaussian_filter(st.astype(np.float32),15)
    rsmall=ndi.gaussian_filter(sn*st,15)/np.maximum(denom,1e-4)
    centre=norm_report['rock_residual_centre']; gs=norm_report['rock_residual_sigma']
    nsmall=1.2533*ndi.gaussian_filter(np.minimum(np.abs(sd-centre),3*gs)*st,15)/np.maximum(denom,1e-4)
    # Never lower the established noise threshold; limit unsupported inflation.
    nsmall=np.clip(nsmall,gs,1.5*gs)
    rmedian=float(np.median(norm[stable])) if stable.any() else 0.
    rsmall[denom<.02]=rmedian; nsmall[denom<.02]=gs
    zoom=(norm.shape[0]/rsmall.shape[0],norm.shape[1]/rsmall.shape[1])
    local_rock=ndi.zoom(rsmall,zoom,order=1,prefilter=False)[:norm.shape[0],:norm.shape[1]]
    sigma=ndi.zoom(nsmall,zoom,order=1,prefilter=False)[:norm.shape[0],:norm.shape[1]]
    fit=fit_fluid(norm,p0,stable)
    odds=component_log_odds(norm,fit)
    # Bimodality alone does not prove gas. An absolute rock-referenced bound
    # applies even when a fitted low component consists of brighter rock edges.
    delta=(diff-centre)/sigma
    dark=(local_rock-norm)/sigma
    weak_abs=(odds<p['weak_odds']) & (dark>p['weak_rock_sigma'])
    seed_abs=(odds<p['seed_odds']) & (dark>p['seed_rock_sigma'])
    if not fit['separated']:
        weak_abs=(dark>1.5) & (norm<fit['means'][1]-2*fit['stds'][1])
        seed_abs=(dark>3.0) & (norm<fit['means'][1]-3*fit['stds'][1])
    weak=pore & weak_abs & (~p0 | (delta < -old.p0_delta_weak_sigma))
    seed=weak & seed_abs & (~p0 | (delta < -old.p0_delta_seed_sigma))
    brine=pore & (odds>0.8) & (norm>fit['means'][1]-1.5*fit['stds'][1]) & (~p0 | (delta>-2.0))
    rocklike=pore & (np.abs(dark)<1) & ~brine
    bits=weak.astype(np.uint8) | (seed.astype(np.uint8)<<1) | (brine.astype(np.uint8)<<2) | (rocklike.astype(np.uint8)<<3)
    if not fit['separated']: bits[pore] |= 16
    diagnostic=dict(normalization=norm_report,fit=fit,weak=int(weak.sum()),seed=int(seed.sum()),
        brine=int(brine.sum()),rocklike_pore=int(rocklike.sum()),parameters=p,
        noise_local_range=[float(sigma.min()),float(sigma.max())])
    return bits,diagnostic


def supported_seeds(bits):
    seed=(bits&2)>0
    # A strong 3-D nucleus requires at least seven strong voxels in its 3x3x3
    # neighborhood, including a strong voxel on an adjacent axial plane.
    count=ndi.convolve(seed.astype(np.uint8),np.ones((3,3,3),np.uint8),mode='constant',cval=0)
    adjacent=np.zeros(seed.shape,bool)
    adjacent[1:] |= seed[:-1]; adjacent[:-1] |= seed[1:]
    # Allow lateral shifts on adjacent planes without accepting mere isolated
    # single-plane noise. Weak growth still uses face connectivity only.
    adjacent=ndi.maximum_filter(adjacent,size=(1,3,3),mode='constant')
    return seed & (count>=7) & adjacent


