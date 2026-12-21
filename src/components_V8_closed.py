from closed_common import *
from components_exact_V8 import union_all
import time
def filter_seeded(evidence, output, minimum, block_z=24, min_span=3, min_area=24,
                  min_seeds=8, min_seed_fraction=.005):
    """Exact face-connected union across Z blocks; no chunk-local truncation.

    Seed support uses a one-slice halo; labeling has no halo and merges matching
    face labels at block interfaces. Every eligible voxel must be connected to
    its own supported strong nucleus; diagonal-only attachment is insufficient.
    """
    shape=evidence.shape; offset=0; prev=None; parts=[]; pairs=[]; blocks=[]; areas=[]
    t0=time.time()
    for start in range(0,shape[0],block_z):
        end=min(start+block_z,shape[0]); lo=max(0,start-1); hi=min(shape[0],end+1)
        bits=np.asarray(evidence[lo:hi]); seed=supported(bits)[start-lo:end-lo]
        lab,n=ndi.label((np.asarray(evidence[start:end])&1)>0,structure=S6,output=np.int32)
        sizes=np.bincount(lab.ravel(),minlength=n+1).astype(np.int64);sizes[0]=0
        seeds=np.bincount(lab[seed],minlength=n+1).astype(np.int64);seeds[0]=0
        zmin=np.full(n+1,shape[0],np.int32); zmax=np.full(n+1,-1,np.int32)
        for zz in range(end-start):
            counts=np.bincount(lab[zz].ravel(),minlength=n+1);counts[0]=0; ids=np.flatnonzero(counts)
            zmin[ids]=np.minimum(zmin[ids],start+zz);zmax[ids]=start+zz
            areas.append((ids+offset,counts[ids]))
        blocks.append((offset,n))
        np.add(lab,offset,out=lab,where=lab>0)
        if prev is not None:
            valid=(prev>0)&(lab[0]>0)
            if valid.any():
                keys=np.unique((prev[valid].astype(np.uint64)<<np.uint64(32))|lab[0][valid].astype(np.uint64))
                pairs.append(np.column_stack(((keys>>np.uint64(32)).astype(np.int32),(keys&np.uint64(0xffffffff)).astype(np.int32))))
        prev=lab[-1].copy();parts.append((sizes[1:],seeds[1:],zmin[1:],zmax[1:]));offset+=n
        if end%240==0 or end==shape[0]: print('COMPONENT_SCAN',end,'/',shape[0],flush=True)
    parent=union_all(offset,pairs)
    size=np.concatenate(([0],*[p[0] for p in parts]));seed_n=np.concatenate(([0],*[p[1] for p in parts]))
    mn=np.concatenate(([shape[0]],*[p[2] for p in parts]));mx=np.concatenate(([-1],*[p[3] for p in parts]))
    rs=np.bincount(parent,weights=size,minlength=offset+1).astype(np.int64)
    rn=np.bincount(parent,weights=seed_n,minlength=offset+1).astype(np.int64)
    rmin=np.full(offset+1,shape[0],np.int32);rmax=np.full(offset+1,-1,np.int32)
    np.minimum.at(rmin,parent,mn);np.maximum.at(rmax,parent,mx)
    ra=np.zeros(offset+1,np.int64)
    for ids,counts in areas:
        if len(ids):
            roots,inv=np.unique(parent[ids],return_inverse=True)
            ar=np.bincount(inv,weights=counts).astype(np.int64);ra[roots]=np.maximum(ra[roots],ar)
    keep=(rs>=minimum)&(rmax-rmin+1>=min_span)&(ra>=min_area)&(rn>=min_seeds)&(rn>=min_seed_fraction*rs)
    keep[0]=False
    roots=np.flatnonzero((np.arange(offset+1)==parent)&(rs>0))
    kept=roots[keep[roots]]
    for bi,start in enumerate(range(0,shape[0],block_z)):
        end=min(start+block_z,shape[0]);lab,n=ndi.label((np.asarray(evidence[start:end])&1)>0,structure=S6,output=np.int32)
        if n!=blocks[bi][1]:raise RuntimeError('Non-deterministic component labeling')
        np.add(lab,blocks[bi][0],out=lab,where=lab>0)
        output[start:end]=keep[parent[lab]]
    if hasattr(output,'flush'):output.flush()
    return dict(connectivity=6,boundary='exact shared XY face across slabs; seed halo=1; outside=false',
        minimum_voxels=minimum,minimum_z_span=min_span,minimum_max_slice_area=min_area,
        minimum_supported_seeds=min_seeds,minimum_seed_fraction=min_seed_fraction,
        weak_components=len(roots),retained_components=len(kept),weak_voxels=int(rs[roots].sum()),
        retained_voxels=int(rs[kept].sum()),supported_seed_voxels=int(rn[roots].sum()),
        elapsed_seconds=time.time()-t0,
        component_table=[dict(id=int(k),voxels=int(rs[k]),seed_voxels=int(rn[k]),zmin=int(rmin[k]),zmax=int(rmax[k]),max_area=int(ra[k]),retained=bool(keep[k])) for k in roots])


def supported(bits):
    from fluid_evidence_V8_closed import supported_seeds
    return supported_seeds(bits)


