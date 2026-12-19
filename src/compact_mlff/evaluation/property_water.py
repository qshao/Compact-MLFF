"""Periodic water RDFs and observed sampling uncertainty, never automatic validation."""
import numpy as np
from scipy.stats import t as student_t
from compact_mlff.data.split import sha256

PAIRS=(('OO',8,8),('OH',8,1),('HH',1,1))


def rdf_snapshot(atoms,edges):
    edges=np.asarray(edges,dtype=float)
    if edges.ndim!=1 or len(edges)<2 or edges[0]!=0 or np.any(np.diff(edges)<=0):
        raise ValueError('Strict increasing RDF edges starting at zero required')
    if not atoms.pbc.all() or np.linalg.det(atoms.cell.array)<=0 or not np.isfinite(atoms.positions).all():
        raise ValueError('Finite right-handed fully periodic RDF cell required')
    if not set(atoms.numbers)<=set([1,8]):raise ValueError('Only H/O RDF supported')
    heights=1/np.linalg.norm(np.linalg.inv(atoms.cell.array),axis=0)
    if edges[-1]>.5*heights.min()+1e-10:
        raise ValueError('RDF sphere exceeds half a cell-plane height')
    try:
        from matscipy.neighbours import neighbour_list
    except ImportError:
        from ase.neighborlist import neighbor_list as neighbour_list
    i,j,d=neighbour_list('ijd',atoms,cutoff=float(edges[-1]))
    unique=i<j;i,j,d=i[unique],j[unique],d[unique]
    z=atoms.numbers;shell=4*np.pi/3*np.diff(edges**3);curves=[]
    for name,za,zb in PAIRS:
        na=int(sum(z==za));nb=int(sum(z==zb))
        pairs=na*(na-1)/2 if za==zb else na*nb
        if pairs<=0:raise ValueError('Missing species pair population')
        mask=((z[i]==za)&(z[j]==zb))|((z[i]==zb)&(z[j]==za))
        counts=np.histogram(d[mask],edges)[0]
        curves.append(counts*atoms.get_volume()/(pairs*shell))
    # A stable structural coordinate for separate autocorrelation diagnostics.
    oo=(z[i]==8)&(z[j]==8)&(d<3.3)
    coordination=float(2*oo.sum()/sum(z==8))
    return np.asarray(curves),coordination


def effective_sample_size(series):
    """Initial-positive autocorrelation sum, capped by actual sample count.

    Constant observables have undefined correlation time, represented by NaN.
    This estimator is diagnostic; it does not prove stationarity or independence.
    """
    x=np.asarray(series,dtype=float)
    if x.ndim==1:x=x[:,None]
    if len(x)<4 or not np.isfinite(x).all():raise ValueError('At least four finite time samples required')
    shape=x.shape[1:];flat=x.reshape(len(x),-1)
    constant=np.ptp(flat,axis=0)==0
    flat=flat-flat.mean(axis=0)
    n=len(flat);size=1<<(2*n-1).bit_length()
    transform=np.fft.rfft(flat,n=size,axis=0)
    covariance=np.fft.irfft(transform*transform.conj(),n=size,axis=0)[:n//2+1]
    covariance/=np.arange(n,n-len(covariance),-1)[:,None]
    result=np.full(flat.shape[1],np.nan);tau=np.full(flat.shape[1],np.nan)
    for column in range(flat.shape[1]):
        if constant[column]:continue
        variance=covariance[0,column]
        if variance<=np.finfo(float).tiny:continue
        rho=covariance[1:,column]/variance
        stop=np.flatnonzero(rho<=0)
        positive=rho[:stop[0]] if len(stop) else rho
        value=max(1.,float(1+2*positive.sum()))
        tau[column]=value;result[column]=min(float(n),max(1.,n/value))
    return result.reshape(shape),tau.reshape(shape)


def block_summary(curves,block_frames):
    data=np.asarray(curves,dtype=float);count=len(data)//block_frames
    if block_frames<1 or count<2:raise ValueError('At least two complete blocks required')
    used=count*block_frames
    means=data[:used].reshape((count,block_frames)+data.shape[1:]).mean(axis=1)
    se=means.std(axis=0,ddof=1)/np.sqrt(count)
    return {'blocks':count,'block_frames':block_frames,'frames_used':used,
            'standard_error':se,'confidence95_halfwidth':float(student_t.ppf(.975,count-1))*se}


def nullable(values):
    array=np.asarray(values)
    if array.ndim==0:return float(array) if np.isfinite(array) else None
    return [nullable(value) for value in array]


def analyze_water_frames(frames,steps,protocol):
    """Analyze exact production sampling grid; equilibration never enters RDF."""
    steps=np.asarray(steps,dtype=int)
    if len(frames)!=len(steps) or len(set(steps.tolist()))!=len(steps) or np.any(np.diff(steps)<=0):
        raise ValueError('Unique increasing frame/step identities required')
    md=protocol['md'];nvt=md['nvt'];equil=nvt['equilibration_steps'];end=equil+nvt['production_steps'];stride=nvt['sampling_stride_steps']
    expected=np.arange(equil+stride,end+1,stride)
    selected=np.flatnonzero((steps>equil)&(steps<=end))
    if not np.array_equal(steps[selected],expected):raise ValueError('Missing/incorrect production samples or equilibration boundary')
    width=protocol['RDF']['bin_width_A'];maximum=protocol['RDF']['maximum_radius_A']
    bins=int(round(maximum/width))
    if bins<1 or not np.isclose(bins*width,maximum):raise ValueError('RDF radius must contain complete bins')
    edges=np.linspace(0,maximum,bins+1);curves=[];coordination=[]
    for index in selected:
        values,coord=rdf_snapshot(frames[index],edges);curves.append(values);coordination.append(coord)
    curves=np.asarray(curves);block_frames=nvt['production_block_steps']//stride
    if nvt['production_block_steps']%stride or len(curves)%block_frames:
        raise ValueError('Exact complete primary production blocks required')
    primary=block_summary(curves,block_frames)
    ess,tau=effective_sample_size(curves);coord_ess,coord_tau=effective_sample_size(coordination)
    mean=curves.mean(axis=0);halves=np.array_split(curves,2)
    difference=np.abs(halves[0].mean(axis=0)-halves[1].mean(axis=0))
    sensitivity=[]
    for block in sorted(set([max(1,block_frames//2),block_frames,2*block_frames])):
        if len(curves)//block>=2:
            summary=block_summary(curves,block)
            sensitivity.append({'block_frames':block,'blocks':summary['blocks'],'frames_used':summary['frames_used'],
                                'standard_error':nullable(summary['standard_error'])})
    result={'status':'EXPLORATORY_PROPERTY_ONLY','application_validated':False,
        'analysis_source_sha256':sha256(__file__),
        'production_frames':len(curves),'discarded_equilibration_frames':int(sum(steps<=equil)),
        'equilibration_steps':equil,'production_steps':nvt['production_steps'],'sampling_stride_steps':stride,
        'timestep_fs':md['timestep_fs'],'production_duration_ps':nvt['production_steps']*md['timestep_fs']/1000,
        'r_A':((edges[:-1]+edges[1:])/2).tolist(),'bin_edges_A':edges.tolist(),
        'normalization':'Finite-N unique same-species/cross-species pair count times exact periodic shell volume / cell volume; intra O-H/H-H included; self excluded',
        'primary_blocks':primary['blocks'],'block_frames':block_frames,
        'block_duration_ps':block_frames*stride*md['timestep_fs']/1000,
        'uncertainty_interpretation':'Empirical Student-t block interval; stationarity/block independence not presumed. Constant bins have undefined ESS, not infinite precision.',
        'OO_coordination_below_3p3A':{'mean':float(np.mean(coordination)),
            'effective_samples':nullable(coord_ess[0]),'integrated_autocorrelation_samples':nullable(coord_tau[0])},
        'block_sensitivity':sensitivity,
        'convergence':'NOT_CERTIFIED: inspect block sensitivity, half differences and autocorrelation; finite protocol does not establish equilibration/convergence',
        'independent_reference':protocol['RDF'].get('independent_matching_reference'),
        'pairs':{}}
    for index,(name,_,_) in enumerate(PAIRS):
        result['pairs'][name]={'g':mean[index].tolist(),'block_standard_error':nullable(primary['standard_error'][index]),
            'confidence95_halfwidth':nullable(primary['confidence95_halfwidth'][index]),
            'effective_samples':nullable(ess[index]),'integrated_autocorrelation_samples':nullable(tau[index]),
            'absolute_half_mean_difference':difference[index].tolist()}
    return result
