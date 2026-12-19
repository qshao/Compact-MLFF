"""PBC pair RDFs, including intramolecular pairs, with block diagnostic errors."""
import numpy as np


def radial_distribution(frames,bins=100,rmax=None,blocks=4):
    if not frames: raise ValueError('No RDF frames')
    limits=[]
    for a in frames:
        if not a.pbc.all(): raise ValueError('Fully periodic RDF required')
        # Reciprocal plane heights constrain the inscribed spherical radius.
        limits.append(.5/np.linalg.norm(np.linalg.inv(a.cell.array),axis=0).max())
    limit=min(limits)
    rmax=limit if rmax is None else rmax
    if rmax>limit+1e-10 or rmax<=0: raise ValueError('RDF radius exceeds box geometry limit')
    edges=np.linspace(0,rmax,bins+1); shell=4*np.pi/3*np.diff(edges**3)
    curves={name:[] for name in ['OO','OH','HH']}
    for atoms in frames:
        d=atoms.get_all_distances(mic=True); z=atoms.numbers
        i,j=np.triu_indices(len(atoms),1)
        for name,a,b in [('OO',8,8),('OH',8,1),('HH',1,1)]:
            mask=((z[i]==a)&(z[j]==b))|((z[i]==b)&(z[j]==a))
            na=sum(z==a); nb=sum(z==b)
            pairs=na*(na-1)/2 if a==b else na*nb
            if pairs==0: raise ValueError('No selected RDF pairs')
            count=np.histogram(d[i[mask],j[mask]],edges)[0]
            curves[name].append(count/(pairs*shell/atoms.get_volume()))
    result={'r_A':((edges[:-1]+edges[1:])/2).tolist(),'rmax_A':rmax,
            'frames':len(frames),'normalization':'unordered unique same-species; all cross-species pairs',
            'interpretation':'Diagnostic only; block error is not a converged physical uncertainty estimate'}
    for name,rows in curves.items():
        rows=np.asarray(rows); pieces=np.array_split(rows,min(blocks,len(rows)))
        means=np.array([part.mean(axis=0) for part in pieces])
        result[name]={'g':rows.mean(axis=0).tolist(),
                      'block_standard_error':(means.std(axis=0,ddof=1)/np.sqrt(len(means))).tolist() if len(means)>1 else None,
                      'blocks':len(means)}
    return result
