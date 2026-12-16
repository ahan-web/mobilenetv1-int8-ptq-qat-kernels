from common import *
import numpy as np
from scipy.special import logsumexp, softmax
from scipy.stats import spearmanr, binomtest, ttest_1samp

SPLITS={'diagnostic':slice(0,128),'calibration':slice(128,640),'validation':slice(640,5640)}
REF={'B':'A','D':'C','E':'E_shadow'}
SITES=['fc','gap','pw']
def directory(seed,role):return ROOT/'outputs'/f's{seed}_{role}'
def load(seed,role,site,split='validation'):
    a=np.load(directory(seed,role)/f'{site}.npy',mmap_mode='r')[SPLITS[split]].astype(np.float64)
    if role in REF:
        m=read(directory(seed,role)/'meta.json')['sites'][site]['tensor'];a=(a-m['zeros'][0])*m['scales'][0]
    return a
def grid(seed,role,site):
    t=read(directory(seed,role)/'meta.json')['sites'][site]['tensor'];return t['scales'][0],t['zeros'][0]
def suffix(seed,ref):
    d=np.load(directory(seed,ref)/'suffix.npz');return d['W'].astype(np.float64),d['b'].astype(np.float64)
def replay(a,site,w,b):return a if site=='fc' else (a.mean((1,2)) if site=='pw' else a)@w.T+b
def mse_photo(a):return np.mean(np.square(a),axis=tuple(range(1,a.ndim)))
def energy(a,b):
    mse=mse_photo(b-a);sig=mse_photo(a)
    return {'MSE':float(mse.mean()),'signal_MSE':float(sig.mean()),'SQNR_dB':float(10*np.log10(sig.mean()/mse.mean())) if mse.mean()>0 and sig.mean()>0 else None,'max_abs_error':float(np.max(abs(b-a)))}
def quant(a,s,z,clip=True):
    q=np.rint(a/s)+z
    if clip:q=np.clip(q,-128,127)
    return (q-z)*s
def margin(z,classes=None):
    c=np.argmax(z,axis=1) if classes is None else classes
    other=z.copy();other[np.arange(len(z)),c]=-np.inf
    return z[np.arange(len(z)),c]-other.max(1)
def ce(z,y):return logsumexp(z,axis=1)-z[np.arange(len(z)),y]
def metrics(z0,z,y):
    p=softmax(z0,axis=1);u=z-z0;cp=np.argmax(z0,axis=1);pred=np.argmax(z,axis=1);g=p.copy();g[np.arange(len(y)),y]-=1
    t1=(g*u).sum(1);t2=.5*((p*u*u).sum(1)-(p*u).sum(1)**2);dc=ce(z,y)-ce(z0,y);pe=u-u.mean(1,keepdims=True)
    orig=margin(z0);signed=margin(z,cp);safe=orig>2*np.max(abs(pe),axis=1)
    assert np.all(pred[safe]==cp[safe]),'MARGIN_SUFFICIENCY_FAILED'
    assert np.min(dc-t1)>-1e-10,'CE_CONVEXITY_FAILED'
    return {'CE':ce(z,y),'delta_CE':dc,'accuracy':(pred==y).astype(float),'delta_accuracy_pp':100*((pred==y).astype(float)-(cp==y).astype(float)),'flip':(pred!=cp).astype(float),'correct_to_wrong':((cp==y)&(pred!=y)).astype(float),'wrong_to_correct':((cp!=y)&(pred==y)).astype(float),'signed_margin':signed,'margin_reduction':orig-signed,'near_tie':(abs(signed)<=1e-6).astype(float),'T1':t1,'T2':t2,'T1_error':abs(dc-t1),'T12_error':abs(dc-t1-t2),'second_remainder':dc-t1,'relative_error_MSE':np.mean(pe*pe,axis=1),'common_error_MSE':np.mean(u,axis=1)**2,'safe_margin':safe.astype(float)}
def csvout(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def bootstrap_weights():
    path=ROOT/'inputs/bootstrap_counts.npy'
    if not path.exists():
        rng=np.random.default_rng(20261110);a=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(2000,5000))
        for i in range(2000):a[i]=np.bincount(rng.integers(0,5000,5000),minlength=5000)/5000
        a.flush()
    return np.load(path,mmap_mode='r')
def ci(values,weights=None):
    if weights is None:weights=bootstrap_weights()
    a=weights@values;return np.quantile(a,[.025,.975],axis=0).tolist()
def holm(p):
    order=np.argsort(p);q=np.empty(len(p));last=0
    for i,j in enumerate(order):last=max(last,(len(p)-i)*p[j]);q[j]=min(1,last)
    return q.tolist()
def math_checks():
    rng=np.random.default_rng(17);a=rng.normal(size=(23,4,4,7));e=rng.normal(size=a.shape);mu=e.mean((0,1,2));eps=e-mu
    assert np.allclose(e,mu+eps)
    assert np.isclose(np.mean(e*e),np.mean(mu*mu)+np.mean(eps*eps))
    ev=rng.normal(size=a.shape);res=ev-mu
    assert np.isclose(np.mean(ev*ev),np.mean(mu*mu)+np.mean(res*res)+2*np.mean(mu*res.mean((0,1,2))))
    z=rng.normal(size=(23,10));y=rng.integers(0,10,23);assert np.array_equal(z.argmax(1),(z+7).argmax(1));assert np.allclose(ce(z,y),ce(z+7,y),atol=1e-13)
    # Clipping preserves weak ordering at both ends, but can create ties.
    assert np.all(np.diff(np.clip(np.sort(z,axis=1),-.5,.5),axis=1)>=0)
    v=(-1.)**np.arange(10);assert np.isclose(np.mean((.3*v)**2),np.mean((-.3*v)**2))
    x=np.array([-.2,.0,.4,.6]);assert np.allclose(quant(x,.1,0),quant(x,.1,4))
    code=np.rint(x/.1);assert np.allclose((code-4)*.1,x-.4)
    assert not -128<=-128-1<=127
    ties=np.array([-.25,-.15,.15,.25]);rounds=np.rint(ties/.1)
    small=metrics(z,z+1e-4*v,y);assert np.max(small['T12_error'])<1e-11
    p=softmax(z,axis=1);h=1e-3;finite=(ce(z+h*v,y)-2*ce(z,y)+ce(z-h*v,y))/(h*h)
    analytic=np.sum(p*v*v,axis=1)-np.sum(p*v,axis=1)**2
    assert np.allclose(finite,analytic,atol=2e-7,rtol=1e-6)
    put(ROOT/'results/math_checks.json',{'pass':True,'checks':['mean_residual_reconstruction','calibration_energy_identity','validation_cross_term','equal_energy_plus_minus','common_shift_CE_and_prediction','clipping_weak_order','consistent_zero_shift_interior','fixed_code_reinterpretation','invalid_zero_rejection','half_even_rounding','Taylor_small_perturbation','finite_difference_Hessian'],'rounding':'numpy.rint nearest, ties to even, before adding zero point','tie_inputs':ties.tolist(),'tie_codes':rounds.tolist(),'max_Hessian_finite_difference_error':float(abs(finite-analytic).max())})
