"""Numerical regression for vein imaging and a synthetic dual-channel iPPG reference."""
import json
from pathlib import Path
import numpy as np

DATA=Path(__file__).with_name('data')/'vein.json'


def require(condition,message):
    if not condition:
        raise ValueError(message)


def close(actual,expected):
    require(np.isfinite(actual) and np.isfinite(expected) and
            np.isclose(actual,expected,rtol=1e-7,atol=1e-10),'numeric drift')


def vein(data):
    u,c,d=data['uniformity'],data['contrast'],data['dpf']
    for stage in ('before','after'):
        close(u['uniformity_'+stage],1-u['cv_'+stage])
        require(0<u['uniformity_'+stage]<=1,'invalid uniformity')
    gain=100*(u['uniformity_after']/u['uniformity_before']-1)
    close(gain,u['uniformity_improvement_pct'])
    w=np.array(c['wavelengths_nm'])
    require(np.array_equal(w,np.arange(600,961,40)),'wavelength grid')
    require(c['depths_mm']==[1,3,5],'depth grid')
    cvs=[]
    for depth in ('1mm','3mm','5mm'):
        key='contrast_'+depth
        values=np.array(c[key])
        require(values.shape==w.shape and np.all((values>0)&(values<1)),'invalid curve')
        close(w[values.argmax()],c['best_wavelength_'+depth])
        close(values.max(),c['best_'+key])
        sweep=np.array([d[f'dpf_{level:.1f}'][key] for level in (3.5,4,4.5,5,5.5)])
        require(np.all(np.diff(sweep)>0) and np.all((sweep>0)&(sweep<1)),'DPF order')
        close(sweep[2],values[w==840].item())
        cv=sweep.std(ddof=1)/sweep.mean()
        close(cv,d['cv_'+depth])
        cvs.append(float(cv))
    return dict(uniformity_gain_pct=round(gain,4),max_dpf_cv=round(max(cvs),6))


def ratio(red,infrared):
    """AC is centered RMS over the same window on both channels."""
    red,infrared=np.asarray(red,dtype=float),np.asarray(infrared,dtype=float)
    require(red.shape==infrared.shape and red.ndim==1 and red.size>=8,'unaligned windows')
    def modulation(x):
        require(np.isfinite(x).all() and np.min(x)>0,'invalid intensity')
        m=x.std()/x.mean()
        require(m>1e-8,'missing pulsation')
        return m
    return float(modulation(red)/modulation(infrared))


def synthetic():
    wave=np.sin(2*np.pi*np.arange(400)/40)
    return 120*(1+.012*wave),90*(1+.02*wave)


def audit():
    result=vein(json.loads(DATA.read_text()))
    red,ir=synthetic()
    close(ratio(red,ir),.6)
    rng=np.random.default_rng(42)
    errors=[]
    for a,b in rng.uniform(.1,4,(256,2)):
        errors.append(abs(ratio(a*red,b*ir)-.6))
    require(max(errors)<1e-10,'channel gain sensitivity')
    return dict(result,synthetic_R=round(ratio(red,ir),6),gain_trials=len(errors))


if __name__=='__main__':
    print(json.dumps(audit(),indent=2))
