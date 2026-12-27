"""Loss is positive; returns are decimal, periods are trading days."""
import numpy as np
from scipy.stats import norm, binom

def _vector(a):
    a=np.asarray(a,dtype=float)
    if a.ndim!=1 or not len(a) or not np.isfinite(a).all():
        raise ValueError("expected nonempty finite vector")
    return a

def historical_tail(losses, confidence=.95):
    """Empirical inverse-CDF VaR and fractional upper-tail expected shortfall."""
    x=np.sort(_vector(losses))
    if not 0<confidence<1: raise ValueError("confidence must be in (0,1)")
    n=len(x); mass=(1-confidence)*n
    k=int(np.floor(mass)); frac=mass-k
    es=(x[n-k:].sum()+(frac*x[n-k-1] if frac>1e-12 else 0))/mass
    return {"var":float(x[int(np.ceil(confidence*n))-1]),"es":float(es)}

def gaussian_tail(losses,confidence=.95):
    x=_vector(losses)
    if len(x)<2 or not 0<confidence<1: raise ValueError("invalid sample/confidence")
    m,s=x.mean(),x.std(ddof=1); z=norm.ppf(confidence)
    return {"var":float(m+s*z),"es":float(m+s*norm.pdf(z)/(1-confidence))}

def ewma_cov(returns, decay=.94):
    """Zero conditional mean, initialize with first outer product, recurse."""
    r=np.asarray(returns,dtype=float)
    if r.ndim!=2 or len(r)<2 or not np.isfinite(r).all() or not 0<decay<1:
        raise ValueError("invalid returns or decay")
    cov=np.outer(r[0],r[0])
    for row in r[1:]: cov=decay*cov+(1-decay)*np.outer(row,row)
    return cov

def portfolio_losses(returns,weights):
    r=np.asarray(returns,dtype=float); w=_vector(weights)
    if r.ndim!=2 or r.shape[1]!=len(w) or not np.isfinite(r).all():
        raise ValueError("incompatible returns and weights")
    return -(r@w)

def drawdown(returns):
    r=_vector(returns)
    if (r<=-1).any(): raise ValueError("returns must exceed -100%")
    wealth=np.r_[1.,np.cumprod(1+r)]
    return float((wealth/np.maximum.accumulate(wealth)-1).min())

def stress(weights, scenarios):
    """Linear portfolio P&L under explicit asset return shocks."""
    return -portfolio_losses(scenarios,weights)

def block_bootstrap_es(losses,confidence=.95,block=10,samples=1000,seed=42):
    """Circular moving-block bootstrap of same-length loss series."""
    x=_vector(losses); n=len(x)
    if not 1<=block<=n or samples<2: raise ValueError("invalid block or samples")
    rng=np.random.default_rng(seed); estimates=[]
    for _ in range(samples):
        starts=rng.integers(n,size=int(np.ceil(n/block)))
        ix=(starts[:,None]+np.arange(block))%n
        estimates.append(historical_tail(x[ix.ravel()[:n]],confidence)["es"])
    return {"lower":float(np.quantile(estimates,.025)),"upper":float(np.quantile(estimates,.975))}

def exception_test(losses,forecast,confidence=.99):
    """Exact two-sided binomial test, assumes independent forecast breaches."""
    x=_vector(losses); v=_vector(forecast)
    if len(x)!=len(v) or not 0<confidence<1: raise ValueError("invalid forecasts")
    from scipy.stats import binomtest
    k=int((x>v).sum())
    return {"exceptions":k,"observations":len(x),"pvalue":float(binomtest(k,len(x),1-confidence).pvalue)}
