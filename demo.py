import numpy as np
from risk import *
def run():
    rng=np.random.default_rng(42)
    r=rng.multivariate_normal([0,0],[[.0001,.00006],[.00006,.0003]],1000)
    loss=portfolio_losses(r,[.6,.4])
    return {"data":"synthetic correlated normal returns; seed 42","observations":len(r),
            "historical":historical_tail(loss,.99),"gaussian":gaussian_tail(loss,.99),
            "es_bootstrap":block_bootstrap_es(loss,.99,samples=500),
            "ewma_covariance":ewma_cov(r).tolist(),"max_drawdown":drawdown(-loss),
            "stress_pnl":stress([.6,.4],[[-.20,-.15],[-.10,.03]]).tolist()}

if __name__ == "__main__":
    import json
    print(json.dumps(run(),indent=2,allow_nan=False))
