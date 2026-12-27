"""Local input only; no missing-value filling or network access."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("csv",type=Path)
    args=parser.parse_args()
    data=args.csv.read_bytes()
    df=pd.read_csv(args.csv,parse_dates=["date"]).set_index("date")
    if len(df)<2 or not df.index.is_unique or not df.index.is_monotonic_increasing or df.index.isna().any():
        raise ValueError("unique chronological dates required")
    df=df.astype(float)
    if not df.shape[1] or not np.isfinite(df).all().all():
        raise ValueError("complete finite numeric data required")
    from risk import portfolio_losses,historical_tail,gaussian_tail,ewma_cov,drawdown
    w=np.ones(df.shape[1])/df.shape[1]
    loss=portfolio_losses(df.to_numpy(),w)
    out={"historical":historical_tail(loss),"gaussian":gaussian_tail(loss),"covariance":ewma_cov(df.to_numpy()).tolist(),"drawdown":drawdown(-loss)}
    print(json.dumps({"source":"user-supplied CSV; provenance and license not independently verified","sha256":hashlib.sha256(data).hexdigest(),"rows":len(df),"start":str(df.index[0]),"end":str(df.index[-1]),"result":out},indent=2,allow_nan=False))
if __name__=="__main__":
    main()
