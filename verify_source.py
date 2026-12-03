"""Compare the grouped data to a user-downloaded original bank.csv or UCI ZIP."""
import argparse, io, zipfile
from pathlib import Path
import pandas as pd

def read_csv(path):
    if path.suffix.lower() != '.zip': return pd.read_csv(path,sep=';')
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if Path(name).name=='bank.csv': return pd.read_csv(io.BytesIO(z.read(name)),sep=';')
        for name in z.namelist():
            if Path(name).name=='bank.zip':
                with zipfile.ZipFile(io.BytesIO(z.read(name))) as inner:
                    for f in inner.namelist():
                        if Path(f).name=='bank.csv': return pd.read_csv(io.BytesIO(inner.read(f)),sep=';')
    raise ValueError('bank.csv not found')

def groups(df):
    assert len(df)==4521 and df.y.isin(['yes','no']).all()
    d=pd.DataFrame({'age_band':pd.cut(df.age,[-float('inf'),30,50,float('inf')],labels=['<=30','31-50','>50']).astype(str),'balance_band':pd.cut(df.balance,[-float('inf'),0,1000,float('inf')],right=False,labels=['negative','0-999','1000+']).astype(str),'housing':df.housing,'poutcome':df.poutcome,'duration_band':pd.cut(df.duration,[-float('inf'),120,300,600,float('inf')],right=False,labels=['<120','120-299','300-599','600+']).astype(str),'y':df.y.eq('yes').astype(int)})
    return d.value_counts().rename('count').reset_index()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);args=p.parse_args()
    expected=pd.read_csv(Path(__file__).with_name('grouped_bank_data.csv'))
    actual=groups(read_csv(args.source));cols=list(expected.columns)
    pd.testing.assert_frame_equal(actual[cols].sort_values(cols[:-1]).reset_index(drop=True),expected.sort_values(cols[:-1]).reset_index(drop=True))
    print('PASS: all 321 grouped feature–target frequencies match (4,521 rows).')
