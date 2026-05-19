import pandas as pd
from sklearn.preprocessing import StandardScaler
from ucimlrepo import fetch_ucirepo


def load_bank_marketing():
    """UCI Bank Marketing (id=222). Sensitive: age (young <=25 -> s=0, older >25 -> s=1).
    Target: term deposit subscription (yes=1, no=0).
    `duration` is dropped per the dataset authors' recommendation (it leaks the target).
    """
    ds = fetch_ucirepo(id=222)
    df = pd.concat([ds.data.features, ds.data.targets], axis=1).dropna()
    target_col = ds.data.targets.columns[0]

    df[target_col] = df[target_col].astype(str).str.strip()
    y = (df[target_col] == 'yes').astype(int).values

    s = (df['age'] > 25).astype(int).values

    drop_cols = [target_col, 'age']
    if 'duration' in df.columns:
        drop_cols.append('duration')
    feat_df = df.drop(columns=drop_cols)

    feat_df = pd.get_dummies(feat_df, drop_first=True)
    X = StandardScaler().fit_transform(feat_df.values.astype(float))
    return X, y, s
