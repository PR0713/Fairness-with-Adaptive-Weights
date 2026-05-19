import pandas as pd
from sklearn.preprocessing import StandardScaler

COMPAS_URL = (
    'https://raw.githubusercontent.com/propublica/'
    'compas-analysis/master/compas-scores-two-years.csv'
)


def load_compas():
    """ProPublica COMPAS recidivism dataset (Zafar et al. 2017 protocol).
    Sensitive: race (Caucasian=1, African-American=0). Target: two-year recidivism (1=yes).
    """
    df = pd.read_csv(COMPAS_URL)

    df = df[(
        (df['days_b_screening_arrest'] <= 30) &
        (df['days_b_screening_arrest'] >= -30) &
        (df['is_recid'] != -1) &
        (df['c_charge_degree'] != 'O') &
        (df['score_text'] != 'N/A')
    )].copy()

    df = df[df['race'].isin(['Caucasian', 'African-American'])].copy()

    y = df['two_year_recid'].astype(int).values
    s = (df['race'] == 'Caucasian').astype(int).values

    feature_cols = ['age', 'priors_count', 'juv_fel_count', 'juv_misd_count',
                    'juv_other_count', 'c_charge_degree', 'sex']
    feat_df = df[feature_cols].copy()
    feat_df = pd.get_dummies(feat_df, drop_first=True)
    X = StandardScaler().fit_transform(feat_df.values.astype(float))
    return X, y, s
