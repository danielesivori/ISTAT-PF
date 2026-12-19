"""
locality_prior.py -- locality prior of every census section of a province.

A census locality (ISTAT "localita": inhabited centre, inhabited nucleus,
productive area or scattered houses) is identified by the municipality code
PROCOM and the 5-digit locality code CODLOC, whose first digit is the locality
type. The prior of a locality is the trivariate co-occurrence of its sections,

    P_l  proportional to  sum over the sections s of l of  m_s (x) e_s (x) f_s / N_s**2

with m_s (3 materials), e_s (9 epochs) and f_s (4 floor classes) the census
margins of section s and N_s its number of buildings. Inside a section the three
variables are taken as independent, so the association carried by the prior
comes from how the margins vary across the sections of the locality.

Every section receives the prior of its locality. A locality whose sections are
all empty takes the prior of the localities of the same type in its
municipality (or, if those are empty too, of the province): the prior of an
empty section does not change the result, but it must be a distribution.

Census column layout (the 16 columns E5..E20):
    [0:3]   materials:   load-bearing masonry, reinforced concrete, other
    [3:12]  epochs:      <1919, 1919-45, 1946-60, 1961-70, 1971-80, 1981-90,
                         1991-2000, 2001-05, >2005
    [12:16] floors:      1, 2, 3, 4+
"""

import numpy as np
import pandas as pd

E_COLS = [f"E{i}" for i in range(5, 21)]
CODLOC_COL = "CODLOC"
PROCOM_COL = "PROCOM"

# Locality type = first digit of the 5-digit CODLOC.
LOCALITY_TYPES = {
    1: "inhabited centre",
    2: "inhabited nucleus",
    3: "productive area",
    4: "scattered houses",
}

SLICE_MAT = (0, 3)
SLICE_EP = (3, 12)
SLICE_FL = (12, 16)


def locality_type(codloc):
    """Locality type (1..4) from CODLOC, as an Int64 Series (NaN if missing)."""
    cod = pd.to_numeric(pd.Series(codloc).reset_index(drop=True), errors="coerce")
    return (cod // 10000).astype("Int64")


def trivariate_cooccurrence(census_data, sections_idx):
    """Sum over the selected sections of outer(m_mat, m_ep, m_fl) / N**2, shape (3, 9, 4).

    census_data : 16-column E5..E20 numeric frame; sections_idx : positional indices.
    """
    sub = census_data.iloc[np.asarray(sections_idx, dtype=int)]
    m_mat = sub.iloc[:, SLICE_MAT[0]:SLICE_MAT[1]].values.astype(float)
    m_ep = sub.iloc[:, SLICE_EP[0]:SLICE_EP[1]].values.astype(float)
    m_fl = sub.iloc[:, SLICE_FL[0]:SLICE_FL[1]].values.astype(float)
    N = m_mat.sum(axis=1)
    weight = np.divide(1.0, N ** 2, out=np.zeros_like(N), where=N > 0)
    return np.einsum('i,ia,ib,ic->abc', weight, m_mat, m_ep, m_fl)


def _normalised(seed):
    total = float(np.sum(seed))
    return seed / total if total > 0 else np.asarray(seed, dtype=float)


def _own_or_parent(direct, parent, n_nonempty):
    """The group's own prior; the parent's if the group has no building."""
    if parent is None:
        return _normalised(direct)
    if n_nonempty <= 0:
        return _normalised(parent)
    return _normalised(direct)


def locality_priors(province_df):
    """Normalised (3, 9, 4) priors of the census localities of ONE province.

    province_df : section rows of the province with CODLOC, PROCOM and E5..E20.

    Returns a dict keyed by
        ('locality', procom, codloc)       census locality
        ('municipality', procom, type)     localities of one type in a municipality
        ('province', type)                 localities of one type in the province
        ('province', 'all')                the province
    The last three are used only for empty localities and for sections without
    a valid locality code.
    """
    df = province_df.reset_index(drop=True)
    tipo = locality_type(df[CODLOC_COL]).to_numpy(dtype=float, na_value=np.nan)
    codloc = pd.to_numeric(df[CODLOC_COL], errors='coerce').to_numpy(dtype=float)
    procom = pd.to_numeric(df[PROCOM_COL], errors='coerce').to_numpy()
    census_num = df[E_COLS].apply(pd.to_numeric, errors='coerce').fillna(0)
    nonempty = census_num.iloc[:, 0:3].to_numpy().sum(axis=1) > 0

    def direct(mask):
        return _normalised(trivariate_cooccurrence(census_num, np.flatnonzero(mask)))

    priors = {}
    valid = np.isfinite(tipo)
    priors[('province', 'all')] = direct(valid)
    for tl in LOCALITY_TYPES:
        mask = tipo == tl
        if mask.any():
            priors[('province', tl)] = direct(mask)

    for pc in np.unique(procom):
        in_mun = procom == pc
        for tl in LOCALITY_TYPES:
            group = in_mun & (tipo == tl)
            if not group.any():
                continue
            mun_prior = _own_or_parent(direct(group), priors.get(('province', tl)),
                                       int((group & nonempty).sum()))
            priors[('municipality', int(pc), tl)] = mun_prior
            for cl in np.unique(codloc[group]):
                loc = group & (codloc == cl)
                priors[('locality', int(pc), int(cl))] = _own_or_parent(
                    direct(loc), mun_prior, int((loc & nonempty).sum()))
    return priors


def priors_for_sections(province_df):
    """(N, 3, 9, 4) prior of each section of province_df: the prior of its locality."""
    priors = locality_priors(province_df)
    df = province_df.reset_index(drop=True)
    procom = df[PROCOM_COL].values
    tipo = locality_type(df[CODLOC_COL]).reset_index(drop=True)
    codloc = pd.to_numeric(df[CODLOC_COL], errors='coerce').to_numpy()

    out = np.empty((len(df), 3, 9, 4), dtype=float)
    counts = {'locality': 0, 'municipality': 0, 'province type': 0, 'province': 0, 'uniform': 0}
    for i in range(len(df)):
        pc = int(procom[i])
        tl = int(tipo.iloc[i]) if pd.notna(tipo.iloc[i]) else None
        prior = None
        if tl is not None and np.isfinite(codloc[i]):
            prior = priors.get(('locality', pc, int(codloc[i])))
            if prior is not None:
                counts['locality'] += 1
        if prior is None and tl is not None:
            prior = priors.get(('municipality', pc, tl))
            if prior is not None:
                counts['municipality'] += 1
            else:
                prior = priors.get(('province', tl))
                if prior is not None:
                    counts['province type'] += 1
        if prior is None:
            prior = priors.get(('province', 'all'))
            if prior is not None:
                counts['province'] += 1
        if prior is None:
            prior = np.ones((3, 9, 4))
            counts['uniform'] += 1
        out[i] = prior
    n_loc = sum(1 for k in priors if k[0] == 'locality')
    print(f"   Locality priors: {n_loc} localities; sections by prior: "
          + ", ".join(f"{k} {v}" for k, v in counts.items() if v))
    return out
