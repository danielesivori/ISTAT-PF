"""
provincial_distribution.py -- the provincial material x epoch distribution imposed in the IPF.

Input: three CSV files in one folder, one per material (MATERIAL_FILES), with
the number of residential buildings of each province by epoch of construction,
one row per province:

    province,before_1919,1919_1945,1946_1960,1961_1970,1971_1980,1981_1990,1991_2000,2001_2005,after_2005,total

Province names are matched to those of the census files ignoring case, accents
and spacing. The separator can be a comma or a semicolon. The total column is
optional: when given, a single missing (empty or non-numeric) value of a row is
recovered from it.
"""

import os
import re
import unicodedata

import numpy as np
import pandas as pd

MATERIAL_FILES = (
    'me_masonry.csv',  # load-bearing masonry
    'me_rc.csv',       # reinforced concrete
    'me_other.csv',    # other materials
)
EPOCH_COLUMNS = ('before_1919', '1919_1945', '1946_1960', '1961_1970', '1971_1980',
                 '1981_1990', '1991_2000', '2001_2005', 'after_2005')


def distribution_paths(folder):
    """Paths of the three material files in folder."""
    return [os.path.join(folder, name) for name in MATERIAL_FILES]


def norm_name(value):
    """Accent-, case- and spacing-insensitive territorial key."""
    text = unicodedata.normalize('NFKD', str(value).strip().upper())
    text = ''.join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r'\s*/\s*', '/', text)
    return re.sub(r'\s+', ' ', text)


def _read_csv(path):
    for encoding in ('utf-8-sig', 'latin1'):
        try:
            with open(path, encoding=encoding) as stream:
                header = stream.readline()
            sep = ';' if header.count(';') > header.count(',') else ','
            frame = pd.read_csv(path, sep=sep, encoding=encoding, dtype=str)
            break
        except UnicodeDecodeError:
            continue
    frame.columns = [str(c).strip().lower() for c in frame.columns]
    missing = [c for c in ('province',) + EPOCH_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {', '.join(missing)}")
    return frame


def read_distribution(folder, province_name):
    """(3, 9) building counts of one province: rows masonry, rc, other (the three
    files of MATERIAL_FILES); columns EPOCH_COLUMNS."""
    key = norm_name(province_name)
    table = np.zeros((len(MATERIAL_FILES), len(EPOCH_COLUMNS)))
    for i, path in enumerate(distribution_paths(folder)):
        frame = _read_csv(path)
        found = frame[(frame['province'].map(norm_name) == key).to_numpy()]
        if len(found) != 1:
            raise KeyError(f"{path}: expected one row for province {province_name!r}, "
                           f"found {len(found)}.")
        row = found.iloc[0]
        values = pd.to_numeric(row[list(EPOCH_COLUMNS)], errors='coerce').to_numpy(float)
        missing = ~np.isfinite(values)
        if missing.sum() == 1 and 'total' in row.index:
            total = pd.to_numeric(pd.Series([row['total']]), errors='coerce').iloc[0]
            if np.isfinite(total):
                values[missing] = max(0.0, float(total) - float(np.nansum(values)))
        if not np.isfinite(values).all():
            raise ValueError(f"{path}: missing values for province {province_name!r}.")
        table[i] = values
    return table


def project_joint_to_margins(raw_joint, row_totals, col_totals,
                             max_iter=5000, tol=1e-10, support_floor=1e-4,
                             accepted_error=1e-5):
    """Rescale a 2D table to the given row and column totals (iterative proportional fitting)."""
    raw = np.asarray(raw_joint, dtype=float)
    rows = np.asarray(row_totals, dtype=float)
    cols = np.asarray(col_totals, dtype=float)
    if raw.shape != (len(rows), len(cols)):
        raise ValueError("raw_joint shape is incompatible with the margins")
    if np.any(rows < 0) or np.any(cols < 0):
        raise ValueError("Margins must be non-negative")

    total = float(rows.sum())
    if total <= 0:
        return np.zeros_like(raw)
    if not np.isclose(total, cols.sum(), rtol=1e-8, atol=1e-8):
        raise ValueError("Row and column margins must have the same total")

    row_p = rows / total
    col_p = cols / total
    support = (row_p[:, None] > 0) & (col_p[None, :] > 0)
    table = np.where(support, np.maximum(raw, 0.0), 0.0)
    table[support] += float(support_floor)
    if table.sum() <= 0:
        table = np.outer(row_p, col_p)
    else:
        table /= table.sum()

    for _ in range(max_iter):
        row_now = table.sum(axis=1)
        row_factor = np.divide(row_p, row_now, out=np.ones_like(row_p),
                               where=row_now > 0)
        table *= row_factor[:, None]
        col_now = table.sum(axis=0)
        col_factor = np.divide(col_p, col_now, out=np.ones_like(col_p),
                               where=col_now > 0)
        table *= col_factor[None, :]
        error = max(np.abs(table.sum(axis=1) - row_p).max(),
                    np.abs(table.sum(axis=0) - col_p).max())
        if error < tol:
            break
    if error > max(tol, accepted_error):
        raise RuntimeError(
            "Rescaling did not converge: "
            f"maximum marginal error={error:.3e}"
        )
    return table * total


def provincial_constraint(province_name, census_data, folder):
    """
    The provincial distribution as the IPF constraint of one province.

    Parameters
    ----------
    province_name : str
    census_data : 16-column E5..E20 numeric frame of ALL the sections of the province
    folder : folder of the three provincial files (see the module docstring)

    Returns
    -------
    [(mask, target)]: mask selects all the sections; target is the (3, 9)
    distribution rescaled to the material and epoch totals of the census
    sections of the province, so that the constraint and the section margins
    are compatible.
    """
    table = np.maximum(read_distribution(folder, province_name), 0.0)
    values = np.asarray(census_data, dtype=float)
    mat, ep = values[:, 0:3], values[:, 3:12]
    mask = np.ones(len(values), dtype=bool)
    target = project_joint_to_margins(
        table, mat[mask].sum(axis=0), ep[mask].sum(axis=0), support_floor=1e-8)
    gap = 0.5 * np.abs(table / table.sum() - target / target.sum()).sum()
    print(f"   Provincial material x epoch distribution: {province_name} "
          f"({int(mask.sum())} sections, total variation from the census margins {gap:.4f})")
    return [(mask, target)]
