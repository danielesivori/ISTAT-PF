"""
ipf.py -- ISTAT-PF: building counts by material, epoch and floors in every
census section of a province, from the 2011 ISTAT census.

    python ipf.py --province "Genova"
    python ipf.py --province "Genova" --municipality "Genova"

Steps (see README.md):
  1. locality prior of each section            locality_prior.py
  2. floor-material association                 floor_profile.py
     from the floor profiles of the material x epoch classes
  3. IPF: section margins + provincial material x epoch distribution
  4. integer output: controlled rounding per section, then swaps inside the
     sections so that the provincial distribution is met exactly

Without the provincial distribution (the three files of data/provincial/) only the
census section data are used: the floor profiles take the material x epoch
composition of each section from its locality prior, the IPF fits the section
margins only and no swap follows the rounding.

The whole province is always fitted, because the floor profiles are common to
the province and the provincial distribution couples its sections; with
--municipality the sections of that municipality are extracted afterwards.
"""

import argparse
import os
import re
import time
import zipfile

import numpy as np
import pandas as pd

from floor_profile import floor_material_prior, replace_floor_material
from provincial_distribution import distribution_paths, provincial_constraint
from locality_prior import E_COLS, priors_for_sections

# Default locations (see README.md).
DATA_DIR = 'data'
CENSUS_DIR = os.path.join(DATA_DIR, 'census')            # R01..R20_indicatori_2011_sezioni.csv
CENSUS_ZIP = os.path.join(DATA_DIR, 'dati-cpa_2011.zip')  # extracted into CENSUS_DIR if needed
DISTRIBUTION_DIR = os.path.join(DATA_DIR, 'provincial')  # optional: me_masonry.csv, me_rc.csv, me_other.csv
OUTPUT_DIR = os.path.join(DATA_DIR, 'output')

# Convergence of the IPF, in buildings.
MAX_CYCLES = 1000    # cap on IPF cycles
SECTION_TOL = 0.05   # max error on any margin cell of any section
TABLE_TOL = 1.0      # max error on any cell of the provincial distribution

MATERIALS = ["Masonry", "RC", "Other"]
EPOCHS = ["<1919", "1919-45", "1946-60", "1961-70", "1971-80",
          "1981-90", "1991-00", "2001-05", ">2005"]
FLOORS = ["1", "2", "3", "4+"]

_REGION_FILE = re.compile(r"R(\d{2})_indicatori_2011_sezioni\.csv", re.IGNORECASE)


# ==========================================
# 1. CENSUS DATA
# ==========================================

def extract_census(census_dir, census_zip):
    """Extract the regional section files from the ISTAT archive if they are missing."""
    if os.path.isdir(census_dir) and any(_REGION_FILE.match(f) for f in os.listdir(census_dir)):
        return
    if not os.path.isfile(census_zip):
        raise FileNotFoundError(
            f"Census section files not found in {census_dir} and archive {census_zip} "
            f"not found. See README.md for how to obtain them from ISTAT.")
    print(f"Extracting the census section files from {census_zip}...")
    os.makedirs(census_dir, exist_ok=True)
    with zipfile.ZipFile(census_zip, 'r') as zf:
        for member in zf.namelist():
            name = os.path.basename(member)
            if _REGION_FILE.match(name):
                with zf.open(member) as src, open(os.path.join(census_dir, name), 'wb') as dst:
                    dst.write(src.read())


def find_region_file(census_dir, province_name):
    """Path of the regional file holding the province."""
    for name in sorted(os.listdir(census_dir)):
        if not _REGION_FILE.match(name):
            continue
        path = os.path.join(census_dir, name)
        provinces = pd.read_csv(path, sep=';', encoding='latin1', low_memory=False,
                                usecols=['PROVINCIA'])['PROVINCIA']
        if (provinces.astype(str).str.strip().str.upper() == province_name).any():
            return path
    raise KeyError(f"Province {province_name!r} not found in the census files of {census_dir}.")


def load_province(census_dir, province_name):
    """
    Section rows of one province.

    Returns (province_df, census_data): the full rows of the regional file, and
    the 16-column E5..E20 frame (material 3, epoch 9, floors 4) indexed by
    SEZ2011, the national section code, which is also the Section_ID of the output.
    """
    path = find_region_file(census_dir, province_name)
    print(f"Loading census sections from {path}...")
    df_reg = pd.read_csv(path, sep=';', encoding='latin1', low_memory=False)
    province_df = df_reg[df_reg['PROVINCIA'].str.upper() == province_name].copy()
    if province_df.empty:
        raise ValueError(f"Province {province_name} not found in {path}")

    census_data = province_df[E_COLS].astype(float)
    census_data = census_data.apply(pd.to_numeric, errors='coerce').fillna(0).astype(float)
    census_data.index = pd.Index(
        pd.to_numeric(province_df['SEZ2011'], errors='coerce').astype('int64'),
        name='SEZ2011',
    )
    print(f"   Census sections (province {province_name}): {len(census_data)}, "
          f"non-empty {int((census_data.iloc[:, 0:3].sum(axis=1) > 0).sum())}, "
          f"buildings {int(census_data.iloc[:, 0:3].sum().sum())}")
    return province_df, census_data


# ==========================================
# 2. IPF
# ==========================================

def fit(census_data, prior, constraint, max_cycles=MAX_CYCLES,
        section_tol=SECTION_TOL, table_tol=TABLE_TOL):
    """
    Iterative proportional fitting of every section's (3, 9, 4) building counts.

    Each cycle rescales every section to its material, epoch and floor margins
    and then the sum of the sections of each group to its (3, 9) material x
    epoch distribution. The loop stops when every margin cell of every section
    is within section_tol buildings of the census and every cell of the imposed
    distribution within table_tol buildings; it fails if that is not reached in
    max_cycles cycles.

    census_data : 16-column E5..E20 frame (N sections)
    prior : (N, 3, 9, 4) prior of each section
    constraint : [(mask, (3, 9) target)], see provincial_distribution.provincial_constraint
    Returns the (N, 3, 9, 4) fractional solution (zero for empty sections) and
    the number of cycles.
    """
    N = len(census_data)
    m_mat = census_data.iloc[:, 0:3].values.astype(float)
    m_ep = census_data.iloc[:, 3:12].values.astype(float)
    m_fl = census_data.iloc[:, 12:16].values.astype(float)
    section_totals = m_mat.sum(axis=1, keepdims=True)

    # Epoch and floor margins rescaled to the section total, should they differ.
    def _safe_scale(m, total):
        s = m.sum(axis=1, keepdims=True)
        factor = np.divide(total, s, out=np.ones_like(s), where=(s > 0))
        return m * factor

    m_mat = _safe_scale(m_mat, section_totals)
    m_ep = _safe_scale(m_ep, section_totals)
    m_fl = _safe_scale(m_fl, section_totals)

    M = prior.astype(float).copy()
    norms = M.sum(axis=(1, 2, 3), keepdims=True)
    M = M / np.where(norms > 0, norms, 1.0)

    def _max_abs_err(M_sum, m):
        return float(np.max(np.abs(M_sum - m))) if m.size else 0.0

    clip_lo, clip_hi = 1e-4, 1e4
    section_residual = np.inf
    table_residual = 0.0
    cycles = 0
    for k in range(max_cycles):
        s0 = M.sum(axis=(2, 3))
        M *= np.clip(m_mat / (s0 + 1e-12), clip_lo, clip_hi)[:, :, np.newaxis, np.newaxis]
        s1 = M.sum(axis=(1, 3))
        M *= np.clip(m_ep / (s1 + 1e-12), clip_lo, clip_hi)[:, np.newaxis, :, np.newaxis]
        s2 = M.sum(axis=(1, 2))
        M *= np.clip(m_fl / (s2 + 1e-12), clip_lo, clip_hi)[:, np.newaxis, np.newaxis, :]

        # Imposed distribution: its residual is measured before the step (after
        # it, it is zero by construction), the section margins after it.
        table_residual = 0.0
        for mask, target in constraint:
            agg = M[mask].sum(axis=(0, 3))
            table_residual = max(table_residual, float(np.max(np.abs(agg - target))))
            M[mask] *= np.divide(target, agg, out=np.zeros_like(agg),
                                 where=agg > 0)[np.newaxis, :, :, np.newaxis]

        section_residual = max(
            _max_abs_err(M.sum(axis=(2, 3)), m_mat),
            _max_abs_err(M.sum(axis=(1, 3)), m_ep),
            _max_abs_err(M.sum(axis=(1, 2)), m_fl),
        )
        cycles = k + 1
        if section_residual < section_tol and table_residual < table_tol:
            break

    print(f"   IPF: {cycles} cycles, max section-margin error {section_residual:.3f} buildings"
          + (f", max provincial-distribution error {table_residual:.3f} buildings"
             if constraint else ""))
    if not (section_residual < section_tol and table_residual < table_tol):
        raise RuntimeError(
            f"IPF not converged within {max_cycles} cycles: section-margin error "
            f"{section_residual:.4g} (target {section_tol}), provincial-distribution "
            f"error {table_residual:.4g} (target {table_tol}). No output written.")

    real_totals = census_data.iloc[:, 0:3].sum(axis=1).values
    M[real_totals == 0] = 0.0
    return M, cycles


# ==========================================
# 3. INTEGER OUTPUT
# ==========================================

def get_integer_marginals(float_marginal, target_sum):
    """Round a marginal vector to integers while preserving the target sum."""
    floored = np.floor(float_marginal).astype(int)
    deficit = int(target_sum - floored.sum())
    if deficit == 0:
        return floored
    indices = np.argsort(float_marginal - floored)[-deficit:][::-1]
    floored[indices] += 1
    return floored


def _complete_rounding_deficit(matrix, current, target_dims, current_dims,
                               added, deficit):
    """Complete a partial rounding without violating any 1D marginal."""
    target_d0, target_d1, target_d2 = target_dims
    curr_d0, curr_d1, curr_d2 = current_dims
    rem_d0 = target_d0 - curr_d0
    rem_d1 = target_d1 - curr_d1
    rem_d2 = target_d2 - curr_d2

    while added < deficit:
        feasible = (rem_d0[:, None, None] > 0) & \
                   (rem_d1[None, :, None] > 0) & \
                   (rem_d2[None, None, :] > 0)
        if not feasible.any():
            raise RuntimeError(
                'controlled_rounding: no feasible cell for remaining budgets.'
            )
        scores = np.where(feasible, matrix - current, -np.inf)
        x, y, z = np.unravel_index(np.argmax(scores), matrix.shape)
        current[x, y, z] += 1
        curr_d0[x] += 1
        curr_d1[y] += 1
        curr_d2[z] += 1
        rem_d0[x] -= 1
        rem_d1[y] -= 1
        rem_d2[z] -= 1
        added += 1
    return current


def controlled_rounding(matrix, target_total=None):
    """
    Deterministic rounding of a (3, 9, 4) section tensor that keeps its integer
    material, epoch and floor margins and its total. Greedy largest-remainder
    approach after Smith, Lovelace & Birkin (2017).
    """
    target = int(target_total) if target_total is not None else int(np.round(matrix.sum()))

    target_dim0 = get_integer_marginals(matrix.sum(axis=(1, 2)), target)
    target_dim1 = get_integer_marginals(matrix.sum(axis=(0, 2)), target)
    target_dim2 = get_integer_marginals(matrix.sum(axis=(0, 1)), target)

    current = np.floor(matrix).astype(int)
    curr_d0 = current.sum(axis=(1, 2))
    curr_d1 = current.sum(axis=(0, 2))
    curr_d2 = current.sum(axis=(0, 1))

    deficit = int(target - current.sum())
    if deficit == 0:
        return current

    # Add units at the cells with the largest fractional residuals, within the
    # three marginal budgets.
    coords = np.unravel_index(np.argsort((matrix - current).flatten())[::-1], matrix.shape)
    added = 0
    for x, y, z in zip(*coords):
        if added == deficit:
            break
        if curr_d0[x] < target_dim0[x] and curr_d1[y] < target_dim1[y] and curr_d2[z] < target_dim2[z]:
            current[x, y, z] += 1
            curr_d0[x] += 1
            curr_d1[y] += 1
            curr_d2[z] += 1
            added += 1

    # Exact completion: cells may receive a second unit, still within every
    # remaining marginal budget.
    if added < deficit:
        current = _complete_rounding_deficit(
            matrix, current,
            (target_dim0, target_dim1, target_dim2),
            (curr_d0, curr_d1, curr_d2),
            added, deficit,
        )

    if not (np.array_equal(curr_d0, target_dim0)
            and np.array_equal(curr_d1, target_dim1)
            and np.array_equal(curr_d2, target_dim2)
            and int(current.sum()) == target):
        raise RuntimeError('controlled_rounding failed to preserve integer marginals.')

    return current


def _integer_table(target):
    """Round a (3, 9) table to integers keeping its (integer) row and column sums."""
    total = int(round(float(np.sum(target))))
    return controlled_rounding(np.asarray(target, float)[:, :, np.newaxis], total)[:, :, 0]


def round_to_table(n, m, constraint):
    """
    Make the integer output honour the imposed distribution exactly.

    Per-section controlled rounding keeps every section's margins but, summed
    over the province, the material x epoch cells drift from the imposed
    distribution. This moves buildings back without touching any section
    margin: a swap takes, in one section, a building from (m1, e1, f) and one
    from (m2, e2, f') and puts them in (m1, e2, f) and (m2, e1, f'). Materials,
    epochs and floors of the section are unchanged; the provincial table changes
    by -1 at (m1, e1) and (m2, e2), +1 at (m1, e2) and (m2, e1). Swaps are chosen
    where the integer solution is furthest from the fractional one.

    n : (N, 3, 9, 4) int, per-section controlled rounding
    m : (N, 3, 9, 4) float, the IPF solution
    constraint : [(mask, (3, 9) target)] as passed to fit

    Returns (n adjusted, stats). The target is itself rounded to integers with
    its margins; a deviation that no swap can remove is left and reported.
    """
    n = np.array(n, dtype=int, copy=True)
    before = after = swaps = 0
    for mask, target in constraint:
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            continue
        sub, fl = n[idx], np.asarray(m, float)[idx]
        dev = sub.sum(axis=(0, 3)) - _integer_table(target)   # zero row and column sums
        before += int(np.abs(dev).sum())

        def _swap(m1, e1, relaxed=False):
            """One swap reducing the excess at (m1, e1); False if none is possible.

            Strict: m1 must be short at e2 and m2 short at e1, so the swap never
            increases the total deviation. Relaxed (only when no strict swap
            exists anywhere): any e2 and m2, so the excess can travel through an
            intermediate epoch or material, where strict swaps then close it."""
            if relaxed:
                e2s = [b for b in range(dev.shape[1]) if b != e1]
                m2s = [a for a in range(dev.shape[0]) if a != m1]
            else:
                e2s = np.flatnonzero(dev[m1] < 0)
                m2s = np.flatnonzero(dev[:, e1] < 0)
            # prefer the corners that also reduce the deviation, then any other
            for m2, e2 in sorted(((a, b) for a in m2s for b in e2s),
                                 key=lambda ab: (dev[m1, ab[1]], dev[ab[0], e1],
                                                 -dev[ab[0], ab[1]])):
                g1 = np.where(sub[:, m1, e1, :] >= 1,
                              (sub[:, m1, e1, :] - fl[:, m1, e1, :])
                              + (fl[:, m1, e2, :] - sub[:, m1, e2, :]), -np.inf)
                g2 = np.where(sub[:, m2, e2, :] >= 1,
                              (sub[:, m2, e2, :] - fl[:, m2, e2, :])
                              + (fl[:, m2, e1, :] - sub[:, m2, e1, :]), -np.inf)
                gain = g1.max(axis=1) + g2.max(axis=1)
                s = int(np.argmax(gain))
                if not np.isfinite(gain[s]):
                    continue
                f1, f2 = int(np.argmax(g1[s])), int(np.argmax(g2[s]))
                sub[s, m1, e1, f1] -= 1
                sub[s, m1, e2, f1] += 1
                sub[s, m2, e2, f2] -= 1
                sub[s, m2, e1, f2] += 1
                dev[m1, e1] -= 1
                dev[m2, e2] -= 1
                dev[m1, e2] += 1
                dev[m2, e1] += 1
                return True
            return False

        # Strict swaps only ever reduce the deviation. Relaxed ones may not, so
        # once they are needed the best state is kept and the search stops after
        # STALL swaps without improvement.
        STALL = 300
        best, best_sub, best_dev, stalled, relaxed_phase = None, None, None, 0, False
        while dev.max() > 0:
            # largest excess first; a cell that admits no swap is skipped, not fatal
            order = [tuple(c) for c in np.argwhere(dev > 0)]
            order.sort(key=lambda c: -dev[c])
            if not any(_swap(*c) for c in order):
                if not relaxed_phase:
                    relaxed_phase = True
                    best, best_sub, best_dev = int(np.abs(dev).sum()), sub.copy(), dev.copy()
                if not any(_swap(*c, relaxed=True) for c in order):
                    break
            swaps += 1
            if relaxed_phase:
                total = int(np.abs(dev).sum())
                if total < best:
                    best, best_sub, best_dev, stalled = total, sub.copy(), dev.copy(), 0
                else:
                    stalled += 1
                    if stalled > STALL:
                        break
        if relaxed_phase and int(np.abs(dev).sum()) > best:
            sub, dev = best_sub, best_dev
        after += int(np.abs(dev).sum())
        n[idx] = sub
    return n, {'swaps': swaps, 'deviation_before': before, 'deviation_after': after}


def integer_output(census_data, M, constraint):
    """(N, 3, 9, 4) integer counts: controlled rounding per section, then, with a
    provincial distribution, round_to_table."""
    real_totals = census_data.iloc[:, 0:3].sum(axis=1).values
    n = np.stack([np.zeros((3, 9, 4), dtype=int) if t == 0 else controlled_rounding(M[i], t)
                  for i, t in enumerate(real_totals)])
    if not constraint:
        return n
    n, stats = round_to_table(n, M, constraint)
    print(f"   Rounding: {stats['swaps']} swaps; integer output off the provincial "
          f"distribution by {stats['deviation_before']} -> {stats['deviation_after']} "
          f"buildings (sum over cells)")
    if stats['deviation_after'] > 0:
        raise RuntimeError(
            f"The rounding left the integer output off the provincial distribution by "
            f"{stats['deviation_after']} buildings. No output written.")
    return n


# ==========================================
# 4. OUTPUT
# ==========================================

OUTPUT_COLUMNS = [f"M{m+1}_F{p+1}_E{e+1}"
                  for m in range(3) for p in range(4) for e in range(9)]


def output_frame(section_ids, counts, decimals=None):
    """One row per section, columns M{m}_F{p}_E{e} (material -> floors -> epoch).
    Integer counts if decimals is None, else rounded to that many decimals."""
    rows = np.stack([np.transpose(c, (0, 2, 1)).reshape(-1) for c in counts])
    rows = np.round(rows).astype(int) if decimals is None else np.round(rows, decimals)
    df = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    df.insert(0, 'Section_ID', list(section_ids))
    return df


def report(counts, census_data):
    """Aggregate margins of the integer output against the census."""
    est = counts.sum(axis=0)
    real = census_data.to_numpy(float).sum(axis=0)
    print(f"\n   Buildings: census {int(real[0:3].sum())}, estimated {int(est.sum())}")
    for label, names, e, r in (("Material", MATERIALS, est.sum(axis=(1, 2)), real[0:3]),
                               ("Epoch", EPOCHS, est.sum(axis=(0, 2)), real[3:12]),
                               ("Floors", FLOORS, est.sum(axis=(0, 1)), real[12:16])):
        diff = ", ".join(f"{n} {int(a - b):+d}" for n, a, b in zip(names, e, r))
        print(f"   {label:<9} estimated - census: {diff}")


# ==========================================
# 5. RUN
# ==========================================

def run(province, municipality=None, census_dir=CENSUS_DIR, census_zip=CENSUS_ZIP,
        distribution_dir=None, output_dir=None):
    """Fit one province. distribution_dir: folder of the three provincial files;
    None = data/provincial if it holds them, else the census section data only."""
    province_name = str(province).strip().upper()
    municipality_name = str(municipality).strip().upper() if municipality else None
    if output_dir is None:
        name = province_name if municipality_name is None else f"{province_name}_{municipality_name}"
        output_dir = os.path.join(OUTPUT_DIR, re.sub(r"[^A-Z0-9]+", "_", name).strip("_"))

    extract_census(census_dir, census_zip)
    province_df, census_data = load_province(census_dir, province_name)
    if municipality_name is not None:
        keep = (province_df['COMUNE'].str.upper() == municipality_name).to_numpy()
        if not keep.any():
            raise KeyError(f"Municipality {municipality_name!r} not found in province "
                           f"{province_name!r}.")

    folder = DISTRIBUTION_DIR if distribution_dir is None else distribution_dir
    found = [os.path.isfile(p) for p in distribution_paths(folder)]
    if all(found):
        distribution_dir = folder
    elif distribution_dir is not None or any(found):
        missing = [p for p, f in zip(distribution_paths(folder), found) if not f]
        raise FileNotFoundError(f"Provincial distribution incomplete: {', '.join(missing)} not found.")

    # 1. Locality prior.
    prior = priors_for_sections(province_df)
    # 2. Floor-material association from the floor profiles.
    if distribution_dir is not None:
        constraint = provincial_constraint(province_name, census_data, distribution_dir)
    else:
        constraint = []
        print("   No provincial distribution: census section data only.")
    t0 = time.time()
    mf = floor_material_prior(census_data.to_numpy(float), constraint,
                              prior_me=prior.sum(axis=3))
    prior = replace_floor_material(prior, mf)
    print(f"   Floor profiles estimated on {len(census_data)} sections in {time.time() - t0:.0f} s")
    # 3. IPF with the section margins and, if given, the provincial distribution.
    M, _ = fit(census_data, prior, constraint)
    # 4. Integer output.
    counts = integer_output(census_data, M, constraint)

    section_ids = census_data.index
    if municipality_name is not None:
        print(f"   Extracted {int(keep.sum())} sections of {municipality_name} "
              f"from the provincial fit.")
        census_data, M, counts, section_ids = (census_data[keep], M[keep], counts[keep],
                                               section_ids[keep])
    report(counts, census_data)

    os.makedirs(output_dir, exist_ok=True)
    int_path = os.path.join(output_dir, 'building_stock_disaggregated.csv')
    float_path = os.path.join(output_dir, 'building_stock_disaggregated_float.csv')
    output_frame(section_ids, counts).to_csv(int_path, index=False)
    output_frame(section_ids, M, decimals=4).to_csv(float_path, index=False)
    print(f"\nOutput saved: {int_path}\n              {float_path}")
    return int_path, float_path


def main():
    parser = argparse.ArgumentParser(
        description="Building counts by material x epoch x floors in the census "
                    "sections of a province (2011 ISTAT census).")
    parser.add_argument('--province', required=True, help='province name, e.g. "Genova"')
    parser.add_argument('--municipality', help='write only the sections of this municipality')
    parser.add_argument('--census-dir', default=CENSUS_DIR,
                        help='folder of R01..R20_indicatori_2011_sezioni.csv')
    parser.add_argument('--census-zip', default=CENSUS_ZIP,
                        help='ISTAT archive dati-cpa_2011.zip, extracted if the files are missing')
    parser.add_argument('--distribution-dir',
                        help='folder of the provincial distribution files me_masonry.csv, me_rc.csv '
                             'and me_other.csv (default: data/provincial if it holds them; '
                             'without them only the census section data are used)')
    parser.add_argument('--output-dir', help='default: data/output/<PROVINCE>[_<MUNICIPALITY>]')
    args = parser.parse_args()
    run(args.province, args.municipality, args.census_dir, args.census_zip,
        args.distribution_dir, args.output_dir)


if __name__ == '__main__':
    main()
