'''
floor_profile.py -- floor-material association of the section priors.

The locality prior (locality_prior.py) is built from co-occurrence: inside a
section it treats material and floors as independent, so it misses that the RC
buildings of a section are its tall ones. No published distribution crosses the
floors with anything, so nothing in the IPF corrects it.

Here the association comes from a floor profile per building class. A class is a
material x epoch cell (27 classes). The buildings of a class are assumed to draw
their number of floors from the same profile z[m, e] in the whole province:

    expected floors of section s:   sum_{m,e} M_s[m, e] z[m, e][f]

M_s is the material x epoch matrix of the section, obtained from its two margins
and from the distribution imposed on its province (uniform prior) or, without a
provincial distribution, from the material x epoch association of the section's
locality prior. The
profiles are estimated by maximum likelihood on the floor counts of all the
sections of the province (EM); a class with few buildings is drawn towards the
profile of its material (PRIOR_BUILDINGS). The prior of a section is then

    F_s[m, f] = sum_e M_s[m, e] z[m, e][f]

whose floor-material association replaces that of the locality prior
(replace_floor_material). No random start, no number of classes to choose.
'''

from __future__ import annotations

import numpy as np

ME_CYCLES = 300        # cycles of the material x epoch fit of the sections
EM_ITER_MATERIAL = 300
EM_ITER_CLASS = 200
PRIOR_BUILDINGS = 10.0  # weight, in buildings, of the material's profile in each class


def _div(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)


def material_epoch_counts(mat, ep, table, cycles=ME_CYCLES):
    '''(S, 3, 9) material x epoch of the sections: their two margins and the (3, 9)
    table imposed on their sum, uniform prior. mat (S, 3), ep (S, 9), non-empty rows.'''
    n = mat.sum(axis=1)
    T = np.einsum('sm,se->sme', mat, ep) / n[:, None, None]
    for _ in range(cycles):
        T *= _div(table, T.sum(axis=0))[None]
        T *= _div(mat, T.sum(axis=2))[:, :, None]
        T *= _div(ep, T.sum(axis=1))[:, None, :]
    return T


def material_epoch_from_prior(mat, ep, prior_me, cycles=ME_CYCLES):
    '''(S, 3, 9) material x epoch of the sections: the (S, 3, 9) material x epoch
    association of their priors, rescaled to their two margins. mat (S, 3),
    ep (S, 9), non-empty rows.'''
    p = np.asarray(prior_me, dtype=float)
    T = _div(p, p.sum(axis=(1, 2), keepdims=True)) * mat.sum(axis=1)[:, None, None]
    for _ in range(cycles):
        T *= _div(mat, T.sum(axis=2))[:, :, None]
        T *= _div(ep, T.sum(axis=1))[:, None, :]
    return T


def fit_profiles(comp, floors, pseudo=None, start=None, n_iter=EM_ITER_MATERIAL):
    '''Floor profile z (C, 4) of each class by maximum likelihood (EM): section s
    holds comp[s, c] buildings of class c and floors[s] buildings per floor class.
    pseudo: (C, 4) Dirichlet pseudo-counts.'''
    C = comp.shape[1]
    z = np.tile(floors.sum(axis=0) / floors.sum(), (C, 1)) if start is None else start * 1.0
    A = np.zeros((C, 4)) if pseudo is None else pseudo
    for _ in range(n_iter):
        counts = z * (comp.T @ _div(floors, comp @ z)) + A
        z = _div(counts, counts.sum(axis=1, keepdims=True))
    return z


def floor_material_prior(census_values, constraint_groups, labels=None, prior_me=None):
    '''(S, 3, 4) material x floors prior of each section, normalised.

    census_values : (S, 16) counts E5..E20 (material 3, epoch 9, floors 4).
    constraint_groups : [(mask, (3, 9) table)] as provincial_distribution.provincial_constraint:
        the material x epoch distribution imposed on each group of sections.
    labels : (S,) area in which the profiles are estimated (the province); None =
        all the sections together.
    prior_me : (S, 3, 9) material x epoch of the section priors; used for the
        sections outside every group (all of them without a provincial distribution).
    Empty sections, and sections outside every group when prior_me is None, get
    the uniform prior.'''
    values = np.asarray(census_values, dtype=float)
    mat, ep, fl = values[:, 0:3], values[:, 3:12], values[:, 12:16]
    filled = mat.sum(axis=1) > 0
    S = len(values)
    me = np.zeros((S, 3, 9))
    for mask, table in constraint_groups:
        m = np.asarray(mask, dtype=bool) & filled
        if m.any():
            me[m] = material_epoch_counts(mat[m], ep[m], np.asarray(table, dtype=float))
    if prior_me is not None:
        outside = filled.copy()
        for mask, _ in constraint_groups:
            outside &= ~np.asarray(mask, dtype=bool)
        if outside.any():
            me[outside] = material_epoch_from_prior(mat[outside], ep[outside],
                                                    np.asarray(prior_me)[outside])
    labels = np.zeros(S, dtype=int) if labels is None else np.asarray(labels)
    out = np.full((S, 3, 4), 1.0 / 12.0)
    for lab in np.unique(labels):
        m = (labels == lab) & filled & (me.sum(axis=(1, 2)) > 0)
        if not m.any():
            continue
        z_mat = fit_profiles(mat[m], fl[m])
        prior = np.repeat(z_mat, 9, axis=0)
        z = fit_profiles(me[m].reshape(-1, 27), fl[m], pseudo=PRIOR_BUILDINGS * prior, start=prior,
                         n_iter=EM_ITER_CLASS).reshape(3, 9, 4)
        mf = np.einsum('sme,mef->smf', me[m], z)
        out[m] = mf / mf.sum(axis=(1, 2), keepdims=True)
    return out


def replace_floor_material(base, mf, eps=1e-9):
    '''base (S, 3, 9, 4) prior with its material x floors association replaced by
    that of mf (S, 3, 4).

    For each section the material x floors margin of the prior is written in
    log-odds and double-centred (the part that is association, not size); the
    difference mf - base multiplies base cell by cell, so the new prior has mf's
    material x floors association and keeps base's material x epoch and floors x
    epoch structure (up to the small interaction that the multiplication causes).
    Each section keeps base's total.'''
    def assoc(x):
        lg = np.log(x + eps)
        return (lg - lg.mean(axis=2, keepdims=True) - lg.mean(axis=1, keepdims=True)
                + lg.mean(axis=(1, 2), keepdims=True))
    base = np.asarray(base, dtype=float)
    size = base.sum(axis=(1, 2, 3), keepdims=True)
    unit = base / np.maximum(size, 1e-300)
    delta = assoc(np.maximum(np.asarray(mf, dtype=float), eps)) - assoc(unit.sum(axis=2))
    out = unit * np.exp(np.clip(delta, -20, 20))[:, :, None, :]
    return out / out.sum(axis=(1, 2, 3), keepdims=True) * size
