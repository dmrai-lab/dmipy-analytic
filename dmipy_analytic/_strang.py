"""How much of a small pore's loss a Strang split gets wrong, and how many parts a step needs.

A split step plays the field as a kick at its middle. Water that crosses the pore many times within the step then keeps the
whole kick instead of averaging it away, and the LOSS comes out too large, by ``(x / 2) coth(x / 2)`` for a mode that decays by
``x`` within the step, while the signal itself still looks right (a loss of 1e-7 read as 1e-6). To second order in the field
both losses are sums over the modes, so their ratio costs no propagation: :func:`loss_ratio`."""
from __future__ import annotations

import warnings

import numpy as np

LOSS_TOL = 1e-3          #: the relative error of the loss at which the halving stops
CHECKED_TOL = 1e-2       #: a stated number of parts whose forecast is off by more than this is refused
MAX_PARTS = 4096         #: the parts of a step beyond which the solvers refuse instead of going on


def warn_unmeasured(way_out):
    """Say, once per tracing, that the steps of a traced waveform are played as they stand."""
    warnings.warn("split_not_measured: the waveform is traced, so nothing measures how many parts its steps need; they are played "
                  "as they stand, and the loss of a pore that water crosses within a step comes out too large (25 times "
                  f"at 0.2 um and 0.1 ms). {way_out}", UserWarning, stacklevel=3)


def keep_water(rates, U, sqrt_w, compartment):
    """The eigenvectors with every closed compartment's even spread put in exactly, at rate zero: the solver finds these modes
    to rounding of the FASTEST rate, which is more than a small pore loses.

    ``rates`` (n,) ascending in size and ``U`` (n, n) their columns; ``compartment`` (n,) the closed compartment of each state."""
    names = np.unique(compartment)
    even = np.stack([np.where(compartment == c, sqrt_w, 0.0) for c in names], axis=1)
    even /= np.linalg.norm(even, axis=0)
    rest = U[:, len(names):]
    rest = rest - even @ (even.T @ rest)
    return np.r_[np.zeros(len(names)), rates[len(names):]], np.concatenate([even, rest], axis=1)


def loss_ratio(lam, field, dt, parts):
    """The split's loss over the exact one at second order in the field, ``ndarray (n_meas,)`` (1 where nothing is lost).

    ``lam`` (n_modes,) are the modes' decay rates (1/s, >= 0), ``field`` (n_modes, n_meas, n_t) the field's projection on each
    mode during each step (rad/s, a 180 having changed its sign; without its mean over the water, which is a phase and no loss), ``dt`` the step and ``parts`` the equal parts it is split
    into."""
    lam = np.maximum(np.asarray(lam, np.float64), 0.0)[:, None]
    x = lam * dt
    decay = np.exp(-x)
    # the integrals of one step, in units of dt and dt^2, with their series where the difference cancels
    small = x < 1e-4
    safe = np.where(small, 1.0, x)
    one = np.where(small, 1.0 - x / 2.0, -np.expm1(-safe) / safe)
    own = np.where(small, 0.5 - x / 6.0, (safe + np.expm1(-safe)) / safe ** 2)
    m = int(parts)
    y = x / m
    j = np.arange(1, m)
    kicks = np.exp(-y * (np.arange(m) + 0.5)).sum(1, keepdims=True) / m
    own_split = 0.5 / m + (np.exp(-y * j) * (m - j)).sum(1, keepdims=True) / m ** 2
    exact = split = 0.0
    past = past_split = np.zeros(field.shape[:2])
    for k in range(field.shape[2]):
        f = field[:, :, k]
        exact = exact + (f * (past * one + f * own)).sum(0)
        split = split + (f * (past_split * kicks + f * own_split)).sum(0)
        past = past * decay + f * one
        past_split = past_split * decay + f * kicks
    scale = (field ** 2).sum((0, 2))
    lost = exact > 1e-14 * np.maximum(scale, np.finfo(float).tiny)
    return np.where(lost, split / np.where(lost, exact, 1.0), 1.0)


def parts_needed(lam, field, dt, tol=LOSS_TOL):
    """The smallest power of two whose forecast error of the loss is within ``tol`` (``2 MAX_PARTS`` when none is)."""
    parts = 1
    while parts <= MAX_PARTS and np.any(np.abs(loss_ratio(lam, field, dt, parts) - 1.0) > tol):
        parts *= 2
    return parts


def check_parts(lam, field, dt, parts, name):
    """Refuse a stated number of parts whose loss is off by more than ``CHECKED_TOL``, with the number it takes."""
    off = float(np.max(np.abs(loss_ratio(lam, field, dt, parts) - 1.0), initial=0.0))
    if off > CHECKED_TOL:
        need = parts_needed(lam, field, dt)
        raise ValueError(f"step_too_long: with {name}={parts} the loss of these pores comes out {1 + off:.3g} times too large "
                         f"(the water crosses them within a step); {name}={need} brings it within {LOSS_TOL:g}, "
                         f"{name}='auto' finds it")


def halved(run, reference, parts, name, rounding):
    """``run(parts)`` with the parts doubled until every loss ``|reference| - |run|`` stands still to ``LOSS_TOL`` (or its
    change is ``rounding``): ``(answer, parts)``; ``step_too_long`` with the parts it would take beyond ``MAX_PARTS``.

    ``run(m)`` returns ``(answer, signals)``, ``signals`` the array judged against ``reference``."""
    need = parts
    if parts <= MAX_PARTS:
        _, before = run(parts)
    while 2 * parts <= MAX_PARTS:
        parts *= 2
        answer, now = run(parts)
        error = np.abs(now - before) / 3.0                       # second order: what is left is a third of the change
        allowed = np.maximum(LOSS_TOL * np.abs(np.abs(reference) - np.abs(now)), rounding * parts)
        if np.all(error <= allowed):
            return answer, parts
        before, worst = now, float(np.max(error / allowed))
        need = parts * int(np.ceil(np.sqrt(worst)))
    raise ValueError(f"step_too_long: the loss does not stand still to {LOSS_TOL:g} within {MAX_PARTS} parts of a step; it would "
                     f"take about {need}. Give the waveform in shorter steps, or state {name}")
