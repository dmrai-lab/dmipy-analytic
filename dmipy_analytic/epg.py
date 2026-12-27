"""Extended phase graphs: the coherence pathways of a schedule of RF pulses and gradient windings, and their amplitudes.

A sequence of RF pulses and gradient windings does not produce one signal pathway but many. A perfect refocusing
pulse leaves a single spin-echo pathway; any other flip angle splits the magnetisation at every pulse, and the branches
that come back to coherence order zero at a readout all contribute to the echo -- each having spent a different part
of the sequence transverse (decaying at T2, accruing gradient phase) or stored longitudinally (decaying at T1,
accruing none). The amplitudes of those branches are what an extended phase graph computes; they are not free
parameters and they are not to be written down by hand.

**Enumerated.** :func:`enumerate_pathways` turns a :class:`Schedule` into a list of :class:`Pathway`, each carrying
its complex amplitude ``eta`` and, laid onto a time grid, the two arrays a replay of a walk consumes:
:meth:`Pathway.chi_perp` (1 while transverse, 0 while stored) and :meth:`Pathway.eps_P` (+1 / -1 / 0, the sign with
which phase accumulates, so the pathway's own effective gradient is ``G * eps_P``)::

    S = sum_p  eta_p * replay(trajectory, ..., chi_perp=p.chi_perp(dt), eps_P=p.eps_P(dt))

**As a state.** :class:`EPGState` carries the same amplitudes as a vector over coherence orders, one matrix multiply
per pulse and one shift per interval, which is what a long train needs (49,714 pathways reach the last readout of a
twelve-echo train at 120 degrees). What it gives up is the pathway labels, which say how much gradient phase a pathway
accumulated; :func:`split_by_gate` keeps exactly those, splitting the state only where the gradient is on, so a
diffusion-prepared train collapses onto a handful of gates and :func:`train_weights` gives each gate's amplitude at
every echo.

**The steady state.** :func:`steady_state` solves the periodic steady state of a pulse and an interval repeated (the sum
of all pathways at once, with diffusion by :meth:`EPGState.diffuse`). :func:`steady_state_by_b` takes it apart by b: the
signal without diffusion split over the b its pathways have collected, a histogram over b at every configuration order
in place of one number, so that ``sum(amplitude * exp(-b D))`` is the signal of :func:`steady_state` for every ``D``,
with no pathway enumerated (their number grows as three to the power of the repetitions).

**By shape.** :func:`steady_state_pathways` returns the pathways of the steady state themselves, those that pass at most ``2 n``
repetitions across the field and any number along it, each with its amplitude and its waveform (the sign of the coherence
in every repetition, as :meth:`Pathway.eps_P`), those with equal waveforms joined as they are made and the stored state
before the first repetition across the field summed in closed form, largest first down to a share of the signal; it opens
the power spectrum of each waveform, and :func:`waveform_b` its b.

**Phases are the lab's.** ``phase_deg`` is the B1 phase, 0 about x and 90 about y, for every pulse including the
excitation, and the equilibrium magnetisation is tipped into the transverse plane exactly as that pulse leaves it. So
the CPMG geometry -- refocusing about the axis the magnetisation lies along -- is a train whose refocusing pulses are
90 degrees from its excitation. An excitation's own phase multiplies every pathway alike, so it cancels from any ratio;
a perfect refocusing train gives ``|eta| = 1`` at every echo, its sign alternating with each pulse.

**Assumptions.** Pulses are instantaneous, windings are integer multiples of one coherence order, and relaxation is
applied by the consumer (or by :meth:`EPGState.relax`), so the amplitudes depend on the flip angles and phases alone.
Source: Weigel M (2015), *Extended phase graphs: dephasing, RF pulses, and echoes -- pure and simple*, JMRI
41(2):266-295, doi:10.1002/jmri.24619; Hennig J (1988), *Multiecho imaging sequences with low refocusing flip angles*,
J. Magn. Reson. 78:397-407.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

__all__ = ["Pulse", "Winding", "Schedule", "Pathway", "enumerate_pathways", "splice_schedule", "cpmg_schedule",
           "ste_schedule", "ste_amplitude", "rf_operator", "EPGState", "split_by_gate", "train_weights", "SteadyState",
           "steady_state", "SteadyStateByB", "steady_state_by_b", "waveform_key", "waveform_b", "ShapePathway",
           "SteadyStatePathways", "steady_state_pathways"]


@dataclass(frozen=True)
class Pulse:
    """An instantaneous RF pulse on the coherence lattice: its flip and its B1 phase, in degrees.

    ``phase_deg`` is the B1 phase in the lab, 0 about x and 90 about y, and it is read on every pulse
    including the excitation.
    """
    flip_deg: float
    phase_deg: float = 0.0


@dataclass(frozen=True)
class Winding:
    """A free-precession interval: the gradient winds every transverse coherence by ``dk`` orders.

    ``dk`` is the interval's net winding in whole coherence orders, signed by the lobe's polarity; a
    crusher or an unbalanced readout is simply a winding of more than one. ``duration`` is the interval's
    length in seconds, which is what lays a pathway's gates onto a trajectory grid, and ``readout`` marks an
    echo acquisition at the end of the interval.
    """
    dk: int
    duration: float = 0.0
    readout: bool = False


@dataclass(frozen=True)
class Schedule:
    """A sequence as an ordered timeline of :class:`Pulse` and :class:`Winding` events.

    The gradient's shape is not here: this is the RF and winding structure alone, which is what decides which
    pathways exist.
    """
    events: tuple


@dataclass(frozen=True)
class Pathway:
    """One branch that reaches coherence order zero at a readout: its amplitude and its history.

    ``intervals`` is ``((state, duration), ...)`` over the windings up to the readout, with ``state`` one of
    ``'F+'``, ``'F-'`` (transverse) or ``'Z'`` (stored) DURING that interval, all of them seen from the readout: a winding
    across order zero carries the pathway on as its conjugate partner, and with it every transverse interval before is
    the other one. ``final`` is the state AT the readout, after the last winding (``'F+'`` or ``'F-'``). A pathway that ends
    in ``'F-'`` carries the conjugate of the observable: see :func:`enumerate_pathways`.
    """
    eta: complex
    intervals: tuple
    readout_idx: int
    final: str = "F+"

    def _lay(self, dt, value):
        segs = [np.full(max(1, int(round(d / float(dt)))), value(st), float) for st, d in self.intervals]
        return np.concatenate(segs) if segs else np.zeros(0)

    def chi_perp(self, dt):
        """The transverse gate on a grid of step ``dt``: 1 while this pathway is transverse, 0 while stored."""
        return self._lay(dt, lambda st: 1.0 if st in ("F+", "F-") else 0.0)

    def eps_P(self, dt):
        """The sign with which phase accumulates on a grid of step ``dt``: +1 on ``F+``, -1 on ``F-``, 0 stored.

        The pathway's own effective gradient is the sequence's ``G`` times this array: its windings add up to nought at the
        readout, and the phase it gathers from anything else that turns the spins is ``sum(eps_P * phase)``.
        """
        return self._lay(dt, lambda st: {"F+": 1.0, "F-": -1.0, "Z": 0.0}[st])


def _branch(paths, flip_deg, phase_deg, threshold):
    """Every pathway through one pulse of flip ``flip_deg`` and phase ``phase_deg`` (Weigel's operator).

    At phase zero this is the rotation about x; a phase ``phi`` carries the three factors ``exp(2i phi)`` on
    the transverse-to-conjugate term and ``exp(+-i phi)`` on the terms that couple to and from the
    longitudinal store.

    A path is ``(k, state, amplitude, history, own)``; ``own`` is true for the stored state that has stayed along the
    field since equilibrium and is therefore its own conjugate partner (real, at order zero). At order zero ``F+`` and
    ``F-`` are one hermitian coherence, so a branch out of the store into both counts it twice when the store is its
    own partner: that one branches into ``F+`` alone. A stored state that came from the transverse plane holds one half
    of a real number (its partner half is the conjugate, carried by the ``F-`` branch that is read conjugated), and
    branches into both.
    """
    a, phi = np.radians(float(flip_deg)), np.radians(float(phase_deg))
    c2, s2, sa, ca = np.cos(a / 2) ** 2, np.sin(a / 2) ** 2, np.sin(a), np.cos(a)
    e1, e2 = np.exp(1j * phi), np.exp(2j * phi)
    out = []
    for k, st, amp, hist, own in paths:
        cand: list = []
        if st == "F+":
            cand = [(k, "F+", c2 * amp, hist, False), (k, "F-", np.conj(e2) * s2 * amp, hist, False),
                    (k, "Z", -0.5j * sa * np.conj(e1) * amp, hist, False)]
        elif st == "F-":
            cand = [(k, "F+", e2 * s2 * amp, hist, False), (k, "F-", c2 * amp, hist, False),
                    (k, "Z", 0.5j * sa * e1 * amp, hist, False)]
        else:
            cand = [(k, "F+", -1j * sa * e1 * amp, hist, False), (k, "Z", ca * amp, hist, own)]
            if not own:
                cand.append((k, "F-", 1j * sa * np.conj(e1) * amp, hist, False))
        out.extend(c for c in cand if abs(c[2]) >= threshold)
    return out


#: a state's conjugate partner
_PARTNER = {"F+": "F-", "F-": "F+", "Z": "Z"}


def _partner_history(hist):
    """The intervals of a pathway as its conjugate partner has them: every transverse state the other one."""
    return tuple((_PARTNER[st], d) for st, d in hist)


def _wind_once(paths, step):
    """One unit winding: transverse orders move by ``step``, the store does not, and an order crossing zero
    becomes its conjugate partner (``F+`` at order 0 wound down is ``F-`` at order 1), its amplitude and its history
    (``((state, duration), ...)``) with it."""
    out = []
    for k, st, amp, hist, own in paths:
        if st == "Z":
            out.append((k, "Z", amp, hist, own))
        elif st == "F+":
            nk = k + step
            out.append((nk, "F+", amp, hist, own) if nk >= 0 else (1, "F-", np.conj(amp), _partner_history(hist), own))
        else:
            nk = k - step
            out.append((nk, "F-", amp, hist, own) if nk >= 0 else (1, "F+", np.conj(amp), _partner_history(hist), own))
    return out


def _wind(paths, dk):
    """A winding of any whole number of orders, as the unit step repeated."""
    step = 1 if dk > 0 else -1
    for _ in range(abs(int(dk))):
        paths = _wind_once(paths, step)
    return paths


def enumerate_pathways(schedule, threshold=1e-2):
    """Every pathway of ``schedule`` that reaches coherence order zero at a readout.

    Walks the timeline once from equilibrium, branching at each :class:`Pulse` and winding at each
    :class:`Winding`, and collects the transverse coherence at order zero wherever a readout is marked. A
    branch whose amplitude falls below ``threshold`` is dropped, so the cost is bounded by what actually
    contributes. Returns the pathways sorted by readout and then by descending amplitude.

    **How the amplitudes are added.** The observable at a readout, ``EPGState.signal`` there, is
    ``sum(eta for the pathways that end in 'F+') + conj(sum(eta for those that end in 'F-'))`` (``Pathway.final``), each
    coherence once. At order zero ``F+`` and ``F-`` are one hermitian coherence and a pathway ending in ``F-`` is carried
    as the conjugate of its contribution; the plain sum of all ``eta`` is not the signal. With ``threshold=0`` the sum
    equals the engine to rounding; a positive threshold leaves out the branches below it.

    **Order zero.** A stored state at order zero that has stayed along the field since equilibrium is its own conjugate
    partner, and a pulse branches it into ``F+`` alone (the first pulse is seeded the same way). A stored state that
    came from the transverse plane is one half of a real number, the other half being carried by the pathway through the
    conjugate, and branches into both ``F+`` and ``F-``.
    """
    paths: list = []
    out: list = []
    readout_idx, excited = 0, False
    for ev in schedule.events:
        if isinstance(ev, Pulse):
            if not excited:
                # The excitation is seeded rather than branched: at order zero the two transverse states are
                # one hermitian coherence, and branching would count the initial magnetisation twice. The
                # seed is the physical one a pulse of this flip and phase makes out of equilibrium,
                # ``-i exp(i phi) sin(a)``, so that a phase is a LAB B1 phase and a refocusing pulse 90
                # degrees from the excitation is the CPMG geometry.
                a, phi = np.radians(float(ev.flip_deg)), np.radians(float(ev.phase_deg))
                paths = [p for p in ((0, "F+", -1j * np.exp(1j * phi) * np.sin(a), (), False),
                                     (0, "Z", complex(np.cos(a)), (), True))
                         if abs(p[2]) >= threshold]
                excited = True
            else:
                paths = _branch(paths, ev.flip_deg, ev.phase_deg, threshold)
        else:
            paths = [(k, st, amp, hist + ((st, ev.duration),), own) for k, st, amp, hist, own in paths]
            paths = _wind(paths, ev.dk)
            if ev.readout:
                out.extend(Pathway(eta=amp, intervals=hist, readout_idx=readout_idx, final=st)
                           for k, st, amp, hist, _ in paths if k == 0 and st in ("F+", "F-") and abs(amp) >= threshold)
                readout_idx += 1
    out.sort(key=lambda p: (p.readout_idx, -abs(p.eta)))
    return out


def splice_schedule(n_echoes, beta_deg, ESP=1.0, refocus_phase_deg=90.0):
    """A SPLICE train: the split acquisition of fast spin-echo signals (Schick 1997).

    The readout gradient is **prolonged and unbalanced** -- the pre-phaser carries a quarter of the area the
    readout then plays, not the half an ordinary fast spin echo uses -- so the interval winds three orders
    instead of two and TWO echoes form in it rather than one. Written as the winding structure alone:

        pre-phaser   +1 over ESP / 4
        refocus      beta
        E1           +1 over ESP / 4   read here
        E2           +1 over ESP / 2   read here

    What the two echoes separate is **not** spin echoes from stimulated echoes: each family carries both.
    They are the two CONJUGATION PARITIES -- pathways refocused an even and an odd number of times -- which
    is why the split works at all after a diffusion preparation. The preparation leaves every spin an
    arbitrary phase, and that phase enters the two families as ``+phi`` and ``-phi``, constant within each,
    so each family's MAGNITUDE is insensitive to it. The two are reconstructed separately and their
    magnitude images summed. That is what lets this family violate the CPMG condition and survive.

    At ``beta_deg = 180`` the split degenerates: nothing is stored along B0, one pathway survives, and it
    lands alternately in one family and the other (1, 0, 1, 0 against 0, 1, 0, 1), so each k-space would get
    only every second line. A real SPLICE train therefore runs below 180.

    Amplitudes reproduce the reference implementation of Rahbek et al. 2023 (MRM 89:1469, ``epg_splice.m``)
    exactly; the first few have closed forms: ``sin^2(beta/2)`` and ``(1/2) sin^2(beta)`` for E1's first two
    echoes, ``sin^4(beta/2)`` and ``sin^2(beta/2) sin^2(beta)`` for E2's second and third.
    """
    ev = [Pulse(90.0)]
    for _ in range(int(n_echoes)):
        ev += [Winding(+1, float(ESP) / 4),
               Pulse(float(beta_deg), float(refocus_phase_deg)),
               Winding(+1, float(ESP) / 4, readout=True),
               Winding(+1, float(ESP) / 2, readout=True)]
    return Schedule(tuple(ev))


def cpmg_schedule(n_echoes, beta_deg=180.0, TE=1.0, refocus_phase_deg=90.0):
    """A CPMG train: an excitation, then ``n_echoes`` refocusing pulses each between two unit windings.

    ``refocus_phase_deg`` is the refocusing pulses' B1 phase against an excitation about x: 90 is the CPMG
    condition, refocusing about the axis the magnetisation lies along, and 0 is not. The two agree at a
    perfect 180 and part company at every other flip, which is what the condition is about.
    """
    ev = [Pulse(90.0)]
    for _ in range(int(n_echoes)):
        ev += [Winding(+1, TE / 2), Pulse(float(beta_deg), float(refocus_phase_deg)),
               Winding(+1, TE / 2, readout=True)]
    return Schedule(tuple(ev))


def ste_schedule(alpha1_deg=90.0, alpha2_deg=90.0, alpha3_deg=90.0, delta=1.0, TM=1.0, spoil=0):
    """A three-pulse stimulated echo: excite, dephase, store, mix, recall, rephase, read.

    Both gradient lobes wind the SAME way, as a stimulated echo's lobes physically do; there is no 180 to
    fold, and what rephases the stored magnetisation is the recall pulse turning it into the conjugate
    coherence, which then winds back down to order zero. That is why the echoing pathway reads
    ``F+ / Z / F-`` and its ``eps_P`` is ``+1 / 0 / -1``: the sign the replay needs lives on the pathway,
    not on the lobe.

    ``spoil`` is the crusher's winding over the mixing time, in whole coherence orders. Zero leaves the
    competing transverse branches in place and they contribute to the echo. A crusher removes them only if
    the rest of the sequence cannot wind them back to order zero, so its size is not free: on this schedule
    a winding of 2 is rewound by the two lobes and returns an unwanted pathway to the readout, which is the
    ordinary reason a real crusher's area is chosen with care rather than merely made large.
    """
    return Schedule((Pulse(float(alpha1_deg)), Winding(+1, delta), Pulse(float(alpha2_deg)),
                     Winding(int(spoil), TM), Pulse(float(alpha3_deg)), Winding(+1, delta, readout=True)))


def ste_amplitude(alpha1_deg=90.0, alpha2_deg=90.0, alpha3_deg=90.0):
    """The stimulated echo's amplitude: ``0.5 sin(a1) sin(a2) sin(a3)``, as the pathway product gives it.

    The one half of a stimulated echo is this number at three 90 degree pulses. It is the magnitude of the
    stored pathway's rotation product, not a factor applied by hand.
    """
    stored = [p for p in enumerate_pathways(ste_schedule(alpha1_deg, alpha2_deg, alpha3_deg, spoil=4),
                                            threshold=1e-12)
              if any(st == "Z" for st, _ in p.intervals)]
    return float(abs(stored[0].eta)) if stored else 0.0


# ------------------------------------------------------------------ the configuration-state vector
def rf_operator(flip_deg, phase_deg=0.0):
    """The 3x3 mixing a pulse applies to ``(F+, F-, Z)`` at every coherence order (Weigel 2015, eq. 2.4)."""
    a = np.deg2rad(float(flip_deg))
    p = np.deg2rad(float(phase_deg))
    ca2, sa2 = np.cos(a / 2) ** 2, np.sin(a / 2) ** 2
    sa, ca = np.sin(a), np.cos(a)
    e1, e2 = np.exp(1j * p), np.exp(2j * p)
    return np.array([
        [ca2,            e2 * sa2,         -1j * e1 * sa],
        [np.conj(e2) * sa2, ca2,            1j * np.conj(e1) * sa],
        [-0.5j * np.conj(e1) * sa, 0.5j * e1 * sa, ca],
    ], dtype=np.complex128)


def _finite(name, x):
    x = float(x)
    if not np.isfinite(x):
        raise ValueError(f"{name} must be finite, got {x!r}")
    return x


def _positive_or_zero(name, x):
    x = _finite(name, x)
    if x < 0.0:
        raise ValueError(f"{name} must not be negative, got {x!r}")
    return x


def _relaxation_factors(dt, T1=None, T2=None):
    """``(e2, e1, regrowth)`` over an interval ``dt``: ``F`` is multiplied by ``e2 = exp(-dt/T2)``, ``Z`` by
    ``e1 = exp(-dt/T1)``, and ``Z_0`` regrows by ``1 - e1``. A ``T`` that is ``None`` or zero means no
    relaxation of that kind (factor 1, regrowth 0). The one place :meth:`EPGState.relax` and
    :func:`steady_state_by_b` read it from."""
    e2 = float(np.exp(-float(dt) / float(T2))) if T2 else 1.0
    e1 = float(np.exp(-float(dt) / float(T1))) if T1 else 1.0
    return e2, e1, 1.0 - e1


class EPGState:
    """The configuration states of a spin ensemble: ``F`` over coherence orders ``-N..N`` and ``Z`` over
    ``0..N``.

    Stored over the FULL integer range rather than folded, because folding needs a reality condition applied
    at exactly the right moment and getting that wrong is silent -- it reproduces the first echo of a train
    and then quietly drifts. ``F[0]`` is the observable transverse magnetisation.
    """

    def __init__(self, n_orders):
        self.n = int(n_orders)
        self.F = np.zeros(2 * self.n + 1, np.complex128)      # index n + k holds order k
        self.Z = np.zeros(self.n + 1, np.complex128)

    @classmethod
    def equilibrium(cls, n_orders):
        st = cls(n_orders)
        st.Z[0] = 1.0
        return st

    def copy(self):
        out = EPGState(self.n)
        out.F, out.Z = self.F.copy(), self.Z.copy()
        return out

    def pulse(self, flip_deg, phase_deg=0.0):
        """Mix ``(F_k, F_{-k}^*, Z_k)`` at every order -- the one place the three states talk to each other."""
        T = rf_operator(flip_deg, phase_deg)
        n = self.n
        Fp = self.F[n:]                                  # orders 0..N
        Fm = np.conj(self.F[n::-1])                      # conj(F_{-k}) for k = 0..N
        Z = self.Z
        new_p = T[0, 0] * Fp + T[0, 1] * Fm + T[0, 2] * Z
        new_m = T[1, 0] * Fp + T[1, 1] * Fm + T[1, 2] * Z
        new_z = T[2, 0] * Fp + T[2, 1] * Fm + T[2, 2] * Z
        self.F[n:] = new_p
        self.F[n::-1] = np.conj(new_m)
        self.Z = new_z
        return self

    def shift(self, dk=1):
        """Wind every transverse coherence by ``dk`` orders: what an interval's gradient does at voxel scale.

        ``Z`` does not move, which is the whole reason a stored pathway comes back where it left."""
        k = int(dk)
        if k:
            self.F = np.roll(self.F, k)
            if k > 0:
                self.F[:k] = 0.0
            else:
                self.F[k:] = 0.0
        return self

    def off_resonance(self, dt, dw):
        """Advance EVERY transverse state by ``dw * dt`` radians, and the stored ones by nothing.

        Off-resonance is gated like the gradient in one respect only -- magnetisation parked along B0
        accumulates none of it -- and NOT in the other. The dephasing index does not enter. This array holds
        the F+ coefficients over the whole integer range, and they are all ordinary transverse
        magnetisation, so a uniform offset advances them all by the same angle whatever their winding.

        What reverses the accumulated phase is the RF, not the index: a refocusing pulse conjugates the
        state, which negates everything accrued so far. That is why a spin echo refocuses an offset and a
        gradient echo does not, and why the answer is the same whether a bipolar pair was wound +/- or -/+.
        Keying the sign to the index instead gets the second of those backwards -- it reports zero for a
        gradient echo wound negative-first, where the truth is the same phase as positive-first.
        """
        if dw:
            self.F *= np.exp(1j * float(dw) * float(dt))
        return self

    # ---------------------------------------------------------------- diffusion and motion in an interval
    def _orders_in_interval(self, dt, tau):
        """The ONE reading of an interval, shared by :meth:`diffuse` and :meth:`move`.

        Returns ``(kF, m1F, m2F, kZ, m1Z, m2Z)``: the orders of ``F`` (``-n..n``) and of ``Z`` (``0..n``), and for
        each the time integrals of the instantaneous coherence order ``k(t)`` over the interval of length
        ``dt`` (seconds), ``m1 = int k dt`` and ``m2 = int k^2 dt``. A pattern of order ``k(t)`` and wavenumber
        ``k(t) q`` loses ``exp(-D q^2 m2)`` to diffusion and gains ``exp(-i q v m1)`` from a speed ``v``.

        * A stored state (``Z``) stays at order ``k``: ``m1 = k dt``, ``m2 = k^2 dt``.
        * Without a gradient (``tau`` is ``None``) a transverse state also stays at ``k``.
        * With a constant gradient of length ``tau`` at the start of the interval a transverse state is wound
          from ``k`` to ``k + 1`` (the winding itself is :meth:`shift`, applied by the caller AFTER the
          factors, which therefore take the orders BEFORE the winding) and is then left alone at ``k + 1``::

              m1 = (k + 1/2) tau + (k + 1) (dt - tau)
              m2 = (k^2 + k + 1/3) tau + (k + 1)^2 (dt - tau)

          ``k^2 + k + 1/3`` is the mean of ``(k + s)^2`` over the ramp ``s`` in 0..1 and ``k + 1/2`` that of
          ``k + s``; ``k`` is signed, so a state wound the other way goes by the same line.
        """
        dt = _positive_or_zero("dt", dt)
        n = self.n
        kF = np.arange(-n, n + 1, dtype=float)
        kZ = np.arange(0, n + 1, dtype=float)
        if tau is None:
            m1F, m2F = kF * dt, kF * kF * dt
        else:
            tau = _positive_or_zero("tau", tau)
            if tau > dt:
                raise ValueError(f"tau ({tau!r} s) is longer than dt ({dt!r} s): the gradient lies inside the interval")
            m1F = (kF + 0.5) * tau + (kF + 1.0) * (dt - tau)
            m2F = (kF * kF + kF + 1.0 / 3.0) * tau + (kF + 1.0) ** 2 * (dt - tau)
        return kF, m1F, m2F, kZ, kZ * dt, kZ * kZ * dt

    def diffuse(self, D, q, dt, tau=None):
        """Free Gaussian diffusion over one interval: every state is multiplied by ``exp(-D q^2 m2)``.

        Units SI: ``D`` in m^2/s, ``q`` in rad/m (the wavenumber of coherence order 1, i.e. gamma times the
        gradient area that winds one order), ``dt`` and ``tau`` in s. ``tau`` is the length of a constant
        gradient at the start of the interval that winds the transverse states by one order (the caller
        then applies ``shift(1)``); ``None`` means no gradient. A stored state of order ``k`` decays by
        ``exp(-D q^2 k^2 dt)``; a transverse state wound from ``k`` to ``k + 1`` by
        ``exp(-D q^2 [(k^2 + k + 1/3) tau + (k + 1)^2 (dt - tau)])``. Call it with the orders BEFORE the
        winding; it commutes with :meth:`move`, :meth:`relax` and :meth:`off_resonance`.

        Source: the attenuation of a pattern of wavenumber ``k(t) q`` is ``exp(-D q^2 int k(t)^2 dt)``, the
        b-value of the instantaneous wavenumber (Torrey 1956, Phys. Rev. 104:563, the diffusion term of the
        Bloch equations; Kaiser, Bartholdi & Ernst 1974, J. Chem. Phys. 60:2966, for the extended phase
        graph form), with the ramp averaged exactly as above.
        """
        D = _positive_or_zero("D", D)
        bF, bZ = self._b_over_interval(q, dt, tau)
        self.F *= np.exp(-D * bF)
        self.Z *= np.exp(-D * bZ)
        return self

    def _b_over_interval(self, q, dt, tau=None):
        """The b every order collects over one interval, ``q^2 m2``: ``(bF, bZ)`` for the orders of ``F`` and ``Z``.

        This is the exponent of :meth:`diffuse` (a state is multiplied by ``exp(-D b)``), and the amount by which
        :func:`steady_state_by_b` moves a histogram over b, so that the two cannot differ. Units: ``q`` in rad/m,
        times in s, b in s/m^2.
        """
        q = _finite("q", q)
        _, _, m2F, _, _, m2Z = self._orders_in_interval(dt, tau)
        return q * q * m2F, q * q * m2Z

    def move(self, v, q, dt, tau=None):
        """Motion of the whole ensemble at a constant speed ``v`` along the gradient over one interval.

        Units SI: ``v`` in m/s, ``q`` in rad/m, ``dt`` and ``tau`` in s; the interval is read as in
        :meth:`diffuse`. **Sign:** a magnetisation pattern of order ``k`` that is displaced by ``d`` along
        the gradient gains ``exp(-i k q d)``, so a state is multiplied by ``exp(-i q v m1)`` with
        ``m1 = int k dt`` (a stored state of order ``k``: ``exp(-i q v k dt)``; a transverse state wound
        from ``k`` to ``k + 1`` over ``tau``: ``exp(-i q v [(k + 1/2) tau + (k + 1)(dt - tau)])``). ``F_k``
        is the component of the transverse magnetisation ``Mx + i My`` proportional to ``exp(+i k q z)``,
        and positive ``v`` moves along +z, the direction of increasing phase of a +1 winding. ``v = 0``
        leaves the state unchanged to the last digit. ``Z`` of order ``k`` and ``F`` of order ``-k`` are
        conjugate partners and get conjugate factors, so the pairing the pulse relies on is kept.

        Source: Tendler et al. (2026) Magn. Reson. Med., doi:10.1002/mrm.70315 (Eq. 2 of the preprint,
        doi:10.1101/2025.08.19.670858); the shift theorem of the Fourier transform.
        """
        v = _finite("v", v)
        q = _finite("q", q)
        _, m1F, _, _, m1Z, _ = self._orders_in_interval(dt, tau)
        if v != 0.0:
            self.F *= np.exp(-1j * q * v * m1F)
            self.Z *= np.exp(-1j * q * v * m1Z)
        return self

    def relax(self, dt, T1=None, T2=None):
        """Per-interval relaxation; longitudinal order zero regrows toward 1."""
        e2, e1, regrowth = _relaxation_factors(dt, T1, T2)
        self.F *= e2
        self.Z *= e1
        self.Z[0] += regrowth
        return self

    @property
    def signal(self):
        """The observable transverse magnetisation: the order-zero ``F``."""
        return complex(self.F[self.n])


def split_by_gate(events, n_orders, gradient_on):
    """Propagate through ``events``, splitting the state whenever the gradient is ON.

    ``events`` is a list of ``("pulse", flip, phase)`` and ``("interval", dk, index)``. ``gradient_on`` says
    whether interval ``index`` carries a microscopic gradient. Where it does, the state is split into its
    three kinds -- because they accumulate ``+phase``, ``-phase`` and nothing -- and the kind is appended to
    that branch's gate. Where it does not, nothing splits: that interval cannot tell pathways apart.

    Returns ``{gate: EPGState}``. For a diffusion-prepared train the gradient is on only in the preparation,
    so this terminates with a handful of branches however long the train that follows is.
    """
    branches = {(): EPGState.equilibrium(n_orders)}
    for ev in events:
        if ev[0] == "pulse":
            for st in branches.values():
                st.pulse(ev[1], ev[2])
            continue
        dk, idx = ev[1], ev[2]
        if not gradient_on(idx):
            for st in branches.values():
                st.shift(dk)
            continue
        out = {}
        n = n_orders
        for gate, st in branches.items():
            for kind, sl in (("F+", slice(n, None)), ("F-", slice(None, n)), ("Z", None)):
                part = EPGState(n)
                if kind == "Z":
                    part.Z = st.Z.copy()
                else:
                    part.F[sl] = st.F[sl]
                if not np.any(np.abs(part.F)) and not np.any(np.abs(part.Z)):
                    continue
                part.shift(dk)
                key = gate + (kind,)
                if key in out:
                    out[key].F += part.F
                    out[key].Z += part.Z
                else:
                    out[key] = part
        branches = out
    return branches


def train_weights(prep_events, train_events, n_orders, gradient_on, readouts, dw=0.0, durations=None):
    """``{gate: [amplitude at each readout]}``: what each microscopic gate contributes to each echo.

    The preparation is split by gate; each branch is then propagated through the train as a state vector,
    which is where the pathway explosion would otherwise live and where it costs nothing.
    """
    branches = split_by_gate(prep_events, n_orders, gradient_on)
    out = {}
    for gate, st in branches.items():
        s = st.copy()
        amps, ro = [], set(readouts)
        for i, ev in enumerate(train_events):
            if ev[0] == "pulse":
                s.pulse(ev[1], ev[2])
            else:
                s.shift(ev[1])
                if dw and durations is not None:
                    s.off_resonance(durations[ev[2]] if ev[2] < len(durations) else 0.0, dw)
            if i in ro:
                amps.append(s.signal)
        out[gate] = np.asarray(amps, np.complex128)
    return out


# ------------------------------------------------------------------ the steady state, solved
@dataclass(frozen=True)
class SteadyState:
    """The periodic steady state of :func:`steady_state`, with the truncation it was solved at.

    ``state`` is the state at the END of the repetition (after the interval, before the next pulse);
    ``signal`` its order-zero transverse magnetisation. ``truncation`` is the largest amplitude at the highest
    order (``|F_{+-n}|``, ``|Z_n|``) over the largest transverse amplitude, the share the finite number of
    orders ``n_orders`` could still be hiding; it is at most ``tol``.
    """
    state: EPGState
    n_orders: int
    truncation: float
    tol: float

    @property
    def signal(self):
        return self.state.signal


def _real_vector(st):
    return np.concatenate([st.F.real, st.F.imag, st.Z.real, st.Z.imag])


def _from_real_vector(x, n):
    nf, nz = 2 * n + 1, n + 1
    st = EPGState(n)
    st.F = x[:nf] + 1j * x[nf:2 * nf]
    st.Z = x[2 * nf:2 * nf + nz] + 1j * x[2 * nf + nz:]
    return st


def _truncation(st):
    n = st.n
    top = max(abs(st.F[0]), abs(st.F[-1]), abs(st.Z[n]))
    scale = np.abs(st.F).max()
    return float(top / scale) if scale > 0.0 else 0.0


def _solve_at(n, repeat):
    """Solve ``x = repeat(x)`` for the affine, real-linear map ``repeat`` over ``n`` orders.

    The pulse mixes ``F_k`` with the conjugate of ``F_{-k}``, so the map is linear over the REALS and not
    over the complex numbers: the unknowns are the real and imaginary parts, ``x -> A x + b``, and the fixed
    point is ``(I - A) x = b``. ``A`` is built column by column from ``repeat`` itself, so there is no second
    copy of the pulse, winding or relaxation arithmetic.
    """
    size = 2 * (2 * n + 1) + 2 * (n + 1)
    zero = np.zeros(size)
    b = _real_vector(repeat(_from_real_vector(zero, n)))
    A = np.empty((size, size))
    for j in range(size):
        e = zero.copy()
        e[j] = 1.0
        A[:, j] = _real_vector(repeat(_from_real_vector(e, n))) - b
    x = np.linalg.solve(np.eye(size) - A, b)
    return _from_real_vector(x, n)


def steady_state(flip_deg, TR, tau, q, D, T1, T2, v=None, phase_deg=0.0, n_orders=None, tol=1e-6,
                 max_orders=1024):
    """The periodic steady state of ``pulse -> interval`` repeated, SOLVED from the linear map over one TR.

    One repetition is a pulse (``flip_deg``, ``phase_deg``), then an interval of length ``TR`` with a
    constant gradient of length ``tau`` at its start that winds the transverse states one order, with
    :meth:`EPGState.diffuse` (``D``, ``q``), :meth:`EPGState.move` (``v``, if given), the winding, and
    relaxation (``T1``, ``T2``). Units SI (s, m^2/s, rad/m, m/s), flip in degrees. Because the map is
    affine, ``x = A x + b``, the steady state is ``(I - A)^-1 b``, not what remains after many repetitions;
    nothing depends on how long the sequence has run. ``v=None`` means no motion.

    **Orders.** The winding adds one order per repetition, so a caller needs ``n_orders`` large enough that
    what reaches the top is negligible; the amplitude falls roughly as ``exp(-TR / T2)`` per order, so a
    long ``T2`` needs many. With ``n_orders=None`` the smallest of 8, 16, 32, ... up to ``max_orders`` that
    meets ``tol`` is taken and stated on the result. A truncation above ``tol`` (see
    :class:`SteadyState`), at a given or the largest number of orders, raises ``ValueError``; it is never
    silent. The relative error of the signal can exceed ``tol`` when the signal is much smaller than the
    largest transverse state, so ask for a smaller ``tol`` then.

    The diffusion factors follow the interval as Tendler et al. 2020 (doi:10.1002/mrm.28169) read it; the
    closed solution of Freed et al. 2001 (J. Chem. Phys. 115:4249) is NOT implemented here.
    """
    def repeat(st):
        st.pulse(flip_deg, phase_deg)
        st.diffuse(D, q, TR, tau)
        if v is not None:
            st.move(v, q, TR, tau)
        st.shift(1)
        st.relax(TR, T1, T2)
        return st

    tol = _finite("tol", tol)
    sizes = [int(n_orders)] if n_orders is not None else [n for n in (8 * 2 ** i for i in range(30))
                                                           if n <= int(max_orders)]
    for n in sizes:
        out = _solve_at(n, repeat)
        trunc = _truncation(out)
        if trunc <= tol:
            return SteadyState(out, n, trunc, tol)
    raise ValueError(f"the steady state is truncated at {sizes[-1]} orders: the top order holds {trunc:.3g} of the "
                     f"largest transverse state, above tol={tol:g}; raise n_orders/max_orders or tol")


# ------------------------------------------------------------------ the steady state, taken apart by b
@dataclass(frozen=True)
class SteadyStateByB:
    """The signal of :func:`steady_state` without diffusion, split over the b its pathways have collected.

    ``b`` (s/m^2, ``0, db, 2 db, ...`` up to ``b_max``) and ``amplitude`` (complex) are such that
    ``sum(amplitude * exp(-b D)) + beyond * exp(-b_max D)`` is the signal of ``steady_state(..., D)`` for every ``D``
    (units as there), to the bin error below. ``beyond`` is the amplitude of the pathways that have collected more
    than ``b_max`` (the part of a bin's amplitude that a split moves past the last bin included): it is returned and
    not dropped, ``amplitude.sum() + beyond`` is the signal of ``steady_state`` at ``D = 0``, and for ``D`` so large
    that ``exp(-b_max D)`` is negligible it does not enter.

    * ``n_orders``: the configuration orders carried (the number ``steady_state`` takes at ``D = 0``, ``order_tol``).
    * ``repetitions``: the repetitions run from equilibrium; ``change``: the change of the whole histogram over the
      last one, ``sum |x_m - x_(m-1)|`` over every order, bin and the beyond bin, relative to ``sum |x_m|``; it is at
      most ``tol``. ``tail`` estimates what the repetitions not run would still add, ``change rho / (1 - rho)`` with
      ``rho`` the ratio of the last two changes (``inf`` if that ratio is not below 1).
    * ``split_variance``: the bin error to leading order. Moving a histogram by a b that is no multiple of ``db`` splits
      the amplitude between the two bins around it, which keeps the amplitude and the mean b of every pathway and adds
      a variance ``f (1 - f) db^2 <= db^2 / 4`` (``f`` the fractional bin of the move) per split. ``exp(-b D)`` is
      convex, so the sum over b exceeds the exact one by ``D^2 / 2`` times the amplitude-weighted added variance, which
      is this number (complex, in (s/m^2)^2; the added variance of the amplitude that has not left the last bin): the
      error of the signal at ``D`` is ``D^2 split_variance / 2`` plus terms of order ``D^3 db^3``, see :meth:`bin_error`.
      Per pathway the error is at most ``repetitions (D db)^2 / 8`` of its amplitude.
    """
    b: np.ndarray
    amplitude: np.ndarray
    beyond: complex
    n_orders: int
    repetitions: int
    change: float
    tail: float
    tol: float
    db: float
    b_max: float
    split_variance: complex

    @property
    def signal_without_diffusion(self):
        """``steady_state(..., D=0).signal``: the amplitude of every bin and of what lies beyond."""
        return complex(self.amplitude.sum() + self.beyond)

    def signal(self, D):
        """The signal at ``D`` (m^2/s): ``sum(amplitude exp(-b D))``, the pathways beyond ``b_max`` taken at
        ``exp(-b_max D)``, which is an upper bound of their factor."""
        D = _positive_or_zero("D", D)
        return complex(np.sum(self.amplitude * np.exp(-self.b * D)) + self.beyond * np.exp(-self.b_max * D))

    def bin_error(self, D):
        """The leading term of what :meth:`signal` exceeds the exact signal by, ``D^2 split_variance / 2``."""
        return 0.5 * _positive_or_zero("D", D) ** 2 * self.split_variance


def _move_bins(src, dst, shift, nb):
    """``dst`` = ``src`` moved up by ``shift`` bins (a real number, not negative), split between the two bins around it.

    ``src`` and ``dst`` have ``nb`` bins and, in slot ``nb``, the pathways beyond the last bin, which stay there.
    The amplitude at bin ``j`` goes to ``j + i`` with weight ``1 - f`` and to ``j + i + 1`` with weight ``f``
    (``shift = i + f``), which keeps the amplitude and the first moment of b; whatever lands past ``nb - 1`` is added
    to slot ``nb``.
    """
    i = int(np.floor(shift))
    f = float(shift - i)
    dst[:] = 0.0
    dst[nb] = src[nb]
    if i >= nb:
        dst[nb] += src[:nb].sum()
        return
    m = nb - i
    dst[i:nb] = (1.0 - f) * src[:m] if f else src[:m]
    dst[nb] += (1.0 - f) * src[m:nb].sum()
    if f:
        m1 = nb - i - 1
        dst[i + 1:nb] += f * src[:m1]
        dst[nb] += f * src[m1:nb].sum()


def steady_state_by_b(flip_deg, TR, tau, q, T1, T2, b_max, db, phase_deg=0.0, b_of_one=None, tol=1e-6,
                      order_tol=1e-6, max_orders=1024, n_orders=None, max_repetitions=2000, repetitions=None):
    """The signal of the steady state of :func:`steady_state` without diffusion, split over the b of its pathways.

    The sequence is that of :func:`steady_state` (SI units: ``TR`` and ``tau`` in s, ``q`` in rad/m, ``T1``, ``T2`` in
    s; ``b`` in s/m^2, so 1 ms/um^2 is 1e9). The result has ``b`` and ``amplitude`` with
    ``sum(amplitude * exp(-b D))`` equal to ``steady_state(flip_deg, TR, tau, q, D, T1, T2, phase_deg=...).signal`` for
    every ``D`` (:class:`SteadyStateByB`), with no pathway enumerated.

    **Method.** Every configuration order carries a histogram over b in place of one number. A repetition is the one
    of :func:`steady_state`: the pulse (:func:`rf_operator`, :meth:`EPGState.pulse`, on whole histograms: it mixes
    ``F_k``, ``conj(F_-k)`` and ``Z_k`` bin by bin as it mixes numbers); the interval, which moves the histogram of
    ``F_k`` up by the b of the transverse state wound from ``k`` to ``k + 1`` and that of ``Z_k`` by the b of the stored
    state (:meth:`EPGState._b_over_interval`, the exponent of :meth:`EPGState.diffuse`), and winds ``F_k`` to ``k + 1``;
    relaxation (:func:`_relaxation_factors`), and the recovery of ``Z_0``, which enters at ``b = 0``. The histograms
    start at equilibrium and the repetitions run until the change of the whole histogram over one is at most ``tol``
    (see :class:`SteadyStateByB`); if that is not reached in ``max_repetitions``, or not in ``repetitions`` when that is
    given (then exactly that many are run and ``tol`` is not asked), ``ValueError`` is raised or, for ``repetitions``,
    the result reports the change it has. The cost is orders x bins x repetitions.

    **Bins.** The bins are ``0, db, ..., b_max``. A move by a b that is no multiple of ``db`` is split between the two
    bins around the target with the weights that keep the amplitude and the first moment of b of every pathway (the
    nearer bin has the larger weight). That adds a variance up to ``db^2 / 4`` per move, so the sum over bins of
    ``exp(-b D)`` is above the exact value by ``D^2 / 2`` times the added variance, of relative order ``(D db)^2``
    per repetition across the field; the result gives that number (``split_variance``, :meth:`SteadyStateByB.bin_error`)
    and for ``D = 0`` and for the mean b (the derivative at ``D = 0``) there is no error. Amplitude moved past
    ``b_max`` is kept in ``beyond``, not dropped: it goes on being mixed and moved as everything else does, so that
    ``amplitude.sum() + beyond`` is the signal at ``D = 0`` whatever ``b_max`` is.

    **Orders.** The number of configuration orders is the one ``steady_state`` takes at ``D = 0`` for ``order_tol``
    (8, 16, 32, ... up to ``max_orders``), or ``n_orders``. The amplitude that the top order would send past it is the
    truncation that ``steady_state`` states; it is at most ``order_tol``.

    **``b_of_one``.** For a gradient that winds nothing itself (an oscillating one) a transverse state of any order
    collects ``b_of_one`` (s/m^2) in every repetition spent across the field and a stored one none; a separate spoiler
    winds one order per repetition without diffusion. ``q`` and ``tau`` are then not read (any finite values).

    **Memory.** Three histograms of ``(3 n_orders + 2) (b_max / db + 2)`` complex numbers are held, and the pulse
    makes about half of one more of temporaries: 150,000 bins at 32 orders take about 1 GB.
    """
    flip_deg, TR = _finite("flip_deg", flip_deg), _positive_or_zero("TR", TR)
    q, tau = _finite("q", q), _positive_or_zero("tau", tau)
    b_max, db = _positive_or_zero("b_max", b_max), _finite("db", db)
    if db <= 0.0 or TR <= 0.0:
        raise ValueError(f"db and TR must be positive, got db={db!r}, TR={TR!r}")
    for name, T in (("T1", T1), ("T2", T2)):
        if T is None or not float(T) > 0.0:
            raise ValueError(f"{name} must be positive, got {T!r}")
    if b_of_one is not None:
        b_of_one = _positive_or_zero("b_of_one", b_of_one)
    if repetitions is not None and int(repetitions) < 1:
        raise ValueError(f"repetitions must be at least 1, got {repetitions!r}")
    tol = _finite("tol", tol)
    nb = int(round(b_max / db)) + 1
    if n_orders is None:
        # the orders by the rule of steady_state, at D = 0 (where neither q nor tau enter)
        n = steady_state(flip_deg, TR, 0.0 if b_of_one is not None else tau, 0.0 if b_of_one is not None else q, 0.0,
                         T1, T2, phase_deg=phase_deg, tol=order_tol, max_orders=max_orders).n_orders
    else:
        n = int(n_orders)
    e2, e1, regrowth = _relaxation_factors(TR, T1, T2)
    P = EPGState(n)
    if b_of_one is None:
        bF, bZ = P._b_over_interval(q, TR, tau)
    else:
        bF, bZ = np.full(2 * n + 1, b_of_one), np.zeros(n + 1)
    sF, sZ = bF / db, bZ / db                       # the moves in bins
    vF = np.array([_split_fraction(s) for s in sF]) * db * db       # the variance a split adds, per row
    vZ = np.array([_split_fraction(s) for s in sZ]) * db * db

    A_F, A_Z = np.zeros((2 * n + 1, nb + 1), np.complex128), np.zeros((n + 1, nb + 1), np.complex128)
    N_F, N_Z = np.zeros_like(A_F), np.zeros_like(A_Z)
    A_Z[0, 0] = 1.0                                  # equilibrium
    W = EPGState(n)                                  # the added variance, carried like an amplitude
    change = previous = np.inf
    done = 0
    limit = int(repetitions) if repetitions is not None else int(max_repetitions)
    for rep in range(1, limit + 1):
        P.F, P.Z = A_F.copy(), A_Z.copy()
        P.pulse(flip_deg, phase_deg)
        W.pulse(flip_deg, phase_deg)
        # the variance the splits of this repetition add to every amplitude still below b_max
        W.F += vF * P.F[:, :nb].sum(axis=1)
        W.Z += vZ * P.Z[:, :nb].sum(axis=1)
        N_F[:] = 0.0
        for j in range(2 * n):                       # F_k goes to k + 1; the top order is the truncation
            _move_bins(P.F[j], N_F[j + 1], sF[j], nb)
        for k in range(n + 1):
            _move_bins(P.Z[k], N_Z[k], sZ[k], nb)
        N_F *= e2
        N_Z *= e1
        N_Z[0, 0] += regrowth
        W.shift(1)
        W.F *= e2
        W.Z *= e1
        norm = max(np.abs(N_F).sum() + np.abs(N_Z).sum(), np.finfo(float).tiny)
        diff = sum(np.abs(N_F[r] - A_F[r]).sum() for r in range(2 * n + 1)) \
            + sum(np.abs(N_Z[r] - A_Z[r]).sum() for r in range(n + 1))
        previous, change = change, float(diff / norm)
        A_F, N_F = N_F, A_F
        A_Z, N_Z = N_Z, A_Z
        done = rep
        if repetitions is None and change <= tol:
            break
    else:
        if repetitions is None:
            raise ValueError(f"the histogram still changes by {change:.3g} (relative) per repetition after "
                             f"{limit} repetitions, above tol={tol:g}; raise max_repetitions or tol")
    rho = change / previous if np.isfinite(previous) and previous > 0.0 else np.inf
    tail = change * rho / (1.0 - rho) if rho < 1.0 else np.inf
    return SteadyStateByB(b=np.arange(nb) * db, amplitude=A_F[n, :nb].copy(), beyond=complex(A_F[n, nb]),
                          n_orders=n, repetitions=done, change=change, tail=float(tail), tol=tol, db=db,
                          b_max=(nb - 1) * db, split_variance=complex(W.F[n]))


def _split_fraction(shift):
    """``f (1 - f)`` for a move of ``shift`` bins, ``f`` its fractional part: the variance a split adds, in ``db^2``."""
    f = shift - np.floor(shift)
    return f * (1.0 - f)


# ------------------------------------------------------------------ the steady state, by the shape of its pathways
_EPS = {"F+": 1, "F-": -1, "Z": 0}


def waveform_key(eps):
    """The waveform two pathways are joined by: ``eps`` (``+1``, ``-1`` or ``0`` per repetition, as
    :meth:`Pathway.eps_P` with one sample per repetition) as a tuple, with

    * the repetitions along the field before the first and after the last repetition across it taken off (they only
      change the amplitude), and
    * ONE overall sign out: the sign is that of the first repetition across the field, which is made ``+1``
      (``(-1, 0, +1)`` and ``(+1, 0, -1)`` are the same waveform, and have the same power spectrum).

    The repetitions along the field BETWEEN those across it stay: ``(+1, 0, -1)`` and ``(+1, -1)`` are not the same
    waveform, and neither are ``(+1, 0, -1)`` and ``(+1, 0, 0, -1)``. An empty waveform (none across the field) is ``()``.
    """
    w = [int(e) for e in eps]
    if any(e not in (-1, 0, 1) for e in w):
        raise ValueError(f"a waveform has the signs -1, 0 and +1 only, got {w!r}")
    idx = [i for i, e in enumerate(w) if e]
    if not idx:
        return ()
    w = w[idx[0]:idx[-1] + 1]
    return tuple(-e for e in w) if w[0] < 0 else tuple(w)


def waveform_b(eps, q, TR, tau, b_of_one=None):
    """The b (s/m^2) of the pathway of waveform ``eps`` (``+1`` / ``-1`` / ``0`` per repetition, as
    :meth:`Pathway.eps_P`, from its first repetition across the field, at order zero, to its readout).

    One repetition collects what :meth:`EPGState._b_over_interval` gives for the order it is spent at, the exponent of
    :meth:`EPGState.diffuse` and the amount :func:`steady_state_by_b` moves a histogram by. The order is the running sum
    ``m`` of the signs, of either sign: a repetition of ``+1`` winds ``F_m`` to ``F_(m+1)``, one of ``-1`` its conjugate
    ``F_-m`` to ``F_(-m+1)``, and a stored one stays at order ``|m|``. With ``b_of_one`` (a gradient that winds nothing itself, as in
    :func:`steady_state_by_b`) a repetition across the field collects ``b_of_one`` whatever its order and one along the
    field none. Units as in :func:`steady_state`: ``q`` in rad/m, ``TR`` and ``tau`` in s.
    """
    signs = [int(e) for e in eps]
    if any(e not in (-1, 0, 1) for e in signs):
        raise ValueError(f"a waveform has the signs -1, 0 and +1 only, got {list(eps)!r}")
    n = len(signs) + 1
    if b_of_one is None:
        bF, bZ = EPGState(n)._b_over_interval(q, TR, tau)
    else:
        b_of_one = _positive_or_zero("b_of_one", b_of_one)
        bF, bZ = np.full(2 * n + 1, b_of_one), np.zeros(n + 1)
    m, b = 0, 0.0
    for e in signs:
        b += bF[n + e * m] if e else bZ[abs(m)]
        m += e
    return float(b)


@dataclass(frozen=True, eq=False)
class ShapePathway:
    """One waveform of :func:`steady_state_pathways` with all the pathways that have it joined.

    ``amplitude`` is its contribution to the signal of :func:`steady_state` at ``D = 0`` (conjugated where the pathway
    ends in ``F-``, see :func:`enumerate_pathways`); the amplitudes of all waveforms add up to the signal. ``waveform``
    is its sign in every repetition from the first across the field to the readout, ``int8`` ``+1`` / ``-1`` / ``0`` as
    :meth:`Pathway.eps_P` with one sample per repetition (joined by :func:`waveform_key`). ``b`` is its own b
    (:func:`waveform_b`, s/m^2).
    """
    amplitude: complex
    waveform: np.ndarray
    b: float

    @property
    def span(self):
        """The repetitions from the first across the field to the readout."""
        return int(len(self.waveform))

    @property
    def n_across(self):
        """The repetitions across the field."""
        return int(np.count_nonzero(self.waveform))


@dataclass(frozen=True)
class SteadyStatePathways:
    """The pathways of :func:`steady_state_pathways`, largest first, and what they leave out.

    * ``pathways``: the :class:`ShapePathway` kept, by descending ``|amplitude|``; each carries at least ``min_share`` of
      ``|signal|``.
    * ``signal``: ``steady_state(..., D=0).signal`` (``n_orders`` orders). ``amplitude_sum`` is the sum over ``pathways``.
    * ``share``: ``amplitude_sum / signal`` (complex); ``share_magnitude``: the sum of ``|amplitude|`` over ``pathways``
      as a share of that sum plus ``dropped_magnitude`` (all that was found complete).
    * ``longest``: the number of repetitions the longest kept pathway spans, from its first across the field to the
      readout; ``leading`` the amplitude of the stored state before it, the sum over all the time spent along the field
      (a geometric series, ``(1 - E1) / (1 - cos(flip) E1)``, ``E1 = exp(-TR/T1)``, not cut).
    * Dropped by the threshold: the complete pathways below ``min_share`` (``dropped_count``, ``dropped_amplitude`` their
      complex sum, ``dropped_magnitude`` the sum of ``|amplitude|``), and the branches below it that were not followed
      any further (``unfollowed_count``, ``unfollowed_magnitude``).
    * Dropped by the number of repetitions across the field: the branches that would pass more than ``2 n``, or could not
      return to order zero within them (``cut_count``, ``cut_magnitude``).
    * ``rest``: ``signal - amplitude_sum``, what the returned pathways do not carry, from the engine and not an estimate;
      ``remainder``: ``rest - dropped_amplitude``, what neither they nor the complete pathways dropped by the threshold
      account for (the branches not followed and cut: it goes to zero as ``n`` grows and ``min_share`` falls).
    """
    pathways: tuple
    signal: complex
    n: int
    min_share: float
    n_orders: int
    longest: int
    leading: complex
    dropped_count: int
    dropped_amplitude: complex
    dropped_magnitude: float
    unfollowed_count: int
    unfollowed_magnitude: float
    cut_count: int
    cut_magnitude: float

    @property
    def amplitude_sum(self):
        return complex(sum(p.amplitude for p in self.pathways))

    @property
    def share(self):
        return self.amplitude_sum / self.signal

    @property
    def share_magnitude(self):
        kept = float(sum(abs(p.amplitude) for p in self.pathways))
        found = kept + self.dropped_magnitude
        return kept / found if found > 0.0 else 1.0

    @property
    def rest(self):
        return self.signal - self.amplitude_sum

    @property
    def remainder(self):
        return self.rest - self.dropped_amplitude


def steady_state_pathways(flip_deg, TR, tau, q, T1, T2, n, min_share=1e-3, phase_deg=0.0, b_of_one=None,
                          order_tol=1e-10, max_states=2_000_000):
    """The pathways of the steady state of :func:`steady_state` by the shape of their waveform, largest first.

    The sequence is that of :func:`steady_state` (SI units: ``TR`` and ``tau`` in s, ``q`` in rad/m, ``T1``, ``T2`` in s;
    ``flip_deg``, ``phase_deg`` as there). A pathway is the history of one contribution to the signal read at order zero
    at the end of an interval (after the winding and the relaxation, where ``steady_state`` reads), through however many
    repetitions: in each the state is across the field (``F+``, ``F-``) or along it (``Z``). A repetition winds one order, so a
    pathway returns to order zero after an even number of repetitions across the field; those that pass at most ``2 n``
    are returned, each with its amplitude and its waveform, those with equal waveforms joined (:func:`waveform_key`),
    descending by ``|amplitude|`` down to ``min_share`` of ``|signal|``. Each is a :class:`ShapePathway`, with its own b
    (:func:`waveform_b`); the result (:class:`SteadyStatePathways`) states the share of the signal they carry, the span of
    the longest, and what was dropped.

    **Method.** Every pathway starts from magnetisation along the field at order zero: the equilibrium and the recovery
    of every past repetition, which has since spent ``j`` repetitions along the field before the pulse that first tips
    it. That store is its own conjugate partner and goes into ``F+`` alone (:func:`enumerate_pathways`), so all
    pathways begin with ``F+``. The ``j`` run into a geometric series that is summed in closed form, not cut:
    ``(1 - E1) sum_j (cos(flip) E1)^j = (1 - E1) / (1 - cos(flip) E1)``, which is the ``leading`` amplitude, and a pathway
    starts at its first repetition across the field (leading repetitions along the field only change its amplitude, and
    are not in the waveform). From there the branches of one repetition (pulse: :func:`_branch`, winding:
    :func:`_wind_once`, relaxation: :func:`_relaxation_factors`; the same functions as :func:`enumerate_pathways`) are
    followed one repetition at a time with branches of the same history joined as they are made, and every branch
    at order zero across the field is a readout. Repetitions along the field BETWEEN those across it are in the waveform,
    they lengthen it, and have no closed sum: a branch is followed until its amplitude is below ``min_share`` of
    ``|signal|`` (a branch never gains amplitude, so what lies beyond is smaller still), and until it passes ``2 n``
    repetitions across the field or cannot return to order zero within them. What is left out is stated and is
    the difference to ``steady_state`` (``rest``, ``remainder``).

    **Waveform and b.** ``waveform`` is ``Pathway.eps_P`` with one sample per repetition, ``+1`` for ``F+``, ``-1`` for
    ``F-``, ``0`` for ``Z``, seen from the readout, so that the signs of a waveform add up to nought. The b of a waveform is :func:`waveform_b`; with ``b_of_one`` see there.

    ``max_states`` is the most branches held at once: a ``min_share`` or ``n`` too generous for it is refused by name.
    """
    flip_deg, TR = _finite("flip_deg", flip_deg), _finite("TR", TR)
    phase_deg = _finite("phase_deg", phase_deg)
    min_share = _finite("min_share", min_share)
    if TR <= 0.0 or not min_share > 0.0:
        raise ValueError(f"TR and min_share must be positive, got TR={TR!r}, min_share={min_share!r}")
    if int(n) != n or int(n) < 1:
        raise ValueError(f"n must be a whole number of at least 1, got {n!r}")
    n = int(n)
    for name, T in (("T1", T1), ("T2", T2)):
        if T is None or not float(T) > 0.0:
            raise ValueError(f"{name} must be positive, got {T!r}")
    q, tau = _finite("q", q), _positive_or_zero("tau", tau)
    max_across = 2 * n
    ss = steady_state(flip_deg, TR, 0.0, 0.0, 0.0, T1, T2, phase_deg=phase_deg, tol=order_tol)
    signal = ss.signal
    cut = min_share * abs(signal)
    if not cut > 0.0:
        raise ValueError("the steady state has no signal at D = 0: there is nothing to take a share of")
    e2, e1, _ = _relaxation_factors(TR, T1, T2)
    leading = (1.0 - e1) / (1.0 - float(np.cos(np.radians(flip_deg))) * e1)

    groups: defaultdict[tuple, complex] = defaultdict(complex)       # waveform key -> amplitude
    n_dropped, amp_dropped, mag_dropped = 0, 0.0 + 0.0j, 0.0
    n_unfollowed, mag_unfollowed = 0, 0.0
    n_cut, mag_cut = 0, 0.0
    # a branch is (order, state, amplitude, history, own): the history is the labels of the repetitions so far
    cur = {(0, "Z", True, ()): complex(leading)}
    while cur:
        paths = [(k, st, amp, hist, own) for (k, st, own, hist), amp in cur.items()]
        nxt: defaultdict[tuple, complex] = defaultdict(complex)
        for k, st, amp, hist, own in _branch(paths, flip_deg, phase_deg, 0.0):
            if own and st == "Z":
                continue                          # the stored state that has not left the field: the closed sum
            if amp == 0.0:
                continue
            across = sum(1 for h in hist if h != "Z") + (st != "Z")
            lab = hist + (st,)
            (nk, nst, amp, _, _), = _wind_once([(k, st, amp, (), own)], 1)       # the winding conjugates across order zero
            if nst != st:                         # and the history: from here the pathway is its conjugate partner
                lab = tuple(_PARTNER[x] for x in lab)
            amp = amp * (e1 if st == "Z" else e2)
            if across > max_across or (st == "Z" and across == max_across) or nk > max_across - across:
                n_cut += 1
                mag_cut += abs(amp)
                continue
            readout = nk == 0 and nst != "Z"
            if abs(amp) < cut:
                if readout:
                    n_dropped += 1
                    amp_dropped += amp if nst == "F+" else np.conj(amp)
                    mag_dropped += abs(amp)
                else:
                    n_unfollowed += 1
                    mag_unfollowed += abs(amp)
                continue
            if readout:
                key = waveform_key([_EPS[x] for x in lab])
                groups[key] += amp if nst == "F+" else np.conj(amp)
            nkey = (nk, nst, own, lab)
            nxt[nkey] += amp
        if len(nxt) > int(max_states):
            raise ValueError(f"{len(nxt)} branches are held at once, above max_states={max_states}; raise min_share, "
                             f"lower n or raise max_states")
        cur = nxt

    kept = sorted(((abs(a) >= cut, a, key) for key, a in groups.items()), key=lambda t: -abs(t[1]))
    pathways = []
    for ok, a, key in kept:
        if not ok:
            n_dropped += 1
            amp_dropped += a
            mag_dropped += abs(a)
            continue
        w = np.array(key, np.int8)
        pathways.append(ShapePathway(complex(a), w, waveform_b(w, q, TR, tau, b_of_one)))
    return SteadyStatePathways(
        pathways=tuple(pathways), signal=signal, n=n, min_share=min_share, n_orders=ss.n_orders,
        longest=max((p.span for p in pathways), default=0), leading=complex(leading),
        dropped_count=n_dropped, dropped_amplitude=complex(amp_dropped), dropped_magnitude=float(mag_dropped),
        unfollowed_count=n_unfollowed, unfollowed_magnitude=float(mag_unfollowed),
        cut_count=n_cut, cut_magnitude=float(mag_cut))
