"""The radial part of :mod:`dmipy_analytic.nested_walls`: the decay rates of concentric layers between reflecting walls,
found by matching Bessel functions at every wall and counted by a second route.

Two roots can lie so close together that a search by sign changes sees neither. The count comes from the Prüfer angle of
the radial equation, integrated outwards as an ordinary differential equation: by Sturm's oscillation theorem every
multiple of pi it passes is one rate. A search that returns another number of rates is refused by name."""
from dataclasses import dataclass
from math import atan2, exp, floor, fsum, hypot, pi, sqrt

import numpy as np

from ._extras import need


class SpectralCountMismatch(RuntimeError):
    """The matching roots disagree with the independent Sturm census."""


class SpectralCountUnresolved(RuntimeError):
    """Two integration tolerances could not resolve a spectral count."""


@dataclass(frozen=True)
class RadialBlock:
    """One connected block in dimensionless radius and diffusion time."""

    dimension: int
    edges: tuple[float, ...]
    diffusion: tuple[float, ...]
    leak: tuple[float, ...]
    index: int

    def _basis(self, degree, rate, radius, layer, *, regular=False):
        special = need("scipy.special")
        k = sqrt(rate / self.diffusion[layer])
        z = k * radius
        scale = self.diffusion[layer] * radius ** (self.dimension - 1) * k
        if self.dimension == 2:
            first = (special.jv(degree, z), scale * special.jvp(degree, z))
            if regular:
                return np.asarray([[first[0]], [first[1]]])
            second = (special.yv(degree, z), scale * special.yvp(degree, z))
        else:
            first = (special.spherical_jn(degree, z), scale * special.spherical_jn(degree, z, derivative=True))
            if regular:
                return np.asarray([[first[0]], [first[1]]])
            second = (special.spherical_yn(degree, z), scale * special.spherical_yn(degree, z, derivative=True))
        return np.asarray([[first[0], second[0]], [first[1], second[1]]])

    def matching(self, degree, rate, nodes=None):
        """Pass (value, flux) through the walls, rescaling at every layer."""
        state = np.array([1., 0.])
        amplitude = 0.
        profiles = []
        for j, (lo, hi) in enumerate(zip(self.edges, self.edges[1:])):
            regular = lo == 0.
            right = self._basis(degree, rate, hi, j, regular=regular)
            if regular:
                coefficient = np.array([1.])
                scale = np.array([np.max(np.abs(right))])
                right = right / scale
            else:
                left = self._basis(degree, rate, lo, j)
                scale = np.max(np.abs(left), axis=0)
                coefficient = np.linalg.solve(left / scale, state)
                right = right / scale
            if nodes is not None:
                values = self._basis(degree, rate, nodes[j], j, regular=regular)[0]
                profiles.append((coefficient @ (values / scale[:, None]), amplitude))
            state = right @ coefficient
            norm = hypot(*state)
            state /= norm
            amplitude += np.log(norm)
            if j < len(self.leak):
                state[0] += state[1] / self.leak[j]
                norm = hypot(*state)
                state /= norm
                amplitude += np.log(norm)
        if nodes is None:
            return float(state[1])
        return np.array([v * np.exp(a - amplitude) for v, a in profiles])

    def phase(self, degree: int, rate: float, tolerance: float) -> float:
        """Lift arg(u-iq) by tracking zeros of u, including inside the shear."""
        angular = degree * (degree + self.dimension - 2)
        u, v, crossings = 1., 0., 0  # v = r u', q = D r**(d-2) v
        for j, (lo, hi) in enumerate(zip(self.edges, self.edges[1:])):
            diffusivity = self.diffusion[j]
            k2 = rate / diffusivity
            if lo == 0.:
                lo = min(hi, 1. / sqrt(k2))
                # Regular solution u=r**degree times a convergent even series.
                terms = [1.]
                for n in range(1, 13):
                    terms.append(-k2 * lo**2 * terms[-1] / (2 * n * (2 * degree + 2 * n + self.dimension - 2)))
                v = degree + fsum(2 * n * term for n, term in enumerate(terms)) / fsum(terms)
            if lo < hi:
                u, v, added = self._integrate_layer(degree, rate, tolerance, angular, k2, lo, hi, u, v)
                crossings += added
            q = diffusivity * hi ** (self.dimension - 2) * v
            if j < len(self.leak):
                after = u + q / self.leak[j]
                before = u if u != 0. else q
                crossings += int((after < 0. if after != 0. else q < 0.) != (before < 0.))
                u = after
                v = q / (self.diffusion[j + 1] * hi ** (self.dimension - 2))
                norm = hypot(u, v)
                u, v = u / norm, v / norm
        sign = (-1.) ** crossings
        return crossings * pi + atan2(-sign * q, sign * u)

    def _integrate_layer(self, degree, rate, tolerance, angular, k2, lo, hi, u, v):
        damping = self.dimension - 2
        previous = u < 0. if u != 0. else v < 0.
        crossings = 0

        def equation(log_r, state):
            value, slope = state
            return [slope, (angular - k2 * exp(2 * log_r)) * value - damping * slope]

        def record(_, state):
            nonlocal previous, crossings
            value, slope = state
            negative = value < 0. if value != 0. else slope < 0.
            crossings += int(negative != previous)
            previous = negative

        # In log radius the Liouville form has frequency at most k*hi.
        # The step cap gives fewer than one zero crossing per accepted step.
        solver = need("scipy.integrate").ode(equation).set_integrator(
            "dop853", rtol=tolerance, atol=tolerance / 10, max_step=1. / sqrt(k2 * hi**2 + 1), nsteps=20000
        )
        solver.set_solout(record)
        solver.set_initial_value((u, v), np.log(lo))
        u, v = map(float, solver.integrate(np.log(hi)))
        if not solver.successful() or not np.isfinite(u) or not np.isfinite(v):
            raise SpectralCountUnresolved(
                f"degree {degree}, block {self.index}, cutoff {rate:g}: integration failed ({solver.get_return_code()})"
            )
        return u, v, crossings

    def count(self, degree: int, cutoff: float) -> int:
        """Count only when both integrations agree with the prescribed margin."""
        coarse = self.phase(degree, cutoff, 5e-14)
        fine = self.phase(degree, cutoff, 2.3e-14)
        counts = (1 + floor(coarse / pi), 1 + floor(fine / pi))
        distance = min(abs(x - round(x / pi) * pi) for x in (coarse, fine))
        if counts[0] != counts[1] or distance <= 100 * abs(coarse - fine):
            raise SpectralCountUnresolved(
                f"degree {degree}, block {self.index}, cutoff {cutoff:.16g}: counts {counts}, phases {coarse:.16g}, {fine:.16g}"
            )
        return counts[1]

    def _split(self, degree, left, right, proposal):
        """Shift an ambiguous split within its interval before refusing it."""
        for rate in (proposal, *(left + f * (right - left) for f in (0.5, 0.47, 0.53, 0.39))):
            try:
                return rate, self.count(degree, rate)
            except SpectralCountUnresolved as error:
                failure = error
        raise failure

    def _candidate_splits(self, degree, left, right, size):
        """Use a matching sign scan to propose gaps, without assuming it sees every root."""
        grid = np.linspace(sqrt(left), sqrt(right), 3 * size + 1)**2
        signs = np.signbit([self.matching(degree, energy) for energy in grid])
        candidates = np.flatnonzero(signs[1:] != signs[:-1])
        return (grid[candidates[:-1] + 1] + grid[candidates[1:]]) / 2

    def brackets(self, degree, left, right, count_left, count_right):
        """Partition the spectrum into disjoint independently counted brackets."""
        pending = [(left, right, count_left, count_right)]
        brackets = []
        size = count_right - count_left
        candidates = self._candidate_splits(degree, left, right, size) if size > 1 else np.empty(0)
        while pending:
            lo, hi, nlo, nhi = pending.pop()
            if nhi < nlo:
                raise SpectralCountMismatch(
                    f"degree {degree}, block {self.index}, cutoff {hi:g}: counts {nlo} to {nhi}"
                )
            if nhi == nlo:
                continue
            if nhi == nlo + 1:
                brackets.append((lo, hi))
                continue
            midpoint = lo + (hi - lo) / 2
            available = candidates[(candidates > lo) & (candidates < hi)]
            proposal = float(available[np.argmin(abs(available - midpoint))]) if len(available) else midpoint
            if not lo < proposal < hi:
                raise SpectralCountUnresolved(f"degree {degree}, block {self.index}, cutoff {proposal:.16g}: bracket exhausted")
            mid, count = self._split(degree, lo, hi, proposal)
            pending.extend(((mid, hi, count, nhi), (lo, mid, nlo, count)))
        return brackets

    def roots(self, degree, left, right, count_left, count_right):
        brackets = self.brackets(degree, left, right, count_left, count_right)
        rates = []
        for lo, hi in brackets:
            try:
                root = need("scipy.optimize").brentq(lambda rate: self.matching(degree, rate), lo, hi,
                              xtol=np.finfo(float).tiny, rtol=9e-16)
            except (ValueError, np.linalg.LinAlgError) as error:
                raise SpectralCountMismatch(
                    f"degree {degree}, block {self.index}, cutoff {right:g}: matching failed in ({lo:.16g}, {hi:.16g})"
                ) from error
            rates.append(root)
        self.check_roots(degree, right, brackets, rates, count_right - count_left)
        return rates

    def check_roots(self, degree, cutoff, brackets, rates, expected):
        if len(rates) != expected or any(
            sum(lo < rate < hi for rate in rates) != 1 for lo, hi in brackets
        ):
            raise SpectralCountMismatch(
                f"degree {degree}, block {self.index}, cutoff {cutoff:g}: "
                f"counted {expected}, returned {len(rates)}, required one per bracket"
            )
