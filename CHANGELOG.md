# Changelog

All notable changes are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
the project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]
- **The JAX twin no longer refuses a schedule without a gradient between plates.** The split of its steps is halved until the loss
  stands still; at no gradient nothing is lost, and from some 10 um on the rounding of a thousand steps (1e-10) was taken for a loss that
  does not settle (`split_not_converged`). A change no larger than the same steps round at rest is now rounding. Every other strength was
  right and keeps its value.
- **`surface.circle_signal` takes many waveforms, diameters and diffusivities in one call**: `diameter` and `diffusivity` broadcast against the
  leading axes of `g` `(..., n_t, 3)`, and every waveform of a diameter shares its steps, those of a turning gradient too. Thirty diameters under
  twenty strengths of a cosine of 600 steps: 1.1 s. `PeriodicPore.signal` takes `(n_meas, n_t, 2)`; a waveform of many amplitudes along one
  direction at order 60 takes 0.24 s for 6.9.
- **`EllipsoidPore.signal` and `PermeableShell.signal` take many waveforms in one call**, `(n_meas, n_t, 3)` and `(n_meas, n_t)`, and return arrays.
  Waveforms along one direction of an ellipsoid share every matrix, which are real now: fifty strengths of a cosine of 400 steps take 4 s where one
  took 5, a pulse pair 0.09 s for 0.3. The shell plays waveforms of up to 64 runs of equal gradient, as pulses are, by one exact step a run, to
  1e-6 of the loss where the split stopped at 1e-3: fifty strengths in 0.3 s for 5. Its other waveforms are split as before, all strengths in one
  pass.
- **`BlochTorrey1D` plays a run of equal gradient as one exact step.** Without a stated number of sub-steps `signal` no longer splits the steps
  of a waveform: on the slowest modes of the same cells a run is one matrix exponential, shared by every strength and waveform of the call,
  and modes are added until the loss stands still to 1e-6 of itself (the split stopped at 1e-3). A pulse pair of 1,000 steps on 800 cells
  takes 5 ms for 2.5 s, a cosine 0.06 s for 11 s. Losses down to 1e-10 keep their digits, and pores the split refused as `step_too_long` are
  answered. A stated `sub_steps` is played as before, without the modes that half a step extinguishes: five to fifteen times faster in
  layers of some micrometres. `settled_parts` and the JAX twin split as before.
- **The Gaussian-phase formulas of cylinder and sphere take a whole curve at once.** Sizes, diffusivities and waveforms broadcast, in
  `gaussian_phase_waveform`, `gaussian_phase`, `gaussian_phase_cosine` and `geometry_factor` and their JAX twins: `(..., n_t)` waveforms across
  a cylinder, `(..., n_t, c)` in a sphere, `sizes[:, None]` for every size under each. The steps are passed once for every root, size and
  waveform together, and a run of equal steps is one step. Fifty strengths of a cosine of 2,000 steps: 0.06 s for 4.9 s; of a pulse pair
  0.6 ms for 4 s. The roots of the cylinder are kept between calls: `cylinder.gaussian_phase` takes 0.04 ms for 4 ms.
- **The exact solution of a closed pore takes a whole curve at once.** `matrix_restricted_batch` no longer loops: in units of the radius the
  signals of one pore share each step's exponential, read from one table in the gradient's strength, and every step stays exact.
  `D` and `size_m` may be one for each waveform, a list may hold waveforms of different lengths, and every signal has its own measured
  error; they share the mode pair the most demanding one asks for. `MatrixPore.signal` takes `(n_waveforms, n_steps)` too. A gradient that
  turns is stepped in its own frame, also for a single signal. Fifty strengths in a pore of 10 um, one thread: a pulse pair in a
  cylinder 0.011 s for 1.3 s, a cosine of 1,000 steps 0.34 for 7.1 s, a turning gradient of 1,000 steps 0.38 for 98 s in a cylinder and 0.72 for
  133 s in a sphere.
- **The mode matrices of plates, cylinder and sphere are in closed form at every truncation.** They were a quadrature on 4,000 points up to
  order 41, off by 1e-7 of the radius in a cylinder and 4e-6 in a sphere, and took 0.2 to 1.6 s for every new mode pair; now it is 0.1 s at
  most. Signals move by some 1e-8 of their value (3e-8 at most in the parity record). `RADIAL_NODES` and `ANGULAR_NODES` are gone.
- **The Gaussian-phase loss of a small pore under a sampled waveform is right.** `cylinder.gaussian_phase_waveform`,
  `sphere.gaussian_phase_waveform`, their JAX twins and `confined.signal` summed the memory of a mode at the samples and not
  over the steps. Where water crosses the pore within one step the loss `1 - S` came out far too large, without a word: under a
  pulse pair at steps of 50 us and 2 um^2/ms, 22 times in a sphere and 17 times in a cylinder of 0.1 um radius, 2.5 and 2.0
  times at 0.3 um, 1.25 and 1.16 times at 0.5 um, 1.02 and 1.01 times at 1 um; more at longer steps. The waveform is now held
  over each step and integrated exactly, whatever the step: a rectangular pair gives `gaussian_phase` to rounding, and
  cutting the steps changes nothing. **Who gets other numbers:** pores under some 2 um in radius, or longer steps; from 3 um on
  the loss moves by 0.11 per cent at most at steps of 0.1 ms. A cosine or a ramp is now the staircase of its values: give
  them at the middle of the steps.
- **A traced waveform says when its steps are not measured.** The JAX twins of `BlochTorrey1D.signal` and
  `matrix_restricted_signal` settle the parts of a step on concrete waveforms; under tracing they played the steps as they
  stand and only the documentation said so. They now warn, once a tracing, by name (`split_not_measured`), unless the parts
  are stated: `sub_steps` for the one, the new `parts` for the other, from `settled_parts` of each. For a concrete
  waveform fewer parts than it needs are refused. The twin's `matrix_restricted_batch` for plates settles each concrete
  schedule too; it lost four times too much between plates of 0.5 um at 0.1 ms.
- **`BlochTorrey1D` and `PermeableShell` no longer lose too much in small pores.** Both split a step of the waveform in time, and
  where water crosses the pore many times within one step the loss `1 - S` came out too large without a word: at steps of
  0.1 ms and 2 um^2/ms, 25 times between plates 0.2 um apart, 4.0 times at 0.5 um, 1.32 times at 1 um and 1.006 times at 3 um; 5.0
  times in a cylinder and 8.8 times in a sphere of 0.1 um radius. The signal itself looked right to 1e-6. `sub_steps` and
  `n_sub` now default to `"auto"`: the parts of a step are forecast from the modes and doubled until the loss stands still to a
  thousandth of itself, or refused by name (`step_too_long`). A stated number is played as stated, but refused, with the
  number it takes, where the loss would be more than 1 per cent off. Water in a closed compartment is now kept to 1e-14
  a step; before, the solver's rounding took 1.4e-7 in 15 ms at 800 cells across 0.2 um, more than the loss itself.
- **The loss of a small pore under a waveform that changes at almost every step is right.** `MatrixPore.signal`, and with it
  `matrix_restricted_signal`, `matrix_restricted_batch` and `AnnulusPore`, split each step in time once a waveform had more
  than 64 stretches of constant gradient (ramps, a cosine). Where water crosses the pore within one step the loss `1 - S` came
  out far too large, without a word: at steps of 25 us and 2 um^2/ms, 8.6 times for a cylinder of 0.2 um, 1.56 times at 0.5 um and 1.04
  times at 1 um; 10.9 times for a sphere and 6.3 times for plates of 0.2 um. `matrix_restricted_signal`, which halved the step
  once, was 3 to 5 times off at 0.2 um. The signal itself looked right to 1e-5. Every step is now taken with its own
  exponential, read from a table in the gradient's amplitude with an error below rounding, at about the same cost; only a basis
  of several hundred modes is still split, until halving moves the loss by less than a thousandth of it, or refused by name
  (`split_not_converged`). Values of larger pores move within the old error. The JAX twin splits concrete waveforms until the
  loss stands still, or refuses; a traced one is split at its own steps, as its documentation now says (`settled_parts`).
- **`nested_walls`: a closed cylinder or sphere of any number of concentric layers with leaking walls.** Each layer has its
  own diffusivity and T2, each wall its own permeability (zero seals it, `inf` takes it away; the outermost reflects).
  `NestedWalls(geometry, layers, permeabilities).signal(waveform, read_times, initial_weights, tolerance=...)` gives the
  signal of all water and of each layer at every read time, under any gradient waveform across the cylinder or in any
  direction for the sphere, with its measured errors. Solved in the modes of the whole layered pore; the decay rates are
  searched at the walls and counted by a second route, so that two rates that nearly touch are both found and a missing
  one is refused (`SpectralCountMismatch`). Held against finite volumes written for the test, `permeable_shell` for one
  wall, the plain and the hollow pore, and conservation and equal density at equilibrium. Needs the `special` extra.
- **`restricted.ellipsoid`: water in a closed ellipsoid with three free half axes, under any gradient waveform.**
  `EllipsoidPore(half_axes, D).signal(g, dt, tolerance=1e-5)` solves the Bloch-Torrey equation in polynomials on the unit ball
  (the ellipsoid measured in its own half axes, with the diffusivity `D / a^2` along each), whose degree is raised until
  the signal settles; the result states the degree and the last change. No root is searched. Settled for every random shape
  between 1 and 100 um tried up to a phase of 9 from the centre to the surface; stronger short pulses are refused by name
  (`DegreeNotSettled`). Held against the sphere's eigenmodes from any side, the tubes of a long cigar's sections, the
  pore's form factor under two sharp pulses, and the surface law of short times. Needs the `special` extra.
- **The signs of an extended-phase-graph pathway that winds through order zero are right.** There the state goes on as its conjugate
  partner; the intervals before kept their old sign, so `Pathway.eps_P`, `Pathway.intervals` and the `waveform` of
  `steady_state_pathways` did not add up to nought for such a pathway (a third of them at a flip of 24 degrees with a constant
  gradient). Amplitudes, `chi_perp`, `final` and every `b` were right and have not changed. `waveform_b` now reads the
  signs as they are: a waveform kept from before, with signs that do not add up, gets another b. Held against turning
  magnetisation vectors with a phase of its own in every interval.
- **`confined`: water in a harmonic potential under any gradient waveform, its closed forms for rectangular pulses and its average over orientations.** `confined.signal(G, dt, D, omega)` is the Gaussian-phase signal (exact for the Ornstein-Uhlenbeck paths; Yolcu et al. 2021, doi:10.1007/978-3-030-56215-1_10, Eqs. 3 to 5; Oezarslan et al. 2017, doi:10.3389/fphy.2017.00068) of a sampled waveform `G` of shape `(n_t, 3)` in T/m in the frame of the confinement tensor, with three rates in 1/s. A rate of exactly zero is free diffusion along that axis (`gamma^2 b D`), with no division by zero, and small rates run smoothly into it (the sums are rearranged around `expm1`, not cut off); a waveform with a net moment along an axis of rate zero has no finite position memory and is refused (`UnbalancedWaveformError`). Closed forms for one pair and for two pairs of rectangular pulses (`t_self`, `t_cross`, `pgse_signal`, `dde_signal`), held against the sampled waveform with the error falling as `dt^2`. `orientation_average` and `dde_average` average over all orientations of the tensor: for axisymmetric rates by a power series with a stated tail bound and rounding, or by Gauss-Legendre quadrature, each with its stated error; for three different rates by quadrature over the rotations alone. The series is derived from the moments of the sphere, not Eq. 25 of the article. The mixing-time and sign conventions of `t_cross` are choices fixed by the four numbers quoted for the figure of the 2021 article (an independent average, not the printed figure), so the figure is not reproduced by this. The one-mode step of the cylinder and sphere waveform forms now sits in one private module (`_gaussian_phase.mode_integral`), their numbers unchanged bit for bit; the cancellation-free rearrangement the harmonic well needs sits beside it.
- **`epg.steady_state_pathways`: the pathways of the steady state by the shape of their waveform.** The pathways that pass at
  most `2 n` repetitions across the field and any number along it, each with its amplitude in the steady state (its
  contribution to the signal of `steady_state` at D = 0, conjugated where it ends in `F-`) and its waveform (the sign of the
  coherence in every repetition, `Pathway.eps_P` with one sample per repetition), largest first down to a share of the
  signal (`min_share`). Pathways with equal waveforms are joined as they are made (`waveform_key`: equal up to one overall
  sign and leading or trailing repetitions along the field; repetitions along the field between those across it belong to the
  waveform), and what feeds the steady state, the recovery of every past repetition, enters as the closed geometric sum over
  the time spent along the field, `(1 - E1) / (1 - cos(flip) E1)`, not as a cut-off number of repetitions. A pathway is read at
  order zero after the winding and relaxation of the interval, where `steady_state` reads. The result states the share of
  the signal the returned pathways carry (complex and by magnitude), the repetitions the longest spans, what the threshold
  dropped (complete pathways below the share, and branches not followed), what the limit of `2 n` cut, and `rest = signal -
  sum of amplitudes` from the engine. `waveform_b` gives a waveform's own b from the exponents of `EPGState` (the ones
  `diffuse` and `steady_state_by_b` use); each returned pathway carries it. Held against `steady_state` (flips 20, 90, 160
  degrees), against `enumerate_pathways` (waveform and amplitude, pathway by pathway), against `steady_state_by_b` (the
  histogram of the waveforms' b where the pathways are complete), and for the family of two repetitions across the field,
  whose amplitudes fall by `exp(-TR/T1) cos(flip)` from one storage time to the next. No claim is made about any
  publication's figures.
- **Fixed: `enumerate_pathways` counted an echo twice** when water that had stayed along the field since equilibrium is
  tipped again (two pulses of 60 degrees with only a winding between gave 1.5 times the transverse magnetisation of
  `EPGState`). At order zero `F+` and `F-` are one hermitian coherence, and the stored state that has never been
  transverse is its own conjugate partner: a pulse now branches it into `F+` alone (as the excitation was already seeded),
  while a stored state that came from the transverse plane is one half of a real number and branches into both. The
  signal at a readout is the sum of `eta` over the pathways that end in `F+` plus the conjugate of the sum over those that
  end in `F-`, which `Pathway.final` now states; with `threshold=0` it equals `EPGState` at every readout (held on random
  schedules to 1e-12). Echo trains and crushed stimulated echoes are unchanged (every recorded value of the parity lane
  for them is identical); the schedules with several pulses and little spoiling change, and the recorded call that
  does is declared in `tests/parity_move/reference/declared_changes.json`.
- **`epg.steady_state_by_b`: the steady state taken apart by b.** The signal of `steady_state` without diffusion split over
  the b that its pathways have collected (`b`, `amplitude`, so that `sum(amplitude * exp(-b D))` is `steady_state(..., D).signal`
  for every D), without enumerating pathways: every configuration order carries a histogram over b, a repetition moves
  that of `F_k` by its transverse b and that of `Z_k` by its longitudinal b (the exponents `EPGState.diffuse` uses, now one
  method, `_b_over_interval`, and relaxation one function, `_relaxation_factors`, shared by `relax`), the pulse mixes the
  histograms as it mixes numbers, and recovery enters at b = 0. A move by a b that is no multiple of the bin is split
  between the two bins around it, which keeps the amplitude and the first moment of b; the result states the second-order
  error that adds to `exp(-b D)` (`split_variance`, `bin_error`). What lies beyond `b_max` is returned (`beyond`, and
  `amplitude.sum() + beyond` is the signal at D = 0). The repetitions run until the change of the whole histogram over one
  is at most `tol` (stated with the number of repetitions; refused by name when not reached in `max_repetitions`), the
  orders are those `steady_state` takes at D = 0, and `b_of_one` gives a gradient that winds nothing itself (oscillating)
  its b per repetition across the field. Held against `steady_state` (flips 20, 90, 160 degrees, D from 0 to 1 um2/ms),
  against `enumerate_pathways` for four repetitions, against the stimulated echoes alone, against the derivative with
  respect to D at 0, and against a solved repetition that does not diffuse in its winding. The pathways by their waveform
  (the second half of the request) are not in this change.
- **`MatrixPore.steady_state` and `MatrixPore.periods`: the steady state of diffusion-weighted SSFP for water in a
  closed pore** (plane, cylinder, sphere). The configuration states' factor for diffusion is Gaussian and does not
  hold for water that cannot leave; here the pore's modes carry `M+`, its conjugate partner and `Mz`, the pulse
  mixes the three (`epg.rf_operator`), `M+` is multiplied over the interval by the pore's propagator of `signal`
  (now one `_propagator`, shared) with `exp(-TR/T2)`, `Mz` regrows in the uniform mode alone, and the steady state is
  one linear solve `(1 - A)^-1 b`. A pore stands somewhere in the voxel and the gradient's net area winds a phase
  over that place in every repetition: the result is the mean over `theta`, `M+` gaining `exp(i theta)` per
  repetition (24 values, one for a waveform without net area), with the share a finite `n_winding` could alias in
  measured and raised above `winding_tol`. The modes are chosen and checked by the pore's own rule and reported
  (`mode_info`, `target_error` 1e-6). `periods` gives the echo at every repetition on the way from the equilibrium.
  With the settings of Tendler et al. 2025 (doi:10.1038/s41598-025-87377-x, Fig. 8), cylinders of 0.5, 2, 5, 10 and
  30 um give 0.025701, 0.025653, 0.024720, 0.021131 and 0.011893. The signal equals `epg.steady_state` without
  diffusion for a narrow pore and with D = 0, approaches it for a wide plane, and is held against 30,000 molecules
  walked, turned and relaxed one by one (seeded, error stated, period by period in real and imaginary part, and with
  an oscillating gradient without net area).

- **`EPGState.diffuse` and `EPGState.move`, and `steady_state`.** Free Gaussian diffusion (`exp(-D q^2 m2)`) and
  whole-ensemble motion at a speed `v` (`exp(-i q v m1)`, sign in the docstring) over an interval, both from one
  reading of the interval (`q`, `dt`, `tau`: a gradient of length `tau` at its start winds the transverse states from
  `k` to `k + 1`; a ramp contributes `k^2 + k + 1/3` and `k + 1/2`). SI units. `steady_state` solves the periodic
  steady state of pulse-then-interval from the linear map over one TR (no repetition until it settles), picks the
  number of orders from the decay when not given, states it and the truncation on the result, and raises when the
  truncation exceeds `tol`. Held against free molecules walked one by one (rest, a jolt along and against the
  gradient, real and imaginary part per period) and against the hand-checked table of Tendler et al. 2020. The
  closed solution of Freed et al. 2001 is not implemented and is not used as a reference.

- **The matrix method measures mode truncation for cylinder and sphere waveforms.** The default angular and radial
  orders follow the waveform’s peak q and diffusion length and are checked at a larger basis.
  `target_error` controls the absolute tolerance and `return_info=True` reports both pairs and the measured
  change. An unaffordable calculation raises an error and an explicit pair above the tolerance warns.
  Turning waveforms use sparse exponential actions when dense propagation would be costly.

- **`matrix_restricted_signal` warns before a calculation estimated to take more than ten seconds.** The
  warning gives the state count, an approximate time, and the largest affordable truncation by state count
  within the selected orders. The time scales from one dense complex matrix exponential of 128 states, timed on
  the machine once per process (about 0.1 s, and only for a calculation of more than about a second); a fixed
  coefficient had announced 22, 57 and 22 s for calls that took 1, 3 and 3 s on four threads. The time counts the
  exponentials and matrix products; the first call at an `n_modes` also builds the mode matrices, which the process
  keeps (a cylinder at (20, 18): 12 s on one thread). Turning waveforms pay for each distinct nonzero gradient vector, with only
  the transverse component counted in a cylinder. The default truncation still follows the pore and the
  gradient. High-order sphere roots are bracketed above the angular turning point, and high-order sphere
  and cylinder position matrices use wall-scaled radial overlaps. High-frequency slab overlaps use exact
  cosine integrals.
- **`matrix_restricted_signal`: the default number of modes follows the pore and the gradient.** The fixed truncation of
  a turning waveform (sphere (6, 5), cylinder (12, 6)) was silently too small for a large pore at a strong gradient: a
  sphere of 20 um radius at 0.6 T/m, `D = 3 um^2/ms`, two lobes of 4 ms in 15 ms, gave 0.0178 for 0.00554 along
  one axis (a turning waveform of the same size: 0.00099 for 0.00035), and at 40 um 0.148 for 0.0023. Without `n_modes`
  a sphere or cylinder now takes the larger of the old count and `required_modes`: with `x = R / l_G`, the radius over
  the dephasing length `l_G = (D / (gamma g_max))^(1/3)` of the largest gradient, the angular order is
  `ceil(1.4 x + 0.6)` and the radial count `ceil(1.3 x)` (`dephasing_ratio` gives `x`). Over radius 2, 5, 10, 20 and
  40 um, `g_max` 0.05, 0.2 and 0.6 T/m, both shapes, a gradient along one line and one that turns in five steps, the
  absolute error against the converged signal is at most 9e-6 (line) and 3.6e-6 (turning) where the default is
  computed; it was up to 2.5e-2 (cylinder) and 1.5e-1 (sphere) before. The default of a projected one-axis waveform is
  the larger of (24, 18) and the rule too (the same table: (24, 18) was within 1e-6 everywhere in it, so nothing there
  changes). A default that would need more than 3000 states (a sphere of 40 um radius at 0.2 or 0.6 T/m: (16, 14),
  (22, 20)) is refused by name with the `n_modes` that would do; an `n_modes` you give is used as given, and one below
  the rule is warned about with the count that would do. Every case at the old counts (radius up to 10 um at 0.6 T/m, and
  smaller gradients) keeps its value bit for bit and its run time; no committed number moves. Cost: sphere turning at 20
  um and 0.6 T/m, (12, 10), 1690 states, takes about 270 s instead of 1 s (one dense matrix exponential per distinct
  gradient vector); the cylinder at 40 um and 0.6 T/m, (22, 20), 31 s instead of 0.2 s.
- `matrix_restricted_signal` accepts gradients that turn in a sphere or cylinder. A cylinder combines restricted
  diffusion across its cross-section with free diffusion along its axis.
- **New `dmipy_analytic.dde`: the DDE signal against the angle `psi` between the two blocks.** `gaussian_dde` and
  `dde_btensor` give `exp(-<B(psi), D>)` with the summed two-block b-tensor `b (n1 n1^T + n2 n2^T)` (exact, any mixing
  time: each block's q-area is zero, so there is no cross term). `restricted_dde` gives the signal of a cylinder
  (gradients across it) or a sphere from the one matrix-method propagator, with the pore's mode space completed and turned
  by `psi` (smaller default truncations, `DDE_MODES`). At `psi = 0` it equals the single-axis signal of the concatenated
  waveform (`matrix_restricted_signal`), at long mixing time the product of the two single-block signals (no modulation
  for an isotropic pore); the equivalence of `psi = 0` with a PGSE of doubled q-area is stated with its exact form in the
  module text (doubled `b`, not doubled q-area). The Gaussian forms have a JAX twin.
- **`watson_zonal_ratios` and `watson_sh`: correct above `kappa = 700`.** The two-term large-`kappa` expansion used
  there is not accurate just above 700 at high `l` (at `l = 48` it gave 0.160 for a ratio of 0.431, a 63 percent error
  at the float just above 700; 26 percent at `kappa = 1000`, 0.18 percent at 1e4). The ratios now come from the
  downward recurrence, rescaled as it runs (its start is `5 sqrt(kappa)` levels above the top level, where it was
  `3 sqrt(kappa)`, which lost 6e-10 at `kappa = 1e4`), up to `kappa = max(700, l_top (l_top + 1))` (`l_top` the highest
  order asked for: 700 up to `l_max = 24`, 2352 at 48) and from a 13-term series in `1/kappa` above it. Against a
  50-digit reference the worst relative error is 1.4e-14 for every `l <= l_max <= 48` and `kappa` in [0, 1e6], on both
  sides of the hand-over (the recurrence side; the series side is 1e-16 or better); at `l_max` 96 and 192 sampled
  points stay below 3.1e-14. Values up to 700 change by at most 3.1e-14 relative (the longer start; the worst error
  there falls from 2.9e-14 to 7.1e-15; checked on over 200 concentrations and `l_max` 2, 8, 16, 48); values above 700 change
  (the old ones were wrong by up to 63 percent).
- **`watson_zonal_ratios` and `watson_sh`: stable at high `l` and small `kappa`.** The upward recurrence lost accuracy
  there (a coefficient error of about 5e-3 at `kappa = 1`, `l = 24`, silently). The ratios now come from a downward
  (Miller) recurrence, accurate to rounding in relative terms for every `l <= 48` and `kappa` from 1e-8 to 700; above
  700 that change left the large-`kappa` form alone (see the entry above). The correction also affects low orders at
  low concentrations. The ratio at `kappa = 0.5`, `l = 8` changes by about 2.19e-7 relative to the old value.

## [3.1.0] - 2026-12-05

New forms only; no existing form changes its result. This release adds the one-dimensional Bloch-Torrey equation on
layers and membranes (with bound pools and a permeability that changes in time), a permeable pore in a finite shell,
two exchanging pools under any sampled waveform and the filter-exchange (FEXI) forms, water on the surface of a straight
tube and in the sheath between two coaxial circles, the periodic and the annulus pores of the matrix method, and the
Brownstein-Tarr series of two plates. Each new numpy form has a JAX twin except the permeable shell.

- **Outputs of existing forms: unchanged.** `MatrixPore.signal` (and with it `matrix_restricted_signal`,
  `matrix_restricted_batch` and the forms built on them) now runs through one shared propagation, which also takes the
  new `refocus` argument; for the same inputs its echoes are bit-identical to 3.0.0 (checked on the plane, cylinder and
  sphere under PGSE, a slew-limited trapezoid, an OGSE cosine and a random waveform, the exact and the split paths).
  The `fields` module states its susceptibility-tensor convention and its mapping to Wharton & Bowtell (2012): text
  only, no value changes.
- **A permeable pore in a finite shell** (`permeable_shell.PermeableShell`, `ShellSpec`, `reference`, `pgse_waveform`): the
  Bloch-Torrey equation with radial symmetry on a pore `r < R` (diffusivity `D_in`) inside a shell `R < r < R_out`
  (`D_out`, reflecting outer wall) for the sphere, the cylinder (uniform along its axis) and the slab, with the membrane
  condition `D m' = kappa [m]` (m/s) at `R`. The gradient along a fixed direction couples the angular harmonics (Legendre
  polynomials, `cos k phi`, or the even/odd parts) through a tridiagonal matrix, kept to a stated number; the radial
  problems are cell-centred finite volumes with the diffusion applied exactly in each harmonic's eigenbasis and the
  gradient exactly cell by cell (Strang split), second order in the cells and in the step. Outputs: the complex signal
  of each pool and their sum under PGSE or any piecewise-constant waveform with ideal 180s, the exchange matrix
  `P_ij(t)`, the slowest exchange rate and the mean residence time. `reference` refines until a requested tolerance, checks the
  observed order and returns every signal with its error bar. Checked against the matrix method (sphere, cylinder,
  annulus), the Gaussian-phase exponent, free diffusion at `kappa = inf`, the one-dimensional solver, the
  Brownstein-Tarr series of two layers, the closed-form residence times and the two-site kinetics at slow exchange.
- **Bound pools on the faces of a membrane** (`bloch_torrey.BlochTorrey1D(binding_reactivity=, dwell_time=,
  bound_R2=, bound_omega=, bound_start=)`, `signal(pool=)`): on each face of an interior edge a pool of spins bound to
  the surface, fed from the free water at the face at the reactivity `k_on` (m/s) and returned to it after an
  exponential dwell `tau_b`; a bound spin does not diffuse, and relaxes and precesses at its own `R2b` and `omega_b`.
  These are the Bloch-McConnell equations of a free and a bound pool with the exchange local to the faces
  (magnetization transfer at a membrane, or any surface-adsorbed state), the free pool's diffusion resolved. The pools
  join the finite-volume network at the face nodes; the exchange is reversible, so the operator is symmetrised by the
  equilibrium masses and the same eigenbasis and Strang split carry it. Checked against the exact series of a face
  with a bound pool (`D q tan(q a) = c_R + k_on (R2b - s) / (k_off + R2b - s)`; the even and odd parts of a membrane
  between equal layers, sealed and permeable, total and free water), the two-pool Bloch-McConnell exchange as diffusion
  outruns it (first order), conservation without relaxation and the fill from empty pools to equilibrium. The JAX
  twin carries the pools to rounding.
- **The water of a sheath** (`restricted.sheath`): the echo of water in the annulus between two coaxial circles of a
  straight tube, for the two models of myelin water. `annulus_signal`: water filling the annulus and diffusing in it
  (the matrix method of the annulus, `matrix_method.AnnulusPore`, on its Neumann modes of the Bessel functions of both
  kinds, `annulus_neumann_roots`, times free diffusion or the plate pore along the axis), for a gradient along one
  fixed direction across the axis (a turning one is refused by name). `lamellae_signal`: water confined to the
  lamellae (Canales-Rodriguez et al. 2026), the circular tube's echo averaged over lamellae evenly spaced in the radius
  by Gauss-Legendre quadrature, for any gradient. Checked against the roots' cross product (none missed), the modes'
  orthonormality and the annulus's exact second moment, its long-time narrow-pulse diffraction pattern (first order
  in `delta`), the circle as the sheath thins (second order) and the disk as the hole closes, the convergence in modes
  and nodes, the factorisation and the 180 as a conjugation. The JAX twins are held to the numpy forms in float64.
- **Two exchanging pools under any sampled waveform** (`exchange.karger_waveform`): the generalised Karger equation
  `dM/dt = (K - R(t) - |q(t)|^2 diag(D)) M` (Ning et al. 2018, Eq. 5) along an effective gradient, `T2` while transverse
  and `T1` while stored, each step the exponential of its two-term Magnus exponent in closed form (fourth order; exact
  without a gradient, without exchange or with equal diffusivities). Checked against the mixture of the pools, equal
  pools, an eighth-order ODE solution (the error falls 16-fold per halving) and the narrow-pulse limit.
- **Filter-exchange imaging** (`exchange.fexi_narrow_pulse`, `fexi_adc`, `fexi_signal`, `fexi_two_site`): the narrow-pulse
  double-encoding signal of two pools (Ning et al. 2018, Eq. 7); the AXR model `ADC'(t_m) = ADC_eq [1 - sigma exp(-AXR
  t_m)]` and its signal (Lasic et al. 2011; md-dmri `fexi11`), exact for two pools of equal `T1` at a small detection b
  whatever the blocks, with `AXR = k_12 + k_21`; and the short-block two-site values of `ADC_eq`, `sigma` and `AXR`. The
  JAX twins are held to the numpy forms in float64.
- **The one-dimensional Bloch-Torrey equation** (`bloch_torrey.BlochTorrey1D`): `dm/dt = D m'' - [R2(x) + i omega(x) +
  i gamma (G(t) + g0) x] m` on layers between two walls, with any number of membranes (`D m' = kappa [m]`, a surface
  relaxivity on their faces), Robin walls, `R2` and `omega` per layer, a background gradient `g0` and the 180 as a
  conjugation; cell-centred finite volumes, the diffusion half-steps in the eigenbasis of the symmetrised operator and
  the potential applied exactly (a Strang split), second order in the cells and the step. Checked against the matrix
  method (a sealed and an absent membrane), the Brownstein-Tarr series (Robin walls; a membrane between equal layers),
  the two-site Karger limit and the Airy decay rate of the localisation regime next to a wall. The JAX twin runs the
  same steps.
- **A permeability that changes in time** (`BlochTorrey1D(permeability=, permeability_breakpoints=)`): piecewise
  constant, every interior edge taking its next permeability at each breakpoint. The operator of each interval is built
  once, and at a breakpoint (on a step boundary; one inside a step is refused) the state is carried into the next
  interval's eigenbasis, so the restart is exact. Checked against the Brownstein-Tarr series of two equal layers
  restarted on the new Robin modes at the breakpoint (the membrane opened, sealed, and changed tenfold). The JAX twin
  carries the state at breakpoints on whole steps of the waveform.
- **The Brownstein-Tarr series of two plates** (`relaxation.surface_relaxation_plane`, `relaxation.plane_robin_roots`):
  the exact eigenmode series of the magnetisation between plates with surface relaxivity, for every `rho a / D`.
- **Diffusion on the surface of a straight tube** (`restricted.surface`): the echo of water confined to the surface of a
  circular tube, the model of myelin water in the aqueous gaps between the lamellae (Canales-Rodriguez et al. 2026,
  Phys. Med. Biol. 71:215006), and of a tube of any closed outline (a polygon through given points), for any
  piecewise-constant gradient waveform. The surface is flat, so the signal is the product of the outline's matrix method
  across the axis and free diffusion (or the plate pore of a capped tube) along it. The circle's truncation order
  follows a proved bound; `pgse_waveform` builds the trapezoidal PGSE as played. The JAX twin propagates step by step.
- **The periodic pore** (`matrix_method.PeriodicPore`, `matrix_method.polygon_fourier`): the closed curve walked along
  its arc length, its coupling the exact Fourier coefficients of a polygon's coordinates.
- **The 180 as a conjugation**: `MatrixPore.signal` and the periodic pore take the waveform as played with `refocus`,
  the steps before which an ideal 180 conjugates the magnetisation; the effective waveform gives the same echo,
  conjugated after an odd number of 180s. One propagation serves every pore; `MatrixPore`'s echoes are unchanged.

## [3.0.0] - 2026-11-02

dmipy-analytic holds the closed and semi-closed forms of the diffusion-MRI signal for special cases, and the physical
constants of the dmipy packages. It is the bottom layer of the stack and the one copy the other packages import:
[dmipy-fit](https://github.com/dmrai-lab/dmipy-fit) fits these forms, and
[dmipy-replay](https://github.com/dmrai-lab/dmipy-replay) and [dmipy-sim](https://github.com/dmrai-lab/dmipy-sim) use the
ones their engines need.

- **The forms, by module.**
  - `constants`: the proton gyromagnetic ratio `GAMMA` (rad/(s T)) and `GAMMA_BAR` (Hz/T), and `MU0`.
  - `harmonics`: the orthonormal real spherical-harmonic basis, its compact layout and its rotation matrices.
  - `orientation`: the Watson and Bingham kernels and their exact harmonic coefficients.
  - `gaussian`: free diffusion, the stick, the zeppelin and the tensor under a b-value or a b-tensor, the
    time-dependent zeppelin and the powder averages.
  - `restricted`: the plane, the cylinder and the sphere pore, by the eigenmode (matrix) method for any sampled gradient
    waveform and in closed form (the short-gradient-pulse limit, the Gaussian-phase approximation, the capped cylinder).
  - `exchange`: the Karger model, its exchange generator, and the spin-echo and stimulated-echo propagators with finite
    pulses.
  - `relaxation`: transverse and longitudinal decay, surface relaxation and the surface-to-volume ratios, and the
    exchange of magnetization between a free and a bound pool (Bloch-McConnell, the Z-spectrum).
  - `epg`: extended phase graphs, the coherence pathways of a schedule of pulses and windings.
  - `fields`: the fields of simple shapes of susceptibility (the hollow cylinder, infinite and as a segment) and of a
    current segment.
- **NumPy definitions, JAX twins.** The NumPy float64 form is the definition. `dmipy_analytic.jax.<module>.<form>` is the
  same form with the same arguments in `jax.numpy` for `jit`, `grad` and `vmap` (`gaussian`, `restricted`, `exchange`,
  `relaxation`, `fields`), held to its definition by a test at a tolerance derived from the float32 rounding of its
  operations. The sphere's Callaghan series has no twin. The zeppelin's powder average
  (`gaussian.zeppelin_powder_average`) covers the prolate, the spherical and the oblate tensor: where JAX has no `erfi`,
  the oblate average is a Gauss-Legendre rule of 58 nodes with a proved bound, 2^-53 relative for
  b (D_perp - D_par) <= 64, and the twin returns NaN beyond.
- **NumPy at import.** `import dmipy_analytic` needs NumPy alone. A form that needs a special function imports SciPy inside
  the function (the `special` extra), and the twins need the `jax` extra; a call whose extra is missing is refused with its
  `pip install` spelling.
- **Sources.** Each form states its assumptions and its source: the paper and, where the equation number was checked
  against the paper's text, the equation; where it was not, the paper alone. Each is tested against an independent route
  where one exists (quadrature, the numerical Fourier transform of the pore, the spectral sum of its modes, the matrix
  method at small gradients; CODATA for the constants; DIPY, as an oracle only, for the harmonic basis).
- **Requires** Python >= 3.10 and NumPy >= 2.0; the extras `special` (SciPy >= 1.11) and `jax` (JAX >= 0.6.2). It depends
  on no other dmipy package.
- **Licence** Apache-2.0.
