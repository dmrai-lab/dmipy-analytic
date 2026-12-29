"""Diffusion restricted by the impermeable walls of a simple pore: the plane (two parallel plates), the cylinder and
the sphere, and diffusion confined to the surface of a straight tube. :mod:`~dmipy_analytic.restricted.matrix_method`
gives the signal of any sampled gradient waveform from the pore's eigenmodes (and from the Fourier modes of a closed
curve); :mod:`~dmipy_analytic.restricted.plane`, :mod:`~dmipy_analytic.restricted.cylinder` and
:mod:`~dmipy_analytic.restricted.sphere` hold the closed forms of the special cases (the short-gradient-pulse limit,
the Gaussian-phase approximation); :mod:`~dmipy_analytic.restricted.surface` holds the surface of a circular tube and
of a tube of any closed outline, and :mod:`~dmipy_analytic.restricted.sheath` the water of a sheath between two coaxial
circles (the annulus, :class:`~dmipy_analytic.restricted.matrix_method.AnnulusPore`, and the lamellae).
:mod:`~dmipy_analytic.restricted.ellipsoid` holds the closed ellipsoid with three free half axes, in polynomials instead of
eigenmodes. A pore's size is its diameter, or the plates' separation, in metres (the ellipsoid's are its half axes); an outline
is its points, in metres."""
