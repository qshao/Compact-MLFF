# Smoothness and physical behavior between labels

A finite set of energies and forces cannot rule out extra minima, sharp ripples or unphysical attraction elsewhere. This is a design and validation plan for the water models. It describes checks beyond the completed [timing and training trials](RICH.md).

## Current protections and gaps

* The hybrid computes forces as the negative gradient of one scalar energy. Its [energy experts](hybrid.py) are mixed continuously before differentiation, including derivatives of the gates. The local radial taper vanishes with its first two derivatives at the cutoff. The [bond switches](bonding.py) use quintic interpolation.
* The squared positive-part penalties in [bonding.py](bonding.py) and [rich_water.py](rich_water.py) are continuously differentiable but can have a jump in second derivative at zero. For future fits, use a twice continuously differentiable transition, such as a positive cubic near onset joined smoothly to the existing penalty. Check the composite energy after the change.
* The six-node PME interpolation changes stencil at grid boundaries. Agreement of the native kernel with the reference at sampled coordinates does not bound force jumps across those boundaries. Test both paths directly. If a jump persists as the displacement shrinks, investigate a smoother assignment and a consistent reciprocal-space influence function.
* Unit vectors divide by distance. The graph and MD safety checks reject extreme contacts below 0.35 Å. A rejected input is outside the modeled domain. The hybrid has a Morse-like O–H term and no guaranteed all-pair repulsive core. Consider smooth short-range repulsion for each species pair joined below the ordinary bonding region and fit the residual energy around it.

## Qualification plan

1. Sweep one local coordinate at a time through bond stretches, bends, donor–acceptor approach, proton sharing and repulsive contacts. Include translations through mesh planes, cutoff crossings, wrapping and neighbor-list rebuilds. Compare fresh and cached neighbor lists on identical coordinates. Track energies, projected forces and their slopes on both sides. Examine the largest discrepancies and any new stationary points.
2. For unit displacement direction u, compare the central difference of E(R ± hu) to −F(R)·u. Also measure the difference in force on the two sides as h is halved. A continuous force should approach the same limit. Repeat in FP64 at several scales until roundoff dominates. A derivative check can pass on a spurious yet smooth well.
3. Use cheap model evaluations to locate suspect intervals. Request sparse independent single-point references at the center and endpoints of selected intervals. The difference of endpoint forces divided by −2h estimates a directional Hessian action. Fit those differences where reliable. Avoid a blanket penalty on large curvature, since a physical O–H stretch is stiff. This adds training work without extra inference channels.
4. Run NVE on independent starting boxes at several time steps, including half the deployment time step. Report drift per atom per time, worst single-step jumps, minimum separations and recovery after perturbations. Inspect failures that survive step refinement. Energy conservation alone does not exclude an incorrect smooth potential. Compare to reference scans as well.

The cached response used in training preserves first derivatives at a stored geometry only. Recompute full PME at displaced coordinates. The custom CUDA moment kernel supports first derivatives only. Use the reference implementation for higher derivatives. No global smoothness guarantee or production stability claim follows from the current tests.

See [Fu et al., ICML 2025](https://proceedings.mlr.press/v267/fu25h.html) for the motivation to evaluate energy conservation alongside pointwise errors.
