# Additional fixed-model liquid diagnostic

This exploratory follow-up was specified after static validation. Its purpose is to test whether the preselected hybrid produces a similar local liquid structure to the proposal model. It cannot qualify experimental accuracy or drive model selection.

Use the actual 20 ps terminal coordinates and momenta of each of the three existing proposal trajectories. Use identical input bytes per seed for FP64 hybrid and MACE-MPA-0. Run 12 ps in LAMMPS NVT with a 1 fs step and a 1150 K Nosé–Hoover thermostat, damping time 100 fs. Exclude 2 ps and summarize two consecutive 5 ps blocks of 100 observations spaced by 50 fs. Keep every seed, including any failure.

Use the existing liquid diagnostics for order, neighbor exchange, temperatures, coordination at 3.15 Å, fraction of Cl shared between Mg, partial RDFs and displacement. Verify initial and final forces with separately rebuilt neighbors, and monitor minimum distance and the induced-response residual. Apply the original liquid screen (temperature within 15%, exchange above 0.35, order below 0.4, both species MSD above 2 Å²) and the stricter 1.4 Å minimum throughout. Report differences per replica. Frames within a trajectory are correlated. These small cells and short trajectories do not establish diffusion, conductivity or finite-size convergence. No additional labels or fits.
