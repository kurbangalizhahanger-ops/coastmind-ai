# Interview preparation: CoastMind AI

Each answer explains *why*, not just *what*. Numbers refer to this project's saved results.
If you are asked something you don't know, say so and explain how you would find out.
That is a strength in an engineering interview.

## A. Coastal engineering

**1. What is coastal erosion?**
The net loss of sediment from part of the coast or seabed. Erosion happens where more sand
leaves an area than arrives. In terms of the Exner equation, the transport increases in the
flow direction (∇·q > 0), so the bed must go down. It is not just "waves hitting the beach":
it is a *gradient* in transport. In my model the downstream edge of the channel eroded
because the flow sped up again as it left the deep channel.

**2. What is sediment transport?**
The movement of grains by water. Grains start moving when the bed shear stress exceeds a
critical value (the Shields threshold). They then roll and hop near the bed (bed load) or
are lifted into the water column by turbulence (suspended load). The rate grows strongly,
non-linearly, with velocity; in the Soulsby–van Rijn formula it scales with
(U_stir − U_cr)^2.4.

**3. What causes deposition?**
Transport capacity falling along the flow path. When the current slows, it can carry less
sand, so the excess settles. That happens where water deepens (dredged channels), where flow
is blocked (updrift of breakwaters) or sheltered (harbour basins). In my S4 scenario the
upstream side of the channel and the area in front of the west breakwater received most
deposition. In S1–S6, navigation-area deposition ranged from 0 m³ to 221 000 m³ over 5 days.

**4. What is bathymetry?**
The shape and depth of the seabed: underwater topography. It must always be given with a
**vertical datum** (what "zero" means: mean sea level, chart datum…). Mixing datums can
create errors of a metre or more, which is why my code refuses to combine datasets unless a
documented offset exists.

**5. Why do navigation channels require dredging?**
A channel is an artificial trench in a seabed that is in rough equilibrium with the waves and
currents. Nature tends to fill it: flow slows down over the deeper section, so sand settles
there. Ships need a guaranteed depth (draught plus under-keel clearance), so the lost depth
must be removed regularly.

## B. Hydrodynamics

**6. What are the shallow-water equations?**
Depth-averaged versions of mass and momentum conservation. They are valid when the horizontal
scale (kilometres) is much larger than the depth (metres), so pressure is hydrostatic and
vertical velocity is small. They predict water depth h and depth-averaged velocities u, v.
They cannot describe vertical flow structure or short waves.

**7. What is continuity?**
Conservation of water mass: ∂h/∂t + ∇·(hU) = 0. Water level in a cell rises only if more
water flows in than out. My finite-volume scheme uses the same flux on both sides of each
face, so total volume changes only through the boundaries. The measured error was below
6·10⁻⁸ m³ in 57 million m³, which is round-off.

**8. What is momentum conservation?**
Newton's second law per unit area: the change in momentum equals the pressure-gradient
force (water surface slope), bed slope, friction, wind stress and the momentum carried by the
flow. For example, a sloping water surface accelerates water downhill.

**9. What is bottom friction?**
Resistance from the bed that slows the flow. I use Manning's formula, τ = ρ g n² |U|U / h^{1/3}.
Friction matters more in shallow water (the h^{1/3} term). I integrate it implicitly
because explicit friction can become unstable, and can even reverse the flow, in very shallow cells.

**10. What is the CFL condition?**
In an explicit scheme, information must not travel further than one cell in one time step.
Shallow-water waves travel at √(gh) ≈ 11.7 m/s in 14 m of water, so with 50 m cells
Δt ≲ 0.45·50/(11.7 + |u|) ≈ 1 s. A larger step makes the solution blow up. I tested CFL 0.2,
0.3 and 0.45: the deposition result did not change, so the time step is not a source of error.

## C. Sediment transport

**11. What is bed load?**
Grains rolling, sliding and hopping in a thin layer near the bed. It reacts almost instantly
to the local shear stress. Meyer-Peter–Müller is a classic bed-load formula.

**12. What is suspended load?**
Grains lifted by turbulence and carried within the water column. Fine sand takes time to
settle (w_s ≈ 2.5 cm/s for 0.2 mm sand), so it can travel far and lag behind the flow. My
default formula includes suspended load but assumes it adapts instantly (local equilibrium),
which is a known limitation. An optional advection model is included.

**13. What is bed shear stress?**
The drag force per unit area that the flow exerts on the bed [Pa]. It is what actually
moves grains. Waves add strong but short oscillating stress near the bed, so waves *stir*
the sand and currents *carry* it. I combine both with Soulsby's formula
τ_max = √((τ_m + τ_w cos φ)² + (τ_w sin φ)²).

**14. What is the Exner equation?**
Sediment mass conservation for the bed: (1−p) ∂z_b/∂t + ∇·q = 0. If more sand enters a cell
than leaves, the bed rises. It links transport (from hydrodynamics) to morphology (bed change).

**15. What is sediment porosity?**
The fraction of the bed volume that is pore space (p ≈ 0.4 for sand). One cubic metre of
transported grains builds 1/(1−0.4) ≈ 1.67 m³ of bed. That is why (1−p) appears in Exner.

## D. Artificial intelligence

**16. Why use Random Forest?**
Sediment transport has thresholds and strong non-linearity. Trees can represent "no
transport below θ_cr, rapid growth above" without me specifying the formula. A forest also
averages many trees (less over-fitting) and the spread between trees gives a rough
uncertainty indicator. In my tests that interval covered 98.9 % instead of 95 %, so it is not
calibrated.

**17. What is XGBoost?**
Gradient boosting: trees are added one by one, each fitting the errors of the previous ones,
with a small learning rate and early stopping on validation data. It is often very accurate on
tabular data. In my project it had the best validation score but the worst test score among
the tree models: it extrapolated badly to stronger conditions. That taught me not to trust
validation alone.

**18. What is a baseline?**
The simplest reasonable predictor a model must beat to be useful. Persistence (no change) is
mandatory. I also used a *physics* baseline: extrapolate today's transport divergence with
Exner. It turned out to beat both pure ML models, and I report that result rather than hide it.

**19. What is overfitting?**
When a model memorises training data, including noise, and fails on new cases. Signs: very
low training error but much higher test error. I controlled it with held-out scenarios,
tree-depth tuning on validation data (RF depth 6→24 lowered validation RMSE from 0.0067 to
0.0034 m and then levelled off) and early stopping for XGBoost.

**20. How do you prevent data leakage?**
Neighbouring cells and consecutive times in one simulation are almost identical. A random
row split would put near-copies in training and test, and the scores would look unrealistically
good. I split by **entire scenario**, and kept a second test set with currents outside the
training range. All inputs come from the present and past snapshots; only the target uses the future.

## E. Engineering research

**21. How did you validate the model?**
Precisely: I *verified* it. I compared it with analytical solutions (dam break, wind set-up,
normal flow), tested conservation, the lake at rest and convergence. I did **not** validate it
against reality, because I had no field data. Validation would require surveys before and after
a known period plus measured currents and waves.

**22. What are its limitations?**
First-order accuracy and no grid convergence yet (deposition −26 % from 60 to 120 cells);
parametric waves; equilibrium sand transport only; MORFAC; a hypothetical port; costs not real;
and the ML learns the simulator's assumptions, including its errors.

**23. How would you improve the solver?**
Second-order MUSCL reconstruction with slope limiters and Runge–Kutta time stepping, then a
spectral wave model (for refraction, diffraction and breaking with radiation stress),
non-equilibrium suspended transport, and a finer or unstructured mesh in the channel.

**24. How would you adapt it to a real port?**
Get multibeam bathymetry with its datum; tide, current and wave data (tide gauges, ADCP,
buoys, Copernicus reanalyses); sediment samples for d50. Calibrate n and the transport
coefficient on one survey period, validate on a different period, then retrain the ML on
simulations of that site and test it on later surveys.

**25. How reliable are the AI predictions?**
Reliable relative to the simulator for short horizons in familiar conditions (hybrid RF, 0.6 cm
RMSE in the channel). Less reliable for storms and stronger currents (OOD RMSE about 3× larger).
Unknown for real ports. I would only use them as decision support, with a safety margin, never
to certify depth.

## F. Extra questions

**26. Why finite volumes and not finite differences?**
Finite volumes balance fluxes between cells, so mass is conserved exactly, even with shocks
or wetting fronts. For sediment this matters: a scheme that invents sand would produce false
deposition.

**27. What is "well-balanced" and why does it matter?**
A still lake on an uneven bed must stay still. Naive schemes create false currents from
truncation errors in the bed-slope term, and these would move sediment. The hydrostatic
reconstruction keeps the lake at rest to 10⁻¹⁵ m/s.

**28. What is MORFAC and is it valid?**
It multiplies bed change so that hours of flow represent days of morphology. It works when the
bed changes much more slowly than the flow and forcing is steady. It is risky for storms.
I used 20, and the bed change per step stayed below 0.0005 m.

**29. What is the difference between water depth and charted depth?**
Water depth h = η − z_b changes with the tide. Charted depth is measured from a fixed low
reference (chart datum), so a ship always has at least that depth. Navigation requirements
are therefore checked against charted depth.

**30. Why did the hybrid model work best?**
The physics term already captures the first-order behaviour. The ML only needs to learn the
correction: how bed change feeds back on the flow, changing forcing and non-linearity over the
horizon. That correction is smaller and easier to learn than the whole signal.

**31. Did the AI save money?**
I cannot claim that. It reduced the remaining shortfall compared with a threshold rule
(11 200 vs 15 700 m³ on average), but with my hypothetical costs, purely reactive dredging was
cheapest because ship delays were not costed. Real savings would need real costs and port data.

**32. What did you find hardest?**
Numerical stability of the bed. Sand entering dry beach cells created unbounded spikes, and
depth-limited waves caused a checkerboard instability. Finding the physical reasons and fixing
them, by blocking dry faces and smoothing the depth seen by waves, taught me more than any
equation.

**33. What role did AI tools play?**
I directed the project and used Claude to help write code and explanations. I checked results
by running the tests and benchmarks, and I can explain every equation and design decision
in the code.
