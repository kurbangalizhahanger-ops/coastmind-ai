# CoastMind AI: 2-minute presentation (about 280 words)

**[0:00 – Problem]**
Every port fights the sea floor. Currents carry sand, waves stir it up, and it settles in the
deep channels that ships need. Ports spend heavily on dredging, often only after a survey shows
the channel is already too shallow. I wanted to know: can a computer model predict *where* the
seabed will rise early enough to plan dredging?

**[0:25 – What I built]**
CoastMind AI is a digital twin of a hypothetical sandy-coast port. First, I wrote a shallow-water
solver in Python: a finite-volume method that conserves water exactly and passes analytical
tests such as the dam break. Second, a sediment model calculates bed shear stress from currents
and waves, the sand transport rate, and the new seabed through the Exner equation. Third, I ran
56 scenarios and trained machine-learning models to predict seabed change up to 1.7 days ahead.

**[0:55 – The honest result]**
The most interesting result was that a simple physics extrapolation beat both Random Forest and
XGBoost. The best model was a *hybrid*: physics first, with the AI learning only the
correction. It cut the error in the channel by about 40 %.

**[1:15 – Decision support]**
I then used the predictions in an optimisation model that plans dredging within capacity,
budget and an environmental exclusion zone. Forecast-based plans left less unmet depth than a
simple threshold rule. I don't claim cost savings, because the costs are hypothetical.

**[1:35 – Limits and next step]**
All data are synthetic, so the model is verified but not yet validated against a real port. The
next step is real bathymetric surveys and current measurements.

**[1:50 – Close]**
Everything is visible in a 3D browser twin. This project is why I want to study Port, Waterway
and Coastal Engineering: to turn these models into tools that work on real coasts.
