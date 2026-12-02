# LinkedIn post (draft)

🌊 **CoastMind AI: my independent coastal engineering research project**

Shipping channels slowly fill with sand. Currents carry it, waves stir it up, and it settles
exactly where ports have dredged deep water for ships. Keeping channels deep is a constant
engineering cost, so knowing *where* the seabed will rise next is valuable.

Over the past months I built a small digital twin of a **hypothetical** port to explore this:

🔹 **Hydrodynamics:** a 2D shallow-water solver in Python (finite-volume, well-balanced,
wetting/drying). It conserves water to round-off and matches analytical tests such as the dam break.
🔹 **Sediment transport:** bed shear stress from waves + currents (Soulsby), Soulsby–van Rijn
sand transport and the Exner equation to update the seabed.
🔹 **AI prediction:** Random Forest, XGBoost, an LSTM and physics-informed hybrids, trained on
56 simulated scenarios and tested on scenarios they never saw.
🔹 **Dredging decision support:** a linear programme that plans dredging under capacity,
budget and environmental constraints.
🔹 **3D digital twin:** Three.js in the browser, driven only by exported model data.

📊 **What I measured (synthetic data):**
• A simple physics extrapolation beat both pure ML models. Lesson: always test against a strong baseline.
• A hybrid model (physics + ML correction) was best: 0.6 cm vs 1.0 cm RMSE for channel bed change on held-out scenarios.
• Forecast-based dredging plans left less unmet depth than a threshold rule (≈11,200 vs 15,700 m³ on average).
  I do not claim cost savings: the costs are hypothetical.

⚠️ **Limitations:** the port and data are synthetic. The model is verified but not validated
against field measurements, and it is not a professional tool like Delft3D.

🎓 What I learned: why conservation matters in numerical schemes, how instabilities reveal
missing physics, and why honest baselines matter more than complex models.

I hope to study **Port, Waterway and Coastal Engineering** next.

💻 Code: https://github.com/kurbangalizhahanger-ops/coastmind-ai
🌐 Live demo: https://kurbangalizhahanger-ops.github.io/coastmind-ai/

Built with help from AI tools (Claude) for code and explanations.

#CoastalEngineering #Hydrodynamics #SedimentTransport #MachineLearning #DigitalTwin #Ports
