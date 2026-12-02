"""Create the five tutorial notebooks in notebooks/ (and optionally execute them).

    python scripts/build_notebooks.py            # write notebooks
    python scripts/build_notebooks.py --execute  # write and run them (stores outputs)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"

SETUP = r'''# --- Setup: works in Google Colab and locally -------------------------------------
import os, sys
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    # Replace <your-username> with the GitHub account that hosts the repository.
    !git clone -q https://github.com/<your-username>/coastmind-ai.git
    %cd coastmind-ai
    !pip install -q -r requirements.txt
    !pip install -q -e .
else:
    # running from notebooks/ inside the repository
    if os.path.basename(os.getcwd()) == "notebooks":
        os.chdir("..")
    sys.path.insert(0, os.path.abspath("src"))
import numpy as np, matplotlib.pyplot as plt
np.random.seed(0)   # all project code also uses explicit seeds
from coastmind.config import load_all_configs
cfgs = load_all_configs()
print("Working directory:", os.getcwd())'''


def nb(title: str, intro: str, cells: list[tuple[str, str]]) -> nbf.NotebookNode:
    n = nbf.v4.new_notebook()
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    n.cells = [nbf.v4.new_markdown_cell(f"# {title}\n\n{intro}\n\n*Data in this project are synthetic model "
                                        "output for a hypothetical port.*"),
               nbf.v4.new_code_cell(SETUP)]
    for kind, src in cells:
        n.cells.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
    return n


NOTEBOOKS = {
    "01_data_exploration.ipynb": nb(
        "01 - Data exploration: grid, bathymetry and datums",
        "We build the computational grid and the hypothetical port, then test the import of an external raster.",
        [
            ("md", "## 1. Grid and hypothetical port\nThe grid is 60 x 60 cells of 50 m. "
                   "`build_hypothetical_port` returns the bed elevation z_b (m, positive up) and masks."),
            ("code", "from coastmind.physics.grid import Grid\nfrom coastmind.physics.bathymetry import build_hypothetical_port\n"
                     "grid = Grid.from_config(cfgs['domain'])\nport = build_hypothetical_port(grid, cfgs['domain'])\n"
                     "print(grid.shape, 'cells, area per cell', grid.cell_area, 'm2')\n"
                     "print({k: int(v.sum()) for k, v in port.masks.items()})"),
            ("code", "fig, ax = plt.subplots(figsize=(6,5))\nz = np.where(port.solid, np.nan, port.z_b)\n"
                     "im = ax.pcolormesh(grid.x_centers/1000, grid.y_centers/1000, z, cmap='viridis', shading='nearest')\n"
                     "ax.contour(grid.x_centers/1000, grid.y_centers/1000, port.navigation, [0.5], colors='w')\n"
                     "plt.colorbar(im, label='z_b [m, MSL]'); ax.set_aspect('equal'); ax.set_xlabel('x [km]'); ax.set_ylabel('y [km]')\n"
                     "ax.set_title('Initial bathymetry (grey = land/breakwater)'); plt.show()"),
            ("md", "## 2. Importing external bathymetry safely\nThe sample raster is **fabricated** and has a data gap. "
                   "Its vertical datum must be compatible with the model datum before it can be used."),
            ("code", "from coastmind.data.bathymetry import read_esri_ascii, to_model_grid\n"
                     "from coastmind.data.metadata import BathymetryMetadata, DatumRegistry\n"
                     "r = read_esri_ascii('data/bathymetry/sample_synthetic_survey.asc')\n"
                     "meta = BathymetryMetadata.from_json('data/bathymetry/sample_synthetic_survey.meta.json')\n"
                     "print('missing cells in raster:', int(np.isnan(r.z).sum()))\n"
                     "g_small = Grid(nx=20, ny=15, dx=20, dy=20)\n"
                     "zb, extrapolated = to_model_grid(r, meta, g_small, DatumRegistry())\n"
                     "print('model grid filled:', np.isfinite(zb).all(), '| extrapolated cells:', int(extrapolated.sum()))"),
            ("code", "# A dataset on a different datum is refused unless a documented offset exists\n"
                     "meta_lat = BathymetryMetadata('x', 'test', 'synthetic', 'LOCAL', 'LAT')\n"
                     "try:\n    to_model_grid(r, meta_lat, g_small, DatumRegistry())\nexcept ValueError as e:\n    print('Refused:', e)"),
            ("md", "## 3. Dataset parameters (if the dataset has been generated)"),
            ("code", "import pandas as pd\nfrom pathlib import Path\np = Path('data/metadata/dataset_scenarios.csv')\n"
                     "if p.exists():\n    df = pd.read_csv(p)\n    display(df[['scenario_id','current_speed_ms','wave_height_m','wind_speed_ms','d50_m']].describe().round(3))\n"
                     "else:\n    print('Run scripts/generate_dataset.py first')"),
        ]),
    "02_hydrodynamics.ipynb": nb(
        "02 - Hydrodynamics: shallow-water solver",
        "Verification against an analytical dam break, then a coarse port simulation.",
        [
            ("md", "## 1. Dam break on a dry bed (Ritter's analytical solution)\n"
                   "h(x,t) = (2 c0 - x/t)^2 / (9 g) between the rarefaction edges, c0 = sqrt(g h0)."),
            ("code", "from coastmind.physics.grid import Grid\nfrom coastmind.physics.boundaries import BoundarySet\n"
                     "from coastmind.physics.solver import HydrodynamicSolver, SolverSettings\nfrom coastmind.physics.state import HydroState\n"
                     "g = Grid(nx=200, ny=3, dx=1.0, dy=1.0); X, _ = g.meshgrid()\n"
                     "st = HydroState(np.where(X < 100, 1.0, 0.0), np.zeros(g.shape), np.zeros(g.shape))\n"
                     "s = HydrodynamicSolver(g, np.zeros(g.shape), np.zeros(g.shape, bool), BoundarySet.closed(), SolverSettings(manning_n=0, h_dry=1e-6))\n"
                     "s.initialize(st); s.run(10.0)\nc0 = np.sqrt(9.81); xi = (g.x_centers-100)/10\n"
                     "exact = np.where(xi <= -c0, 1, np.where(xi >= 2*c0, 0, (2*c0 - xi)**2/(9*9.81)))\n"
                     "plt.plot(g.x_centers, exact, 'k', label='analytical'); plt.plot(g.x_centers, s.state.h[1], '--', label='model')\n"
                     "plt.xlabel('x [m]'); plt.ylabel('h [m]'); plt.legend(); plt.show()\n"
                     "print('L1 error [m]:', np.abs(s.state.h[1]-exact).mean(), '| mass error [m3]:', s.mass_balance_error())"),
            ("md", "## 2. Coarse port run (S3 forcing, 30 x 30 cells, hydrodynamics only)\n"
                   "The CFL condition sets the time step: dt = CFL / max((|u|+sqrt(gh))/dx + (|v|+sqrt(gh))/dy)."),
            ("code", "from coastmind.experiments.scenarios import named_scenarios\nfrom coastmind.experiments.runner import run_scenario\n"
                     "sc = named_scenarios(cfgs['scenarios'])['S3']\n"
                     "ds = run_scenario(sc, None, cfgs, nx=30, duration_s=5400, spinup_s=3600, output_interval_s=900, morphology=False)\n"
                     "k = -1; sp = np.hypot(ds.u[k], ds.v[k])\n"
                     "plt.pcolormesh(ds.x/1000, ds.y/1000, np.where(ds.mask_solid, np.nan, sp), shading='nearest'); plt.colorbar(label='|U| [m/s]')\n"
                     "plt.quiver(ds.x/1000, ds.y/1000, ds.u[k], ds.v[k], color='w'); plt.gca().set_aspect('equal'); plt.title('Current, t = 1.5 h'); plt.show()\n"
                     "print('steps:', ds.attrs['n_steps'], '| dt range [s]:', round(ds.attrs['dt_min_s'],3), '-', round(ds.attrs['dt_max_s'],3),\n"
                     "      '| water mass error [m3]:', float(ds.water_mass_error[-1]))"),
        ]),
    "03_sediment_transport.ipynb": nb(
        "03 - Sediment transport and seabed evolution",
        "Sediment properties, transport formulas and a coupled morphodynamic run.",
        [
            ("code", "from coastmind.sediment.properties import SedimentProperties\n"
                     "for d in (1.5e-4, 2e-4, 3e-4, 4.5e-4):\n"
                     "    s = SedimentProperties(d50=d, d90=2*d)\n"
                     "    print(f'd50={d*1e3:.2f} mm  D*={s.d_star:.2f}  theta_cr={s.theta_cr:.4f}  tau_cr={s.tau_cr:.3f} Pa  ws={s.settling_velocity*100:.2f} cm/s')"),
            ("md", "## Transport rate vs current speed\nSoulsby-van Rijn (sand, waves + current, total load) and MPM/Wong-Parker (bed load only)."),
            ("code", "from coastmind.sediment.transport import soulsby_van_rijn, mpm_wong_parker\n"
                     "from coastmind.sediment.shear_stress import current_shear_stress\n"
                     "sed = SedimentProperties(); U = np.linspace(0, 1.5, 61); h = np.full_like(U, 8.0)\n"
                     "q_svr = soulsby_van_rijn(h, U, np.zeros_like(U), sed)\nq_svr_w = soulsby_van_rijn(h, U, np.full_like(U, 0.3), sed)\n"
                     "q_mpm = mpm_wong_parker(sed.shields(current_shear_stress(h, U, sed.z0_grain, 1025)), sed)\n"
                     "plt.semilogy(U, q_svr+1e-12, label='SvR, no waves'); plt.semilogy(U, q_svr_w+1e-12, label='SvR, U_rms = 0.3 m/s')\n"
                     "plt.semilogy(U, q_mpm+1e-12, label='MPM-Wong-Parker (bed load)'); plt.ylim(1e-8, 1e-2)\n"
                     "plt.xlabel('depth-averaged current [m/s]'); plt.ylabel('q [m2/s]'); plt.legend(); plt.show()"),
            ("md", "## Coupled run: flow -> stress -> transport -> Exner -> bed (S4, 30 x 30, MORFAC 20)"),
            ("code", "from coastmind.experiments.scenarios import named_scenarios\nfrom coastmind.experiments.runner import run_scenario\n"
                     "sc = named_scenarios(cfgs['scenarios'])['S4']\n"
                     "ds = run_scenario(sc, None, cfgs, nx=30, duration_s=3600+3*3600, output_interval_s=1800)\n"
                     "dz = (ds.z_b[-1] - ds.z_b_initial).values; lim = np.nanpercentile(np.abs(dz), 99)\n"
                     "plt.pcolormesh(ds.x/1000, ds.y/1000, np.where(ds.mask_solid, np.nan, dz), cmap='BrBG', vmin=-lim, vmax=lim, shading='nearest')\n"
                     "plt.colorbar(label='dz_b [m]'); plt.gca().set_aspect('equal'); plt.title(f'Bed change after {float(ds.morph_time[-1])/86400:.1f} morph. days'); plt.show()\n"
                     "print('sediment mass error [m3]:', float(ds.sediment_mass_error[-1]))"),
        ]),
    "04_ai_training.ipynb": nb(
        "04 - AI training with leakage-safe splits",
        "Builds a small dataset (or uses the full one), splits by SCENARIO, trains baselines, Random Forest and the hybrid model.",
        [
            ("code", "from pathlib import Path\nfrom coastmind.experiments.scenarios import sample_dataset_scenarios\n"
                     "from coastmind.experiments.runner import run_scenario, load_dataset\n"
                     "full = sorted(Path('data/synthetic/scenarios').glob('id_*.nc'))\n"
                     "if len(full) >= 10:\n    datasets = [load_dataset(f) for f in full[:12]]\n    print('Using', len(datasets), 'scenarios from the full dataset')\n"
                     "else:\n    scs = sample_dataset_scenarios(cfgs['scenarios'])[:6]\n"
                     "    datasets = [run_scenario(s, None, cfgs, nx=30, duration_s=3600+4*1800) for s in scs]\n"
                     "    print('Generated', len(datasets), 'small scenarios')"),
            ("code", "import pandas as pd\nfrom coastmind.ai.dataset import samples_from_dataset, xy\n"
                     "rng = np.random.default_rng(7)\nids = [str(d.attrs['scenario_id']) for d in datasets]\n"
                     "test_ids = ids[-2:]; train_ids = ids[:-2]   # whole scenarios held out -> no leakage\n"
                     "tab = {d.attrs['scenario_id']: samples_from_dataset(d, [1, 2], 150, rng) for d in datasets}\n"
                     "train = pd.concat([tab[i] for i in train_ids]); test = pd.concat([tab[i] for i in test_ids])\n"
                     "Xtr, ytr = xy(train); Xte, yte = xy(test); print('train', Xtr.shape, 'test', Xte.shape)"),
            ("code", "from coastmind.ai.baselines import PersistenceModel, ExnerExtrapolationModel\n"
                     "from coastmind.ai.random_forest import RandomForestModel\nfrom coastmind.ai.hybrid import hybrid_random_forest\n"
                     "from coastmind.ai.evaluation import regression_metrics\n"
                     "models = {'persistence': PersistenceModel(), 'exner': ExnerExtrapolationModel(0.4),\n"
                     "          'random_forest': RandomForestModel(n_estimators=80, max_depth=14, random_state=7),\n"
                     "          'hybrid_rf': hybrid_random_forest(dict(n_estimators=80, max_depth=14), 0.4, 7)}\n"
                     "rows = []\nfor n, m in models.items():\n    m.fit(Xtr, ytr)\n    rows.append({'model': n, **regression_metrics(yte, m.predict(Xte))})\n"
                     "pd.DataFrame(rows).round(5)"),
            ("code", "Path('results/models').mkdir(parents=True, exist_ok=True)\n"
                     "models['hybrid_rf'].save('results/models/notebook_hybrid_rf.joblib')\nprint('saved results/models/notebook_hybrid_rf.joblib')"),
        ]),
    "05_model_comparison.ipynb": nb(
        "05 - Model comparison, dredging and web export",
        "Reads the saved results of the full pipeline (scripts/train_ai.py and scripts/run_experiments.py).",
        [
            ("code", "import pandas as pd\nfrom pathlib import Path\nT = Path('results/tables')\n"
                     "if not (T/'model_metrics.csv').exists():\n    raise SystemExit('Run scripts/train_ai.py and scripts/run_experiments.py first')\n"
                     "m = pd.read_csv(T/'model_metrics.csv')\n"
                     "m.pivot_table(index='model', columns=['split','region'], values='rmse').round(4)"),
            ("code", "d = pd.read_csv(T/'dredging_comparison.csv')\n"
                     "d.groupby('strategy', sort=False)[['planned_volume_m3','remaining_shortfall_volume_m3','compliance_fraction','total_cost_hcu']].mean().round(2)"),
            ("md", "Costs are in hypothetical cost units (HCU). The oracle uses the true future and is an upper bound."),
            ("code", "from IPython.display import Image\nImage('results/figures/fig14_model_comparison.png', width=800)"),
            ("md", "## Export one scenario for the browser (to a temporary folder)"),
            ("code", "import tempfile, json\nfrom coastmind.experiments.runner import load_dataset\nfrom coastmind.export.json_export import scenario_to_json, write_json\n"
                     "from coastmind.experiments.scenarios import named_scenarios\n"
                     "ds = load_dataset('results/scenarios/S3.nc'); sc = named_scenarios(cfgs['scenarios'])['S3']\n"
                     "out = Path(tempfile.mkdtemp())/'S3.json'\nsize = write_json(scenario_to_json(ds, sc, cfgs, None, None), out)\n"
                     "print(out, round(size/1e6, 2), 'MB'); print(list(json.loads(out.read_text()).keys()))"),
        ]),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    NB.mkdir(exist_ok=True)
    for name, book in NOTEBOOKS.items():
        path = NB / name
        if args.execute:
            from nbclient import NotebookClient
            NotebookClient(book, timeout=1800, kernel_name="python3",
                           resources={"metadata": {"path": str(NB)}}).execute()
        nbf.write(book, path)
        print("wrote", path)


if __name__ == "__main__":
    main()
