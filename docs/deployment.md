# Deploying the digital twin to GitHub Pages

The viewer in `web/` is a static site: HTML, CSS and JavaScript modules plus JSON data in
`web/public/demo-data/`. Three.js is loaded from the jsDelivr CDN through an import map, so
no build step and no backend are needed.

> No public URL exists until you complete these steps yourself.

## 1. Create the repository
1. Sign in to GitHub → **New repository** → name it e.g. `coastmind-ai` → Public → Create.
2. On your computer, in the project folder:

```powershell
git init
```
```powershell
git add .
```
```powershell
git commit -m "CoastMind AI v0.1.0"
```
```powershell
git branch -M main
```
```powershell
git remote add origin https://github.com/<your-username>/coastmind-ai.git
```
```powershell
git push -u origin main
```

`.gitignore` excludes the large NetCDF and model files. The web JSON files (about 7 MB)
**are** committed, because the website needs them.

## 2. Configure Pages (used for this repository: `gh-pages` branch)
Before publishing a change to `web/`, run `python scripts/stamp_web_version.py`. It adds a version tag
(`?v=...`) to every CSS/JS link so browsers never mix cached old files with new ones.

Pages serves the root of a branch, so the contents of `web/` are pushed to a separate `gh-pages` branch:

```powershell
git subtree split --prefix web -b gh-pages
```
```powershell
git push -f origin gh-pages
```

Then go to **Settings → Pages → Build and deployment → Deploy from a branch → `gh-pages` / root**.
After changing anything in `web/`, commit on `main`, then repeat the two commands (delete the old local
branch first with `git branch -D gh-pages`).

**Alternative: GitHub Actions.** Ready-made workflows are in `docs/ci-templates/` (`pages.yml` deploys `web/`,
`tests.yml` runs pytest). Copy them to `.github/workflows/`. Pushing workflow files needs a token with the
`workflow` scope (`gh auth refresh -s workflow`). Then choose **Source → GitHub Actions** in Settings → Pages.

## 3. Check the public site
After the workflow finishes, the URL appears in Settings → Pages
(`https://<your-username>.github.io/coastmind-ai/`). Open it, wait for "Loading scenario
data…" to disappear, and switch between scenarios S1–S6.

## 4. Troubleshooting
| Symptom | Cause / fix |
|---|---|
| "Network error while loading public/demo-data/manifest.json" when opening `index.html` by double-click | Browsers block `fetch` from `file://`. Serve the folder: `python -m http.server 8000 --directory web` and open `http://localhost:8000`. |
| HTTP 404 for `manifest.json` on Pages | `web/public/demo-data/` was not committed (check `.gitignore`), or Pages publishes the wrong folder. All paths are relative (`public/demo-data/...`), so the site must be served with `index.html` at its root. |
| Blank 3D view, console says it cannot resolve module "three" | The CDN is unreachable (offline or firewall). Download `three.module.js` and `examples/jsm/controls/OrbitControls.js` (v0.170.0) into `web/vendor/` and change the paths in the import map. |
| "WebGL is not available" | Enable hardware acceleration in the browser, or use another browser. |
| Old data after re-export | Hard refresh (Ctrl+F5); Pages caching can take a few minutes. |

## Local preview
```powershell
python -m http.server 8000 --directory web
```
