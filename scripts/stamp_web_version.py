"""Add a version tag (?v=...) to every CSS/JS link in web/ so browsers never mix cached
old files with new ones after an update (GitHub Pages lets browsers cache assets ~10 min).

Run before publishing the website:
    python scripts/stamp_web_version.py            # version = current date-time
    python scripts/stamp_web_version.py 2026-12-02a
"""

from __future__ import annotations

import re
import sys
from datetime import datetime, timezone
from pathlib import Path

WEB = Path(__file__).resolve().parents[1] / "web"


def stamp(version: str) -> list[str]:
    changed = []
    html = WEB / "index.html"
    s = html.read_text(encoding="utf-8")
    s2 = re.sub(r'(href="css/[\w.-]+\.css)(\?v=[^"]*)?"', rf'\1?v={version}"', s)
    s2 = re.sub(r'(src="js/[\w.-]+\.js)(\?v=[^"]*)?"', rf'\1?v={version}"', s2)
    if s2 != s:
        html.write_text(s2, encoding="utf-8")
        changed.append(str(html.relative_to(WEB)))
    for js in sorted((WEB / "js").glob("*.js")):
        t = js.read_text(encoding="utf-8")
        t2 = re.sub(r"""(from\s+'\./[\w.-]+\.js)(\?v=[^']*)?'""", rf"\1?v={version}'", t)
        if t2 != t:
            js.write_text(t2, encoding="utf-8")
            changed.append(str(js.relative_to(WEB)))
    return changed


if __name__ == "__main__":
    v = sys.argv[1] if len(sys.argv) > 1 else datetime.now(timezone.utc).strftime("%Y%m%d%H%M")
    files = stamp(v)
    print(f"version {v}: updated {len(files)} files: {', '.join(files)}")
