"""Focused tests for the Vercel build-time API-base injection.

Covers:
- production variable correctly injected before app.js
- missing variable preserves local fallback (no injection)
- trailing slash handling
- API and LOOKUP_API both derive from the configured origin
"""

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
BUILD_SCRIPT = FRONTEND / "build-api-config.mjs"
NODE = shutil.which("node") or "node"


@pytest.fixture()
def local_tmp():
    """Workspace-local temp dir, avoiding the system temp permission issue."""
    base = ROOT / ".test-tmp" / "vercel-build"
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(base)) as d:
        yield Path(d)


def _run_build(out_dir, env_extra):
    env = dict(os.environ)
    env["OUT_DIR"] = str(out_dir)
    env.update(env_extra)
    result = subprocess.run(
        [NODE, str(BUILD_SCRIPT)],
        cwd=str(FRONTEND),
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    return out_dir


def test_production_variable_injected_before_app_js(local_tmp):
    out = _run_build(local_tmp, {"VEHICLE_IQ_API_BASE": "https://api.example.com"})
    html = (out / "index.html").read_text(encoding="utf-8")
    marker = '<script src="./app.js" defer></script>'
    injected = 'window.__VEHICLE_IQ_API_BASE__="https://api.example.com";'
    assert injected in html
    assert html.index(injected) < html.index(marker)
    # Frontend assets are still produced.
    assert (out / "app.js").exists()
    assert (out / "styles.css").exists()
    assert (out / "assets" / "vehicle-hero.png").exists()


def test_missing_variable_preserves_local_fallback(local_tmp):
    out = _run_build(local_tmp, {})
    html = (out / "index.html").read_text(encoding="utf-8")
    assert "window.__VEHICLE_IQ_API_BASE__" not in html
    assert '<script src="./app.js" defer></script>' in html


def test_trailing_slash_is_stripped(local_tmp):
    out = _run_build(local_tmp, {"VEHICLE_IQ_API_BASE": "https://api.example.com/"})
    html = (out / "index.html").read_text(encoding="utf-8")
    assert 'window.__VEHICLE_IQ_API_BASE__="https://api.example.com";' in html
    assert '"https://api.example.com/"' not in html


def _eval_resolver(global_value):
    """Evaluate the real app.js resolver expressions with a mocked window."""
    script = (FRONTEND / "app.js").read_text(encoding="utf-8")
    # Extract only the three resolver constant statements (AVOID the whole
    # IIFE head, which is not a self-contained evaluable program).
    lines = []
    for marker in ("const API_BASE", "const API =", "const LOOKUP_API"):
        start = script.index(marker)
        end = script.index("\n", start)
        lines.append(script[start:end])
    body = "\n".join(lines)
    value_literal = json.dumps(global_value)
    hint = "__VEHICLE_IQ_API_BASE__"
    mock = (
        "const window = { location: { origin: 'http://localhost:8081' },"
        + " " + hint + ": " + value_literal + " };\n"
    )
    program = mock + body + "\nconsole.log(JSON.stringify({ API, LOOKUP_API }));\n"
    result = subprocess.run(
        [NODE, "-e", program], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_api_and_lookup_api_use_configured_origin():
    out = _eval_resolver("https://api.example.com/")
    assert out["API"] == "https://api.example.com/api/v1/assessments"
    assert out["LOOKUP_API"] == "https://api.example.com/api/v1/vehicle"


def test_api_and_lookup_api_fall_back_to_page_origin():
    out = _eval_resolver(None)
    assert out["API"] == "http://localhost:8081/api/v1/assessments"
    assert out["LOOKUP_API"] == "http://localhost:8081/api/v1/vehicle"
