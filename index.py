"""Vercel entry point: exposes the existing FastAPI application as a top-level `app`.

Vercel's FastAPI detection needs a module-level `app`; this project builds it with the factory
`src.api.app.create_app()` (also used by `python -m src.main serve`). This module only calls that factory: there is
no second application, and local development is unchanged (keep using `python -m src.main serve`).

On Vercel (the platform sets VERCEL=1):
* Data and log folders default to /tmp, the only writable location there. That storage is temporary and per
  instance: uploads, outputs and benchmark references do not persist. Set PDFI_*_DIR to override.
* PDFI_API_AUTH_TOKEN is required. `serve` refuses to listen off-loopback without a token; a Vercel deployment is
  public, so the same rule is enforced here.
* PDFI_API_ALLOWED_HOSTS must include the deployment's domain (e.g. my-app.vercel.app), or every request is
  rejected by the Host check.
"""

from __future__ import annotations

import os

if os.environ.get("VERCEL"):
    for _name, _sub in (("INPUT_DIR", "data/input"), ("OUTPUT_DIR", "data/output"), ("UPLOADS_DIR", "data/uploads"),
                        ("GROUND_TRUTH_DIR", "data/ground_truth"), ("LOGS_DIR", "logs")):
        os.environ.setdefault(f"PDFI_{_name}", f"/tmp/pdfi/{_sub}")
    if not os.environ.get("PDFI_API_AUTH_TOKEN", "").strip():
        raise RuntimeError("PDFI_API_AUTH_TOKEN must be set in the Vercel project's environment variables: "
                           "a public deployment without an access token would expose every uploaded document.")

from src.api.app import create_app  # noqa: E402  (after the environment defaults above)

app = create_app()
