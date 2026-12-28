# ROSTAM AI — public deployment package

This folder is an independent ROSTAM deployment package inside the public RAYA repository. It does not replace the existing Multi-Brain app.

## Deploy the complete Safari app + API
Use the Render Blueprint at repository root (`render.yaml`). It deploys the Node service from `rostam/` and serves the Safari/PWA frontend and API on the same HTTPS origin. This avoids cross-site cookie restrictions in Safari.

Required server-side secrets:
- `ROSTAM_ACCESS_PASSWORD`
- `ROSTAM_SESSION_SECRET` (32+ random bytes)
- `BRAVE_SEARCH_API_KEY`
- `ROSTAM_MODELS` (JSON array with real model IDs)
- At least one model provider key, such as `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GEMINI_API_KEY`.

Never commit secrets to GitHub or put them in browser code. API keys are issued by the respective provider accounts and must be added as Render environment secrets. An adult account owner should handle account creation, billing, and secrets.

## Live research
`POST /api/research` uses Brave Web Search API server-side, then asks the selected model to synthesize search snippets with numbered citations. Search snippets are not full-page extraction; verify important claims against the source links.

## Safari
After the Render deployment succeeds, open the service's HTTPS URL in Safari. Use Share → Add to Home Screen to install the PWA.

## Status
Code and deployment blueprint are committed. The service is not live until Render is connected and required secrets are configured.
