# ROSTAM AI — public deployment package

This folder is an independent ROSTAM deployment package inside the public RAYA repository. It does not replace the existing Multi-Brain app.

## Backend deployment
Use the Render Blueprint at repository root (`render.yaml`). It deploys the Node service from `rostam/`.

Required server-side secrets:
- `ROSTAM_ACCESS_PASSWORD`
- `ROSTAM_SESSION_SECRET` (32+ random bytes)
- `BRAVE_SEARCH_API_KEY`
- `ROSTAM_MODELS` (JSON array with real model IDs)
- At least one model provider key, such as `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GEMINI_API_KEY`.

Never commit secrets to GitHub or put them in browser code. API keys must be issued by the respective provider accounts and configured as server secrets. An adult account owner should handle account creation, billing, and secrets.

## Safari/PWA frontend
Enable GitHub Pages for this public repository (Settings → Pages → Deploy from a branch → main / root). Expected subpath:
`https://amiralibahrami5566-bit.github.io/RAYA/rostam/`
This link will work only after Pages is enabled.

Open the site, enter the Render service URL, and sign in. Set the exact frontend origin in `ROSTAM_ALLOWED_ORIGIN`.

## Live research
`POST /api/research` uses Brave Web Search API server-side, then asks the selected model to synthesize snippets with numbered citations. Search snippets are not full-page extraction; verify important claims against the source links.

## Status
Code package added; the live service is not deployed until Render is connected and required secrets are configured.
