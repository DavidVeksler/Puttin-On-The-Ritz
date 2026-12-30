# Deploy

Production deployments are pre-authorized after every revision. The new hostname uses the direct Workers static asset deployment from Mohawk.

1. Run `npm ci`, set `git config core.hooksPath .githooks`, commit and push.
2. Run `pwsh -File scripts/deploy-cloudflare.ps1` or `bash scripts/deploy-cloudflare.sh`. The script reads the first Cloudflare token from the central environment file unless one is already exported. It takes the recording from the sibling music-local checkout, or set RITZ_AUDIO to the authorized MP3.
3. The script builds and deploys with local Wrangler, then checks the deployed JS filename and compares the built scripts and styles, the first model and the recording byte for byte. `worker/missing.js` answers requests that match no file, so that browsers do not keep a 404 from the moment of a rollout. Run `node scripts/test.mjs https://theritz.davidveksler.com/` to test playback and portraits in Chrome.

For rollback use `npx --no-install wrangler rollback <version-id>` with the account token loaded and verify the previous script and model on the live host.
