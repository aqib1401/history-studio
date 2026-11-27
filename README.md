# history-studio

Automated, free pipeline for an illustrated history channel.

1. **Claude** writes the script and `episodes/epNN/storyboard.json` (one line per shot) and voices it (`voiceover.wav` + `voiceover_groups.json`).
2. **GitHub Actions** (free on a public repo) runs `Make episode`:
   - `tools/gen_images.py`: every illustration via Cloudflare Workers AI (FLUX.2 klein, free daily allowance). Shot `s01` is the style reference, `ref` shots reuse the main character.
   - `tools/cutout.py`: cuts the subject out of `parallax` shots for 2.5D depth.
   - `tools/build_film.py`: turns storyboard + images + voice into a HyperFrames project (camera moves, maps, titles, music, sfx).
   - HyperFrames renders `episodes/epNN/out/epNN.mp4`.
3. If the daily image limit runs out, the run saves what it made; run it again the next day to finish.

Secrets needed: `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`.
