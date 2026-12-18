#!/bin/bash
# Builds the studio avatars from the 4 official GNM sample subjects (AI-generated, Apache-2.0). Sequential; resumable (fit pkl + texture cache are reused).
cd "$(dirname "$0")/.." && source .venv/bin/activate
SD=third_party_gnm/gnm/prediction/fitter/sample_data/video
for n in 01 02 03 04; do
  [ -f runs/persona_hq_$n/assets/manifest.json ] && grep -q '"gaussians": 40000' runs/persona_hq_$n/assets/manifest.json 2>/dev/null && continue
  PKL=runs/real_set$n/fit_raw.pkl; mkdir -p runs/real_set$n
  [ "$n" = 01 ] && PKL=runs/real_set01/fit_raw.pkl
  echo "=== set_$n $(date)"; 
  python -u -m spatial_persona.pipeline --input $SD/set_$n/clip_01.mp4 --fit-pkl $PKL --out runs/persona_hq_$n --id gnm-sample-set$n \
    --title "GNM sample $n (synthetic Veo face)" --kind "synthetic (AI-generated), official GNM sample data" --license Apache-2.0 \
    --consent "AI-generated synthetic subject; no real person depicted." --iters 800 --gaussians 40000 2>&1 | grep -v -i -E "warn|baked|INFO:|accelerator" | tail -40
  echo "=== done set_$n $(date)"
done
