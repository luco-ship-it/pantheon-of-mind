# Gemma 4 26B-A4B Tri-Modal Native Audio Ears — Pipeline Quickstart (`Stage 0 → Stage 4c`)

Grafts `google/gemma-4-E4B-it`'s 12-layer Conformer audio encoder onto `google/gemma-4-26B-A4B-it` using the exact `llama.cpp` `gemma4a.cpp` linear bridge (`4.33M` params) + Conformer fine-tuning — keeping 100% of `26B-A4B`'s LLM weights and LoRA engrams frozen, with **zero C++ edits to `llama.cpp` (`b13683+`)**.

---

## 1. Using the Pre-Built Drop-In `mmproj.gguf` (Recommended)

Download the verified **Stage 4c** drop-in **`copper_vision_audio_mmproj_stage4c.gguf`** (`1.69 GiB`, Apache 2.0) directly from Hugging Face:
- **Hugging Face Repo:** https://huggingface.co/Asbestoss/gemma-4-26B-A4B-tri-modal-mmproj *(see also [`HF_MODEL_CARD.md`](HF_MODEL_CARD.md))*

```bash
llama-server \
  -m gemma-4-26B-A4B-it-Q4_K_M.gguf \
  --mmproj copper_vision_audio_mmproj_stage4c.gguf \
  -ngl 99 -c 16384 --parallel 2 --kv-unified --flash-attn on
```

Verify all 3 modalities (`{"vision": true, "video": true, "audio": true}`):

```bash
curl http://127.0.0.1:8080/props
```

---

## 2. Reproducing the Full Training & Merge Pipeline (`Stage 0 → Stage 4c`)

Both `google/gemma-4-26B-A4B-it` and `google/gemma-4-E4B-it` are public & ungated (`gated=False`).

1. **Cloud Foundation (`Stage 0 → Stage 4b`, Colab L4 / A100 / G4):**
   - `copper_ears_stage0.ipynb`, `copper_ears_stage1.ipynb`, `copper_ears_overfit16.ipynb`, `copper_ears_stage2.ipynb`, `copper_ears_stage3.ipynb` — speech foundation via `Int8/Int4Gemma4Experts` (`~18–26 GiB` VRAM).
   - `copper_ears_stage4.ipynb` & `copper_ears_stage4b.ipynb` — exact Gemma 4 `<turn|>` (`id=106`) EOS fix (`0/22` leaks) + all-12-layer Czech (`PolyAI/minds14`), `AudioSet`, `MusicCaps`, `AudioCaps`, and `ClothoAQA` pass.
2. **Local `$0` RTX 5090 Precision Cool-Down (`copper_ears_stage4c_local.py`):**
   - Runs locally in `~18–20 GiB` VRAM (`Int4Gemma4Experts`, `300` steps × `4` accum, `layers.0..5` frozen): `45%` clean EN + `15%` `10–15 dB` mech-keyboard noise + `15%` Czech + `15%` Spoken Q&A + `10%` universal replay.
3. **Merge Vision + Audio into One Stock `llama.cpp` `mmproj.gguf` (`merge_copper_mmproj.py`):**
   ```bash
   python merge_copper_mmproj.py \
     --vision-mmproj path/to/original_gemma4_26b_vision_mmproj.gguf \
     --audio-safetensors copper_ears_full_gemma4a.safetensors \
     --audio-config copper_ears_full_gemma4a_config.json \
     --output copper_vision_audio_mmproj_stage4c.gguf \
     --audio-dtype f16
   ```
4. **Verify on Isolated Stock `26B-A4B` (`verify_stage4b_test_core.py`):**
   - Measures `24-Q` Morning Coffee (`24/24`), `50-Q` Deep Checkup (`46/50`, `Δ 0.0%`), clean/noisy EN WER (`1.67%` everyday / `5.00%` 4-sent / `14.16%` noisy), unseen Czech (`0.0%`), 3-mode Spoken Q&A (`3/3`), Vision preservation (`100%`), and original solo piano music captioning.
