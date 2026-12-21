"""
Kaggle kernel: five ORIGINAL characters (Ren, Sora, Hana, Kuro, Mio) as a group shot + solo action clips, run-2 LoRA. Based on the VFX kernel.
"""
import subprocess
import sys
import time
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "diffusers==0.35.2", "transformers==4.57.3",
                "accelerate>=0.33", "ftfy", "sentencepiece", "imageio[ffmpeg]"], check=True)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)

import torch  # noqa: E402
from diffusers import AutoencoderKLWan, WanPipeline  # noqa: E402
from diffusers.utils import export_to_video  # noqa: E402
from peft import LoraConfig, set_peft_model_state_dict  # noqa: E402

MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
OUT = Path("/kaggle/working")
STYLE = "2D anime film style, hand-drawn cel animation, clean ink outlines, flat colors, smooth motion"
PROMPTS = [
    ('team_group', 'Wide low-angle shot, slow push-in. Five different characters stand side by side in a ruined city street at dusk, orange sky, drifting smoke. Ren is a young man with messy brown hair, a red headband and a grey hoodie, wide energetic grin, Sora is a tall calm man with long straight silver hair in a low ponytail, round gold-rimmed glasses and a long navy trench coat, Hana is a young woman with a short orange bob, green eyes, a brown cargo jacket and a wrench at her belt, confident smirk, Kuro is a broad-shouldered man with a shaved head, a scar across his eyebrow, a sleeveless black vest and bandaged forearms, Mio is a gentle young woman with short black hair with one white streak, a long white coat with gold trim and a sword on her back. They stand ready for battle, coats and hair moving in the wind. Traditional 2D hand-drawn anime, smooth animation.', 720, 480),
    ('ren_charge', 'Medium shot, camera tracks sideways. A young man with messy brown hair, a red headband and a grey hoodie, wide energetic grin, runs forward and throws a punch, an orange glowing energy flares around his fist, a shockwave ripples outward and dust flies, motion lines and impact flash. Traditional 2D hand-drawn anime, smooth animation.', 720, 480),
    ('sora_sphere', 'Medium shot, static camera. In the center, a tall calm man with long straight silver hair in a low ponytail, round gold-rimmed glasses and a long navy trench coat. He holds out his open palm and a glowing golden sphere spins above it, rings of light spiral inward, rubble is pulled toward it, the air bends. Traditional 2D hand-drawn anime, smooth animation.', 720, 480),
    ('kuro_punch', 'Medium shot, camera shakes. In the center, a broad-shouldered man with a shaved head, a scar across his eyebrow, a sleeveless black vest and bandaged forearms. He steps forward and throws a heavy punch toward the camera, white lightning crackles around his fist, the ground cracks, shockwave and impact flash. Traditional 2D hand-drawn anime, smooth animation.', 720, 480),
]
NEGATIVE = ("Bright tones, overexposed, static, blurred details, worst quality, low quality, JPEG artifacts, "
            "ugly, deformed, extra fingers, poorly drawn hands, poorly drawn faces, fused fingers, three legs")


def stats(tag, x):
    x = x.float()
    print(f"[{tag}] min={x.min().item():.3f} max={x.max().item():.3f} std={x.std().item():.3f} "
          f"nan={torch.isnan(x).any().item()}", flush=True)


vae = AutoencoderKLWan.from_pretrained(MODEL_ID, subfolder="vae", torch_dtype=torch.float32)
pipe = WanPipeline.from_pretrained(MODEL_ID, vae=vae, torch_dtype=torch.float16)
ckpt = sorted(Path("/kaggle/input").rglob("lora_weights.pt"))[0]
print("Using LoRA:", ckpt, flush=True)
pipe.transformer.add_adapter(LoraConfig(r=64, lora_alpha=64, target_modules=["to_q", "to_k", "to_v", "to_out.0"],
                                        init_lora_weights=True))
res = set_peft_model_state_dict(pipe.transformer, torch.load(ckpt, map_location="cpu"))
print("LoRA loaded, unexpected keys:", len(getattr(res, "unexpected_keys", None) or []), flush=True)
for p in pipe.transformer.parameters():
    if p.dtype != torch.float16:
        p.data = p.data.to(torch.float16)
pipe.text_encoder.to(torch.bfloat16)
pipe.enable_model_cpu_offload()
print("Loaded Wan2.1 1.3B", flush=True)

for tag, prompt, width, height in PROMPTS:
    t0 = time.time()
    try:
        with torch.no_grad():
            pe, ne = pipe.encode_prompt(prompt, NEGATIVE, do_classifier_free_guidance=True, device="cuda")
        stats(f"{tag} embeds", pe)
        frames = pipe(prompt_embeds=pe.to(torch.float16), negative_prompt_embeds=ne.to(torch.float16),
                      height=height, width=width, num_frames=49, num_inference_steps=30, guidance_scale=5.0,
                      generator=torch.Generator("cuda").manual_seed(42), output_type="np").frames[0]
        print(f"[{tag}] frames {frames.shape} nan={bool(torch.isnan(torch.tensor(frames)).any())} "
              f"std={float(frames.std()):.3f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        export_to_video(frames, str(OUT / f"wan24show_{tag}.mp4"), fps=24)
    except Exception as e:
        print(f"[{tag}] FAILED: {type(e).__name__}: {str(e)[:300]}", flush=True)
        torch.cuda.empty_cache()
print("ALL_DONE", flush=True)
