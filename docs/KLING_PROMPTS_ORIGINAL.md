# Teacher-clip prompts for Kling (original characters only)

Why: the biggest lever for our Wan LoRA is more high-quality "teacher" clips with detailed captions (see CLAUDE.md).
We train only on clips whose characters are ORIGINAL (the cards in `configs/characters.json`), so the model learns
motion, VFX build-up, camera work and acting, not somebody else's characters.

## How to generate (settings)
- Kling 4.5, 24 fps (or 30, we resample), 16:9 and 9:16 both fine. 480p is enough (we train at 720x480 / 480x720); upscaling to 4K adds nothing.
- ONE continuous shot per clip, 5-10 s. Avoid prompts that make Kling edit (no "cut to", no montage). We cut windows of 2 s from each clip;
  hard cuts inside a clip are skipped automatically but waste material.
- No subtitles, no watermark, no on-screen text, no logos. Silent or with audio, both fine (we drop audio).
- 1 to 3 characters per clip. For crowds see the crowd prompts (5-6 people in front, blurred crowd behind).
- Keep every character look EXACTLY as in the cards below (copy-paste the description every time).
- Save as `<name>_<n>.mp4` and tell me the prompt used (paste the prompt next to the file name). The prompt becomes the caption.

## Character descriptions (copy-paste)
- REN: a young man with messy brown hair, a red headband and a grey hoodie, wide energetic grin
- SORA: a tall calm man with long straight silver hair in a low ponytail, round gold-rimmed glasses and a long navy trench coat
- HANA: a young woman with a short orange bob, green eyes, a brown cargo jacket and a wrench at her belt, confident smirk
- KURO: a broad-shouldered man with a shaved head, a scar across his eyebrow, a sleeveless black vest and bandaged forearms
- MIO: a gentle young woman with short black hair with one white streak, a long white coat with gold trim and a sword on her back

Style line to append to every prompt:
`Film-quality 2D hand-drawn anime, thin clean ink outlines, cel shading, smooth animation, wind moving hair and clothes.`

## A. Build-up then release (our weakest area: static for 4 s, then a flash)
1. Medium shot, slow push-in. SORA stands in a ruined street and slowly raises one hand. A golden sphere gathers above his palm over several seconds, rings of light spiral inward, rubble lifts off the ground and is pulled toward it, his coat whips in the wind. He closes his fist and the sphere explodes outward in a golden shockwave.
2. Low-angle shot. REN crouches, clenches his fist and orange flames climb up his arm second by second, sparks float upward, his hair rises, the ground cracks under his feet. He launches forward with a punch toward the camera and a ring shockwave bursts out.
3. Wide shot, camera slowly circles. KURO stands arms crossed, white lightning begins to crawl over his shoulders, grows stronger, the air shakes, dust circles him. He uncrosses his arms and slams his fist into the ground, a crater opens and lightning shoots across the street.
4. Close-up of MIO's face, then her hand on the sword hilt. Her eyes open, a faint golden glow runs along the blade as she draws it slowly, the wind rises, petals and dust swirl, then one fast horizontal slash leaves a thin bright line that cuts a wall in two.

## B. Fights with real body motion
5. Medium wide shot, handheld camera. REN and KURO trade punches in an empty street, dodges, blocks and a sliding step back, dust flying, speed lines on the fastest hits, no cuts.
6. Tracking shot from the side. HANA runs along a rooftop, jumps a gap, lands in a roll and keeps running, her jacket and hair streaming, wrench swinging at her belt.
7. Low angle. SORA calmly sidesteps three attacks from a shadow monster (a tall black humanoid with glowing purple eyes), then points two fingers and a golden beam pierces the monster.
8. Wide shot. MIO and a giant stone golem fight in a ruined plaza, she runs up its arm, slashes, flips off, dust and rubble falling.

## C. Acting, conversation, expressions (second weakest area)
9. Medium two-shot, static camera, sunset rooftop. SORA (left) and HANA (right) talk. Hana gestures with her hand and laughs, Sora listens, then smiles slightly and pushes his glasses up. Natural head turns, blinks and small body shifts the whole time.
10. Close-up of REN. His face goes from a big grin to surprise to quiet worry over about 6 seconds, eyes and eyebrows change clearly, hair moving in the wind.
11. Medium shot of MIO standing in the rain. A tear runs down her cheek, she looks up, takes a breath and smiles weakly. Rain drops, wet hair, soft breathing.
12. Over-the-shoulder shot. KURO and REN face each other, tense. Kuro says something short, Ren answers with a cocky grin, both shift their weight, wind blows dust between them.

## D. VFX and atmosphere (original effect designs)
13. Wide shot. A dark purple vortex tears open above a ruined night street, lightning branches through it, debris is sucked upward, windows shatter outward in a wave.
14. A "void domain": the ground turns into a night sky full of stars, giant broken chains float and rotate around SORA, the camera slowly pulls back.
15. Slash lines: KURO swings his arm and thin white cut lines appear across the buildings behind him, the walls split along the lines and slide apart, dust and sparks.
16. Fire dragon: REN swings both arms and a dragon made of fire spirals out, circles the camera and dives at a monster.
17. Water: HANA slams her wrench on the ground, a wall of water rises along the street and crashes forward, spray hitting the camera.
18. Impact frame sequence: one heavy hit with a one-frame white flash, a one-frame black-and-white inverted frame, then dust and slow-motion debris.

## E. Crowds and creatures
19. Wide high-angle static shot. Six different people run toward the camera down a city street, with a blurred crowd far behind them, clear faces and legs.
20. Medium shot. Five friends (REN, SORA, HANA, KURO, MIO) stand side by side in a ruined street at dusk, looking at something off-screen; wind, smoke, embers drifting; slow push-in.
21. A monster close-up: a huge red-and-black furred beast with yellow eyes and sharp teeth snarls, saliva strings, nostrils flaring, then lunges at the camera.
22. A cheetah-like creature sprints across a golden savanna, tracking sideways, dust rising, legs folding and stretching.
23. Four-armed monster (original design: grey skin, four arms, three eyes in a row) stomps out of smoke and roars; each of its hands moves independently. (Our model currently fails at multi-limb designs, so these help most.)
24. Three-eyed or multi-armed original character walking toward the camera, then raising all arms.

## Captions
For every clip, paste the exact prompt text. We add motion, camera and effect words ourselves (the VLM captioner also writes one).
Never put real character or franchise names in a prompt or a file name.
