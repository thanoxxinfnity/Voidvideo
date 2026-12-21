# 2.5D game banane ka Hindi prompt (ply2d ke saath)

Is prompt ko kisi bhi coding AI (Claude, ChatGPT, Gemini, Cursor...) me copy-paste karo.
Pehle AI ko repo `https://github.com/danielwh2/ply2d` padhne do (README.md aur `examples/game-drift/index.html`).

---

## Prompt (copy karo)

Tum ek senior game developer ho. Mujhe ek **2.5D pixel-art browser game** banana hai, **ply2d** library se.
ply2d ek zero-WebGL engine hai (plain 2D canvas, koi dependency nahi). Repo: https://github.com/danielwh2/ply2d (MIT licence).
Install: `npm i ply2d`. Pehle repo ka `README.md` aur `examples/game-drift/index.html` poora padho, phir code likho.
Ply2d ka API wahi use karo jo README me likha hai, apni taraf se function mat banao jo library me nahi hain.

### Game ka idea (sab kuch ORIGINAL hona chahiye)
- Game ka naam: **Ember Run** (tum chaaho to koi aur original naam rakh sakte ho).
- Kisi bhi anime, game ya movie ke asli character, naam, design ya music ki copy **mat** karna. Naye naam, naya look, naye colors.
- Hero: **Ren**: bikhre brown baal, laal headband, grey hoodie (voxel/sprite-stack se banao).
- Dushman: **Shadow monsters** (kaale, chamakti purple aankhein), alag-alag size ke.
- Camera: top-down 2.5D (thoda tirchha angle), ply2d ke `createScene` aur `createLoop` se.
- Level: toote hue sheher ki gali, dusk (shaam) ka orange-purple mahaul.
- Goal: gali me bikhre hue **embers** (chamakte orange gole) jama karo, shadow monsters se bacho. 60 second me zyada se zyada embers jama karo. Har 10 embers pe monsters tez ho jayen.
- Hero ka attack: **Space** dabane par aas-paas shockwave (golden ring) jo paas ke monsters ko dhakka de aur 1 second ke liye rok de. Cooldown 3 second.
- Game over pe score aur high score (localStorage) dikhao, "Dobara khelo" button ke saath.

### Controls
- Computer: WASD ya arrow keys se chalo, Space attack.
- Mobile: screen pe left side virtual joystick, right side attack button (touch events). Mobile pe canvas screen me fit ho.

### Look aur feel (zaroori)
- Pixel-art, outlines, cel-shading (ply2d ka built-in shading use karo), halki parchhai.
- Dust/embers ke liye `ply2d/fx` (`createFxBuffer`, `splatFxDiscZ`, `compositeFxZ`) se depth-sorted puffs.
- Hero chalte waqt halka sa bounce, monsters ka halka sway.
- Screen shake jab attack lage, aur ember jama karte waqt chhota flash.
- Sound: Web Audio API se simple beep/whoosh jo code se bane (koi copyrighted audio file nahi).

### Code ka structure
- Ek hi `index.html` jisme `<script type="module">` ho. Library `ply2d` se import ho (npm ya CDN esm, jo chale).
  Agar bundler chahiye to `esbuild` use karo aur ek `npm run build` script do.
- Code saaf aur comments Hindi/English dono me. Constants (speed, spawn rate, cooldown) upar ek `CONFIG` object me.
- Collision ke liye ply2d ka `resolveOverlaps2D` use karo. Fixed-timestep loop ke liye `createLoop`.
- Koi external asset (image/audio) download mat karna. Saare sprites `createVolume(...).fillBox/fillCylinder/mirrorX/bevel/build` se code me banao.

### Kaam ka tareeka
1. Pehle 5 line me plan batao (files, scenes, entities).
2. Phir pura code do, jo seedha browser me chale.
3. Phir mujhe test karne ke steps batao (kaise chalana hai, kya dekhna hai).
4. Jo bug ho sakta hai (mobile touch, high-DPI, performance) uski list do.
5. Aakhir me 5 improvement ideas do (naye level, boss, power-ups).

### Quality check (khud karo)
- Chhote screen (360 px) aur bade screen dono pe canvas theek dikhe.
- 60 fps (ya kam se kam smooth) chale, monsters 40 se zyada ho to bhi.
- Koi console error na ho.

---

## Chhota version (agar AI lamba prompt na le)

"ply2d (github.com/danielwh2/ply2d) se ek original 2.5D pixel-art browser game banao: hero Ren (brown baal, laal headband, grey hoodie), shadow monsters se bachke 60 second me embers jama karne hain. WASD + Space (shockwave), mobile pe joystick. Ek `index.html`, sab sprites `createVolume` se code me, koi copyrighted cheez nahi. Pehle README aur `examples/game-drift` padho."

## Doosre games ke liye sirf ye badlo
- **Hero/monsters:** apne original characters likho (naam + look).
- **Goal:** (jama karna, bachna, race, defend tower, puzzle).
- **Camera:** top-down, isometric, ya side-ish.
- **Controls:** keyboard / touch.
