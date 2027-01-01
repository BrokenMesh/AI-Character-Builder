---
name: character-designer
description: Create, change and compare rigged low-poly cartoon 3D characters (Schedule I, chibi, farm game style) with the characterdesigner tool. Characters are short text files (YAML) with body, face, hair, clothes and colours; the tool builds one flowing mesh with painted texture, skeleton and animations and exports GLB for Godot, Unity and Blender. Variants are shown to the user in the browser as turning 3D models, and choices, notes and edits come back as text. Use whenever a game or app needs a person, NPC, player figure, outfit, hairstyle or cartoon 3D character, or when such a character should be changed or shown.
---

# Character Designer

You write a character as a text file, the tool builds the 3D figure. You never touch vertices or bones. Look at the pictures it makes, the user decides in the browser.

```
characterdesigner --help
```

If the command is missing: `uv tool install --editable "$HOME/Documents/Projects/Code/Python/AI-Character-Builder"`, on another computer `uv tool install git+https://github.com/BrokenMesh/AI-Character-Builder`.

## The shortest way

```
characterdesigner new characters/mia --sex female --style cartoon --outfit casual --hair bob
characterdesigner render characters/mia.character.yaml -o mia.png      # then open mia.png with Read
characterdesigner export characters/mia.character.yaml --to models
```

## Workflow

1. **Understand the figure.** Who is it, what job, age, mood, which game? Look at existing characters and pictures in the project. Keep one `style` for a whole game.
2. **Look at what is ready.** `list outfits`, `list clothes`, `list hair`, `list props`, `list styles`. `describe mouth` (or `eyes`, `brows`, `nose`, `body`, `held`) shows every setting with its possible values. Pictures help more than names: `show hair --image hair.png`, `show clothes jackets --image j.png`, `show outfits`, `show hats`, `show props`, `show styles`, `show poses`, then Read the picture.
3. **Write the files**, one per character, named `01-short-word.character.yaml`.
4. **`check`** finds every mistake at once and suggests the right name.
5. **`render`** (one figure, five views) or `compare FOLDER --image sheet.png` (many). Read the picture and go through the list under *Look critically*. Fix, render again. Never show the user something you have not looked at.
6. **Board and `review`** for choices, see below. Work in the feedback, open the board again.
7. **`export`** the chosen ones.

## Character file

```yaml
name: Mia
description: Mechanic with a quick smile        # shown to the user
style: cartoon                                  # cartoon, chibi, farm, balloon, tall
body: {sex: female, height: 1.65, weight: 1.1}
head: {jaw: 1.05}
eyes: {color: green, lid: 0.2}
brows: {angle: 5}
mouth: {style: smirk}
skin: {color: skin_tan, freckles: 0.4}
hair:
  style: ponytail                               # a ready style
  color: hair_ginger                            # name or #rrggbb
  tip_color: teal                               # optional
  front: 0.7                                    # any setting of the first part of the style
  add:                                          # more parts: locks, tail, beard, buzz
  - {type: locks, place: fringe, count: 3, length: 0.3}
clothes:
- {type: tshirt, color: white, paint: [{type: print, shape: bolt, color: red}]}
- {type: overalls, color: "#3c5f8a", pocket_color: navy}
- {type: work_boots}
- {type: held, item: wrench}
```

- Only write what differs from the default. Everything else comes from the style.
- `outfit: mechanic` puts on a complete set. Change it with `colors: {overalls: olive, tshirt: {color: white, sleeves: 1}}`, `leave_out: [baseball_cap]`, `add_clothes: [...]`. Use either this or `clothes`.
- Order does not matter, the tool knows what goes under what. Two tops are fine: T-shirt under an open jacket.
- `extends: mia.character.yaml` takes over everything from another file, the new file only holds the changes. Best for the same person with other hair or clothes. Paths are relative to the file.
- Other keys: `pose` (relaxed, confident, wave, walk, sneak, hold, sit), `detail` (low about 3000 triangles, medium, high), `texture` (512, 1024, 2048), `seed`.
- **Heights on the head** run from 0 (chin) to 1 (top): fringe `front: 0.66` ends at the brows, `sides: 0` at the chin, -0.5 at the shoulders.

## Clothes

- Ready garments are tools with settings. `describe hoodie` shows what it is made of, `describe top` shows all settings. Any setting can be changed directly on the garment.
- The big tools: `top` (shirt, sweater, jacket, coat, dress), `bottom` (trousers, shorts, overalls), `skirt`, `shoes`, `socks`, `hat`, `glasses`, `mask`, `gloves`, `belt`, `scarf`, `tie`, `bag`, `jewelry`, `apron`, `cape`, `headband`, `held`.
- Most useful on a `top`: `length` (0 waist, 1 crotch, 2 knee), `fit` (0 tight, 1 baggy), `sleeves` (0 to 1), `neck`, `collar`, `open`, `close`, `cuff`, `pocket`, `flare`, `puff`.
- Separate colours: `color`, `sleeve_color`, `collar_color`, `trim_color`, `pocket_color`, `detail_color`, `lining`.
- `paint` is a list, painted one after the other: `stripes`, `plaid`, `checks`, `dots`, `camo`, `gradient`, `block`, `border`, `side_stripe`, `print` (shapes, text, own picture with `image:`), `patches`, `dirt`, `splatter`, `knit`, `weave`, `denim`.

## What makes a good character

- **Readable from far away.** One strong shape (hat, hair, coat, belly) and one strong colour. Three main colours are enough, one light, one dark, one accent.
- **The silhouette tells the job.** Give one thing in the hand or on the head instead of ten details.
- **Exaggerate.** Change `height`, `weight`, `belly`, `shoulders`, `jaw`, `heads` clearly. Small numbers disappear in a cartoon.
- **Expression** comes from `brows.angle` (minus sad, plus angry), `eyes.lid` (0.45 tired), `mouth.style`.
- Women and men differ by proportion, hair, face and clothes. `sex` already sets a fitting body.
- Dark skin needs lighter clothes near the face, light hair needs a darker collar.

## Look critically

Open every picture and check:

- Are the eyes visible, is the hair not covering them? Hat too low: `low: -0.05` or `tilt: 18`.
- Does the figure read as one person, or as one block of colour?
- Does skin or a lower layer come through anywhere? Raise `fit` of the outer garment.
- Side and back: `render --views side,back,face`. Views are front, turned, side, back, face, face_side, upper, feet.
- Lines starting with `WARNING` name typical mistakes. Fix each one or have a reason.

## Variants

- `vary FILE --change hair,hair_color --count 6 -o hair` makes files with `extends`. Also possible: `colors`, `clothes`, `face`, `body`, `skin`. `--amount 0.1` stays close, `0.5` is wild.
- Random variants are a start. Written ones are better: ten variants are ten ideas (another job, age, shape, mood), not ten shades of blue.
- Several hairstyles for one character: one base file, one small file per hairstyle with `extends` and `hair`. Export all of them, or export with `--split` and exchange the hair mesh in the game.

## Board

```yaml
title: Village, first characters
message: First round, tell me the direction         # what the user should know now
decisions:
- id: farmer                                         # file name at export
  title: Farmer
  group: Village                                     # heading in the list
  image: images/village.png                          # optional, screenshot or mood picture
  context: Sells seeds at the market, first person the player meets.
  message: Number 3 is based on your sketch
  pick: 1                                            # how many may be chosen
  variants: farmer/*.character.yaml                  # or a list of files
```

- Six to ten variants per decision, one folder per decision. Later rounds: separate decisions for face, hair and clothes of the same figure.
- Write titles and texts in the user's language.
- Start `characterdesigner review board.yaml` with `run_in_background: true` and end your turn with one sentence on what to decide. You are woken up when the user presses *Send to AI*, the feedback is printed. Never press it for the user.
- `characterdesigner feedback board.yaml` prints the state at any time.
- `characterdesigner gallery` shows everything made so far, `gallery FOLDER` only that folder. Also run it in the background.

## Read the feedback

- Numbers in notes ("like number 5") mean the line *numbers on screen*.
- *edited by the user* lists every value the user changed. That is the clearest hint on taste, use the same direction for the others.
- *WANTS NEW VARIANTS*: keep liked files, add new ones with the next numbers and `based_on: 05-name.character.yaml`. They are marked *New*.
- Never overwrite files ending in `-edit1.character.yaml`, they belong to the user.

## Export

`export board.yaml --to FOLDER` writes the chosen ones, `export FILES --to FOLDER` any file. One GLB has the mesh, one texture, a skeleton with Godot humanoid bone names, the loops `idle`, `walk`, `run`, `wave` and the still poses `relaxed`, `confident`, `hold`, `sit`, `sneak`. `pose` is the pose from the character file. Things in the hand are held in all of them.

- `--split`: body, hair and every garment are own meshes that a game can hide or exchange. Skin below clothes is cut away, so do not take clothes off, export a second figure instead.
- `--detail low --texture 512` for crowds, `--no-animations` when the game has its own.
- Hands have the attachment bones `LeftProp` and `RightProp` when something is held. Long hair, tails and capes have own bones.
- Keep the character file next to the GLB. It is the source, the GLB can always be built again.
- Godot: import the GLB, in *Advanced Import Settings* select the skeleton and choose a BoneMap with `SkeletonProfileHumanoid` to share animations between figures. Set `idle`, `walk`, `run` and `wave` to loop.

## Limits, say them honestly

Only people in cartoon style: no animals, armour plates, robots or realistic faces. Mouth and brows are painted and do not move. A thing that is missing can often be built from a tool with other settings, otherwise tell the user.
