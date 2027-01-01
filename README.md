# AI Character Builder

A tool that lets AI models build low-poly cartoon characters. A character is a short text file. The tool turns it into one flowing 3D figure with painted texture, clothes, hair, skeleton and animations. Variants are compared in the browser, and what you like or dislike goes back to the AI.

![Examples](examples/characters.png)

## Install

```powershell
uv tool install --editable .
```

To use it in every project, copy the skill and the command to your Claude folder:

```powershell
Copy-Item -Recurse -Force .claude\skills\character-designer $HOME\.claude\skills\; Copy-Item -Force .claude\commands\Character_Design.md $HOME\.claude\commands\
```

Then write in Claude Code: `/Character_Design five villagers for my farm game`.

## By hand

```powershell
characterdesigner new mia --sex female --outfit casual --hair bob
```

```powershell
characterdesigner render mia.character.yaml
```

```powershell
characterdesigner gallery
```

| Command | What it does |
|---|---|
| `list`, `show`, `describe` | what is ready to use, as text or picture |
| `new`, `check`, `render`, `compare` | write a character, find mistakes, look at it |
| `vary` | variants with other hair, colours, clothes, face, body |
| `review`, `feedback` | choose variants in the browser, read the answers |
| `gallery` | everything made so far, with 3D view and editor |
| `export` | GLB with skeleton and animations for Godot, Unity, Unreal, Blender |

## A character

```yaml
name: Tim the farm boy
style: farm
hair: {style: short_messy, color: hair_auburn, front: 0.6, sides: 0.25}
outfit: farmer
```

More in [examples/characters](examples/characters), all rules for the AI in [SKILL.md](.claude/skills/character-designer/SKILL.md).

## How it works

- **Body:** one connected mesh from numbers (height, head size, belly, jaw and so on), smoothed with Catmull-Clark subdivision, so no glued parts.
- **Clothes:** a copy of the skin that is moved outwards, cut and sewn. Layers know each other, hidden skin is removed.
- **Hair:** a closed shell with locks, plus single locks, tails, braids, buns and beards.
- **Paint:** folds, seams, patterns, face and soft shadows are painted into one texture.
- **Skeleton:** bones with the names of Godot's humanoid profile, extra bones for long hair, capes and things in the hand.

Every setting is declared once in Python. Checks, `describe` and the controls in the browser come from there.

| Folder | Content |
|---|---|
| `body`, `clothes`, `hair`, `paint` | the building tools |
| `presets` | styles, garments, hairstyles and outfits as text, easy to extend |
| `output` | pictures and GLB |
| `review` | board, gallery and web page |

## Tests

```powershell
uv run pytest
```
