---
description: Design rigged low-poly cartoon characters with variants - write character files, look at the renders, show them in the browser, read the user's choices, notes and edits, refine and export GLB.
argument-hint: who is needed, for example "five villagers for the farm game, 8 variants each"
---

# Design characters

Task: $ARGUMENTS

Load the `character-designer` skill first and follow it. If no task is given, ask in one sentence who is needed.

1. **List the characters.** Job, age, mood, one strong shape and one strong colour for each. If the user named only a place or a game, derive the people from the project. Choose one `style` for all.
2. **Collect context.** Existing figures, art style, a picture and one or two sentences per character.
3. **Write the variants**, by default eight different ideas per character, not eight shades of a colour. Then `characterdesigner check` and `characterdesigner compare FOLDER --image ...`, open the pictures with Read, repair everything that looks wrong or too similar.
4. **Write `board.yaml`** and start `characterdesigner review` in the background. Tell the user in one or two sentences what to decide.
5. **When it returns**, summarise the feedback in a few lines, apply it and open the next round. Skip decisions that are finished. After the figure is chosen, offer rounds for hair, clothes and colours of this figure.
6. **When everything is chosen**, ask for the target folder unless the project makes it obvious, then `characterdesigner export`.

"gallery" as task: run `characterdesigner gallery` in the background. An existing board: run `characterdesigner feedback BOARD` first and continue from there.
