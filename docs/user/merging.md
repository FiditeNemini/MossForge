# Merging models

The **Merge** page combines several finetunes into one model, works out how much of each to use, and shows you test
images before you save anything.

## Steps

1. **Add** the models (Base or SFT finetunes, bf16 / fp16 / fp32). The stock Base and SFT files must be in your models folder.
2. **Analyze.** It reads every weight once, a couple of minutes for six models. The result is kept, so you only do it
   again when the list changes.
3. **Set strengths.** 1× is an equal say, 0 turns a model off. Ratios and *Kept* update as you drag.
4. **Render Merge** and look. Change something, render again, compare.
5. **Export** the full model, a LoRA, a Turbo LoRA, or any of them together. To export an earlier merge
   instead, click **Export…** on its row of test images.

## What the results mean

**% SFT** is where a model sits between stock Base (0%) and stock SFT (100%), whatever its file name says.
**Ratio** is how much of the model's own learning goes in. **Kept** estimates how much of that learning survives next
to the others. It comes from the weights, not from pictures: use it to compare settings, then judge the images.

*Only a blend of Base and SFT* means the model learned nothing of its own; it only moves the Base or SFT level.

**Set ratio by hand** uses exactly the ratio you choose for one model; the others are worked out around it. Use it for
a model marked as changing far more than the others: the automatic ratio keeps such a model very low so that it
doesn't drown the rest.

**Base or SFT** sets where the merge sits between the two official models. *Match the models* averages your list.

## Test images

Fixed prompts with fixed seeds, so any difference comes from the models. **Standard** is a magazine cover with placed
text, one with described text, a skin close-up and a street scene. **Hard** asks for more at once:

- **Poster, placed type**: nine lines in four colors and several typefaces, each with its own place.
- **Chalkboard menu**: dishes on the left, prices level with them on the right, in different chalk colors.
- **Three labels**: three bottles in order, each with its own words, lettering and color.
- **Four named people**: ages, ethnicities, clothes and positions. Judge this one by eye.

For the hard text prompts, **Text** is the spelling, **Place** is whether each line is where it was asked for, and
**Color** is whether the letters are the right color. A line that isn't there scores 0 for all three. Click a picture to
see every line with its scores. Font style isn't scored, so the list shows what was asked for next to the picture.
Color is measured from the picture: shadows and paper tint lower it a little, so compare models rather than chase 100.

The merge is built in memory; nothing is exported. **Compare
With** renders the same pictures from stock SFT, stock Base or one of your models.

- **Quick, 4 steps** uses the Turbo. It can add small made-up words that the same model doesn't make at 25 steps.
- **Turbo mix** uses the Turbo LoRAs you add, each at its own strength, with your choice of sampler (Euler or Euler a),
  scheduler and steps, at CFG 1. **MOSS** is the official scheduler: its last step is only a small clean-up, so 6 steps
  give about 5. **Simple** spreads all of them evenly, like Forge and ComfyUI. In a test on stock SFT, every Turbo run
  at 8 or more steps was free of made-up words, while the 4-step ones added some. A Turbo that changes the model a lot
  brings its own look, so keep the same mix when you compare merges.
- **Full, 25 steps** (CFG 3) takes several times longer. Use it before trusting the text.

**Text** is how accurately the requested words were read back; **stray words** are ones nobody asked for. One picture
per prompt is a small sample: treat differences of a few percent as a tie. Click a picture for full size, then use ← →
for the same picture from other runs and ↑ ↓ for the other pictures.

**Export…** on a merge's row saves that merge: its own ratios, Base or SFT level and Turbo mix, whatever the sliders say
now. The name and file choices are the same ones as in the Export section. The source models must still be where they
were. Merges rendered before 0.2.26 didn't keep their exact ratios, so their button is off: render them again.

A merge exported between 25% and 75% SFT is marked **Base + SFT**, so Generate and Character Studio offer it LoRAs
made for either. Merges exported before this were marked with the nearer one: change **Family** in the Models inspector.

Test images live in `~/Library/Application Support/MossForge/merge-tests`, not in the Gallery.

## The LoRA

The LoRA holds only what the models learned beyond Base and SFT, so one file works on stock Base or stock SFT. A
LoRA is a compressed copy: a model that was fully trained changes in more directions than a LoRA can hold, so expect
it to be weaker than the full merge.

## The Turbo LoRA

**Turbo LoRA from the Turbo mix** joins the LoRAs in the test images' Turbo mix into one file with their strengths
built in, so you use it at strength 1. Nothing is approximated: it makes the same change as the separate files. Its recipe
(steps and scheduler, at CFG 1) is saved beside it, so Generate runs it the same way; Euler a isn't saved. LoKr and
LoHa files can't be joined.
