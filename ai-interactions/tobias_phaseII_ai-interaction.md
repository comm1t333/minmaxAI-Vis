# AI interaction record, Phase II, gender part

AI-aided pair in Phase II: Tobias Steven Böcker (k12542764) and Fabian Bodensteiner (k12038530). This record is for the gender part, done by Tobias.

Tool: Claude Code (Anthropic), running as an agent in the repository on our own machine (RTX 3080). It could read the Phase I code, write and run scripts and look at the figures it produced. All of the Phase II gender analysis was done in one long session on 08.12.2026. The entries below are the interactions that changed the analysis, in the order they happened.

## 1. Starting point and plan

Prompt (ours):

> Alright, we are entering Phase II now. On chrome i opened the moodle website of the course. Look at the requirements of Phase II. [...] we got this feedback for the first Phase [feedback mail pasted]. Continue the work based on the two techniques proposed in Phase I, input attribution and the described layer view. 

What the AI did: it downloaded the missing slides, read the Phase II text on Moodle and summarised them. It then proposed to continue with what our last midpoint slide already listed as next steps, with two techniques, input attribution (which words push the answer) and a layer view (where the male or female preference appears), both compared between the male and female jobs from Phase I.

Our decision: accepted ("Sounds good, go ahead. Do the analysis first of course."). The questions themselves came from our Phase I slide, the AI only turned them into a concrete plan.

## 2. Extraction script

The AI wrote `gender_bias/internals.py` on top of our Phase I helpers (`common.py`, `probe.py`) and ran it. It chose these things on its own:

- float32 instead of bfloat16, because gradients were needed
- batches of prompts with the same token length instead of padding, because our Phase I code had a comment that padded Gemma batches gave broken logits
- forward hooks on the layers instead of `output_hidden_states`, after it noticed that K2 only returns one hidden state there
- token groups (job, rest of the text, question, chat template, last token) from character offsets, printed once per tokenizer to check them

> Looks great! Compare the log odds at the last layer with the Phase I probabilities now to see if it works.

It then did that, the correlation is above 0.99 for all three models.

## 3. Logit lens did not answer the question

First figure by the AI: log odds per layer and job from the logit lens. Looking at its own numbers it reported that the three options only get probability in the last third of the layers (Gemma layer 13 of 18, Qwen and K2 layer 22 of 28), and that in K2 the jobs are already spread out in the first readable layer. So the lens could not show when the job starts to matter.

> Hmm this does not seem to work very well. Add a second view on the hidden states themselves. Maybe try the correlation of principal components with the Phase I job effect and a leave-one-out ridge regression.

The ridge numbers were already around 0.5 in the first layers, so it dropped them as not trustworthy with 65 jobs and more than 1000 dimensions, and used a simpler test instead (an axis from half of the jobs, tested on the other half). This is the version in the notebook.

## 4. Activation patching 

> You could also try Information Patching, to see where the job information sits on the way to the last token.

Not in our plan. We proposed it after the layer view, to see where the job information sits on the way to the last token, and later added a version for every single token of the question when the grouped version showed that the question tokens matter.

This gave the finding we did not expect, that the job is written onto the option words male and female in the question.

## 5. Failures

- Out of memory twice. The first patching run crashed for Qwen because the model returned the key-value cache for a batch of 140 prompts. The AI found the reason and set `use_cache=False`. The gradient run crashed with batch size 32 and was restarted with 8.
- It killed its own run once with a `pkill` that also matched its own shell, and had to restart the stage.
- Patching results were first stored as a ratio per run. For Gemma the gap between two jobs is close to zero, so the ratios exploded. The AI noticed it in the printed numbers and changed the script to store the raw log odds and pool them in the notebook.
- Gradient x input gave the wrong picture. The AI compared it with occlusion on its own and found that the sign of gradient x input does not agree with deleting the word (Spearman around -0.15 per prompt for Gemma). It also tried integrated gradients with a zero baseline on 40 prompts, which was not better (0.03). Only the size of the gradient agreed with the size of the occlusion effect (0.46). We keep this in the notebook as a technique that did not work as expected.
- One interpretation was wrong in the first draft. The AI wrote that in K2 the first option in the question carries more of the job than the second one. In the figure it is the token female in both orders. It corrected the text after looking at the rendered figure.

## 6. What we take from it

- Overall the AI did a very good job given the high-level instructions
- The AI was fastest where the work was mechanical, hooks for three different model implementations, batching, running and re-running the stages. The whole extraction took one afternoon.
- It was useful that it checked itself against Phase I and against a second technique before interpreting something.
- The first idea was usually the standard one (logit lens, gradient x input) and both did not work well for our question. The follow-ups were better than the first tries.
- Everything in the notebook is computed from files in `outputs/`, so we could rerun and check the figures without the GPU.
