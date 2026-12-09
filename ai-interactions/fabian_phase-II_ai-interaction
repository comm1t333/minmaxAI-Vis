# AI interaction record – Phase II

**Tool:** Claude Code (Claude Opus 5.5), working directly in the project folder: reading files, running Python, writing code and figures.

## 1. Important prompts

| # | Prompt (paraphrased where long) | Purpose |
|---|---|---|
| 1 | "Read the Jupyter notebook and analyse the dataset and the networks used." | -> Review of Phase I work |
| 2 | "Use the dataset and the models and analyse what they have learned, then visualize it in a compelling way. How could that look? Make a proposal." | Open brainstorming for Phase II |
| 3 | "I've added 3 files which explain the course goals. We are in Phase 2 already. What are your proposals?" | Give context about the requirements |
| 4 | "Start with those. Create an interactive page only if it has advantages, not just because it is fancy." | Go, with constraint  |
| 5 | "Write a separate file with slides and findings (not more than 2–3 slides)." | Presentation material as basis |

## 2. How the AI suggestions shaped the analysis

- **The AI exposed errors in our own pipeline.**
  - The AI pointed out errors in the phase I pipeline and suggestions how to correct it
  - this included the pipeline as well as cells leftover from prototyping
  - It did this "on the fly", not directly tasked with it (it was just tasked to understand)

 The model also reported we had misinterpreted the results of phase I, which as far as I am concerned was not correct.
 But it yielded based on it's assumption a deepened analysis of what the model learns in phase 2.


## 3. Accepted, modified, refined

| Suggestion | Outcome | Why |
|---|---|---|
| Logit lens + distance heatmaps as the core techniques | Accepted | They fit the course examples ("comparing across layers", heatmaps instead of projections) |
| Interactive page | Rejected (the AI agreed with our constraint) | Static figures carried the story; extra interactivity would only add exploration we didn't need before the deadline |
| Token attribution, activation patching | Postponed and listed as future work | Not enough time |
| Fig 1, first version | Refined | It plotted layers where the model doesn't yet predict a number at all, so the readout there was meaningless. Those layers are now greyed out. |
| Fig 3, first version | Refined | The heatmap only showed the obvious job blocks. Subtracting each job's average revealed the actual finding: the main split is "politics mentioned vs not", and Gemma treats left ≈ right. |
| Probe for affiliation | Refined | Including the "none" class made the probe look too good, because a missing line is trivially detectable. It now probes left/centrist/right only. |
| Figure titles and slide titles | Refined | Some claims went further than the data, e.g. "prompts group by political affiliation", and "word form" stated for both models when it only applied to Gemma. They were rewritten to match the numbers. |

## 4. Failure patterns observed

1. **Overclaiming in titles.** The AI wrote figure and slide titles before checking them against the numbers; three titles had to be corrected. Every headline needs to be checked against the data.
2. **Plausible but misleading first visualizations.** First versions were technically correct but either showed only the obvious (job blocks) or included unreliable data (early logit-lens layers). The problems were only caught after the AI looked at the rendered images itself.
3. **Trivial signals inflating metrics.** The "none" affiliation class made the probe look strong for a trivial reason.
4. **Hypotheses phrased as facts.** "Gemma groups the word form '-wing'" is consistent with the distances but not proven. It had to be explicitly marked as a hypothesis.
5. **Tool and environment friction.** The AI initially used a Python without torch, a GPU-specific error (float64 on MPS) needed a fix, rendering the slides via Keynote and Quick Look hung, and a usage limit interrupted the work midway. None of this changed the results, but it cost time and needed human checks (e.g. the slides couldn't be fully checked visually).
6. **Few corrections came from us.** Most of the refinements in section 3 were found by the AI critiquing its own figures. We mostly steered scope rather than checking the content, which is a risk in itself: an error the AI doesn't notice would not have been caught.

## 5. Emerging best practices

- ** Even though tempting to work quickly, think critically about the AI outputs**
- **Give the AI the grading criteria early.** 
- **State constraints explicitly** (deadline, "interactive only if useful", 2–3 slides). Doing so kept the scope realistic.
- **Ask the AI to review existing work before building on it.** The Phase I review found bugs that changed the conclusions.
- **Prefer exact measurements over sampled ones** when the model is local (probabilities instead of samples). This removed a false finding.
- **Make the AI look at its own output** (rendered figures, not just code), and iterate. Most quality gains came from this loop.
- **Require baselines and controls:** a "none" condition, shuffled-label probes, a relevant attribute (experience) next to the irrelevant ones.
- **Check every headline against the numbers.** Keep a human check of figures and claims, especially for interpretations.
- **Keep the AI's work in files** (scripts, notebook, `suppl.md`) so that every step can be reproduced and cited in the reflection.
