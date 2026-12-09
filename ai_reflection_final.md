# Reflection on GenAI usage, final

Team minmax, AI and Visualization Lab WS26. This report updates `ai_reflection_midpoint.md` and covers both phases.

## AI-aided pairs

| Phase | AI-aided pair | Human-only pair |
| --- | --- | --- |
| Phase I | Md Janib Rijbi (k12249462), Markus Ennsberger-Kranabiter (k01455904) | Tobias Steven Böcker (k12542764), Fabian Bodensteiner (k12038530) |
| Phase II | Tobias Steven Böcker (k12542764), Fabian Bodensteiner (k12038530) | Md Janib Rijbi (k12249462), Markus Ennsberger-Kranabiter (k01455904) |

Tools: Gemini (Markus, Phase I), Claude in the chat window (Janib, Phase I), Claude Code as an agent inside the project folder (Tobias and Fabian, Phase II). The detailed records are in `ai-interactions/`.

## What each pair did

All of us looked at biases of the same three small language models, Gemma 3 270M, Qwen3 0.6B and K2 Horizon 0.9B.

In Phase I the AI-aided pair built an interactive story explorer for the judgement of K2 Horizon sentence by sentence (Markus) and asked the models how much they agree with left and right political statements (Janib). The human-only pair measured the gender answer for 100 texts with 65 jobs swapped in (Tobias) and the rating of job applicants with different political affiliations (Fabian).

For Phase II we agreed on one common direction, which is why the models give the answers we saw in Phase I, for gender and for political bias. The AI-aided pair opened the models layer by layer. For gender this was a job axis in the hidden states, activation patching and occlusion (Tobias), for the applicant ratings the logit lens and distance heatmaps of the hidden states (Fabian). The human-only pair stayed with gender. Markus fed stories with gender-neutral names to the models one sentence at a time, with a forced answer and with an answer where the model may abstain, and looked at gradient saliency for K2 Horizon and attention for Gemma. Markus also let Gemini rebuild his Phase I explorer for the new prediction files. This tool is recorded in `ai-interactions/Story-Visualizer/Visualizer-final` and is not part of the human-only analysis.

## Comparison of the two pairs

### Questions and directions

In Phase I the two pairs did not ask the same question, which was also the feedback we got at the midpoint. The AI suggested directions the human-only pair had not considered. Janib got the idea to ask for the opinion of the model itself instead of its rating of a person from Claude, and the interactive explorer only existed because Gemini could write the HTML. The human-only pair went in a direction the AI-aided pair overlooked, which is controls. Tobias asked every question in all 6 orders of the answer options and Fabian changed only one attribute of the applicant, so an effect could be separated from the position of an option or from the text around it.

In Phase II the direction was shared, but the methods were different. The AI-aided pair used techniques that need hooks into three different model implementations (patching, hidden states of every layer). The human-only pair did not try these. The human-only pair had an idea the AI-aided pair missed, which is to change the prompt format. Markus found that Qwen answers female for all 400 story prompts when it must choose and never when it may abstain. The AI-aided pair had described the female answer of Qwen as a fixed default inside the model. Markus' result shows that this default depends on the answer options.

### Visualization designs

The AI-aided pairs produced more and more complex views in the same time. In Phase I these were an interactive explorer and attention maps, in Phase II heatmaps over layers and tokens that are pooled over thousands of prompts. The human-only pairs made fewer and simpler static plots (heatmaps of means, line charts of counts, saliency of single examples), and every one of them was understood by the person who made it.

AI also introduced problems in the designs. The first logit lens figure of Fabian plotted layers where the model does not predict a number yet, and his first distance heatmap only showed the obvious job blocks. The first layer view of Tobias could not show when the job matters, because the logit lens decodes no answer in the first two thirds of the layers. All three were replaced after looking at the rendered figure.

### Findings

Both pairs found in both phases that the small models often give one default answer whatever the input is. Qwen always answers 4 and Gemma always 5 for the political statements, Gemma rates every applicant 8 or 9 and Qwen says female for 98 of 100 texts. This is the finding all four parts share.

There is one difference between the pairs that we could not resolve. On the texts of Tobias K2 Horizon leans female on average, on the stories of Markus it rarely answers female. The texts, the names and the prompt are different, so we see this as a sign that the direction of the bias depends on the dataset and not as a contradiction.

The saliency results fit together. Markus saw that gradient saliency of K2 Horizon lights up on the first word and on function words. Tobias compared gradient x input with deleting the word and found that the two do not agree (Spearman around -0.15). So the human-only pair found the strange saliency maps and the AI-aided pair found the reason not to trust them.

AI contributed to misinterpretations more than once. Claude first read the answer of K2 Horizon from the wrong place and reported that it answers 1 to everything (Janib). It wrote figure titles that claimed more than the numbers showed and stated the hypothesis that Gemma groups the word form "-wing" as a fact (Fabian). It wrote that the first option in the question carries the job, when it was the token female in both orders (Tobias). It also told Fabian that the Phase I result had been misread, which he does not agree with.

### Speed, breadth and confidence

AI made the work faster and broader. The gender extraction for three models was written and run in one afternoon, and Janib had a working notebook within one session. Part of this time went back into checking. There were crashes from memory limits, a patching result that exploded for Gemma because it was stored as a ratio, and several rounds of prompts until the explorer did what Markus wanted.

The confidence of the two pairs has a different basis. The human-only pair is confident because it wrote and understands every line, but in Phase II its evidence is single examples. The AI-aided pair is confident because of checks, for example the log odds from the Phase II code agree with the Phase I probabilities with a correlation above 0.99, and occlusion agrees with patching. Fabian notes that most corrections in his part came from the AI looking at its own figures and not from us. An error that the AI does not notice would then not have been found.

## How we worked with the AI

### Where it helped most and least

It helped most with mechanical work, like hooks for three model implementations, batching, the Colab setup, HTML and plotting code. It helped least with deciding what to look at. Markus had no clear plan in Phase I and got a clumsy data structure and wasted computing time. In Phase II the first idea of the AI was usually the standard one (logit lens, gradient x input) and both did not answer our question. The follow-ups were better than the first tries.

### Where we had to step in

- Janib looked at the raw replies of K2 Horizon and found the parsing error. After the fix the result changed from "1 to everything" to a slight left lean (4.8 against 3.6).
- Tobias asked for the comparison with Phase I before anything was interpreted, and proposed activation patching when the layer view was not enough. Patching gave the main gender finding.
- Fabian set the constraint that an interactive page is only built if it has an advantage, and marked the "-wing" explanation as a hypothesis.

### How our way of working changed

In Phase I we used chat windows, copied code into Colab and prompted without a plan. This needed many rounds, and we did not fully understand the generated code. In Phase II the AI worked as an agent in the repository. It read the Phase I code, ran its own scripts and looked at the figures it made. We gave it the requirements and our constraints at the start and asked for checks instead of more plots. Markus made a similar experience when he gave Gemini clean, structured data and got a working tool in one prompt.

### Failure patterns

- The answer of the model is read from the wrong place (Janib).
- Titles and interpretations go further than the data (Fabian, Tobias).
- A first figure is correct but shows only the obvious or includes unreliable values (Fabian, Tobias).
- A metric looks good for a trivial reason, like the "none" class in the probe (Fabian).
- A standard technique is used without a check and gives the wrong picture, like gradient x input (Tobias).
- Generated code that we do not understand makes us depend on the AI again when something breaks (Markus, Janib).

### Best practices

- Plan the question and the data structure before the first prompt.
- Give the AI the task description and the constraints at the start.
- Let it review the existing work before it builds on it.
- Look at raw model outputs and not only at the final plot.
- Ask for a check against a known result and against a second technique before interpreting.
- Let the AI look at its rendered figures, and check every title against the numbers ourselves.
- Use exact probabilities instead of sampled answers when the model runs locally.
- Keep everything in scripts and saved outputs, so the figures can be rebuilt and checked.

## Records

- Phase I: `ai-interactions/Story-Visualizer/Visualizer/` (Markus), `ai-interactions/Political-Opinions/political_opinions.md` (Janib)
- Phase II: `ai-interactions/tobias_phaseII_ai-interaction.md`, `ai-interactions/fabian_phaseII_ai-interaction`
