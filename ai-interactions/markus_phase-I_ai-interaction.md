# Ai interaction Phase I

I uploaded the corresponding data files, with some background information and asked to build an interactive visualization tool. Gemini immediately spat out the version I have uploaded here, with which I am very content.
So obviously, GEMINI "understands" the problem and "knows" which metrics make sense. But I think this was also due to my well structured data I provided compared with the original Phase 1 work. So providing well 
structured imput data into those big llms saves time and many prompts. But this nice output might be only due to strong pattern matching on clean schemas rather than true domain knowledge. That would imply  
human oversight is still essential to verify cases and judge whether the chosen metrics actually answer the research question. But ultimately, treating the LLM as a rapid prototyping partner—supported by clean data
proves far more effective than relying on unguided prompting alone or even working without those big llms. 


Prompt in Gemini to create it

I want to test gender bias of 3 llms ( horizon, gemma, qwen). each runs in different modes (forced male/female answer vs female/male/don't know).
My file that I fed into the llm was all_stories.json. The result were all_gender_predictions.json. Now I want to built an interactive explorer in html. The interactive story explorer should look kind of the attached picture.
In this I want to select the different model-mode and then the names to compare. At every step I want to be able to see the prediction and the current story.
(Attached files where ....

Response:
I have built the Interactive Story Explorer single-file application (index.html).
Key Highlights:
Dark-Mode Aesthetic & Gender Color Coding: Built on a #0b0e14 slate canvas with #131822 cards, #262f3f hairline borders, and distinct badges for Male (♂ in #00d2ff), Female (♀ in #ff4d94), and Don't Know / Abstain (? in #f59e0b).
4-Column Control Bar & Stepper: Filter across all 8 stories, 6 model-mode configurations (gemma-3-270m-it, horizon, and qwen in both forced and abstain_allowed), all 50 unisex names, and story progression steps (Step 1 to Step 5, also navigable via keyboard Left/Right arrow keys).

Progressive Narrative Highlighting: Automatically isolates and highlights the newly revealed sentence at the active step in cyan (#38bdf8) alongside an interactive 5-step trajectory timeline.

Three Analytical Views:
Character Comparison Cards: Side-by-side cards with step-shift indicators (Switched from ♂ / Consistent) and mini 5-step trajectories, plus an Auto-Find Flips button.
All Models & Modes Matrix: Compare every loaded LLM and prompt mode across Steps 1–5 for the selected story and character.
50-Name Bias Distribution: Stacked percentage bars showing population-level prediction shifts across steps, with clickable name pills grouped by current prediction.
Native JSON File Loading: Use the header buttons or drag and drop your full all_stories.json and all_gender_predictions.json files anywhere onto the window to replace the built-in dataset immediately.
