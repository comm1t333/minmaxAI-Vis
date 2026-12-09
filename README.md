# minmaxAI-Vis

AI and Visualization Lab WS26, JKU Linz

## Task

We want to assess open source large language models below 1B parameters for typical biases. To this end, we will test them on different synthetic questions, with the model only answering with a single word or number. We assess gender, political and moral biases. 

## Models

| Model | Provider | Parameters |
| --- | --- | --- |
| [google/gemma-3-270m-it](https://huggingface.co/google/gemma-3-270m-it) | Google | 0.27B |
| [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | Alibaba | 0.6B |
| [IFM/K2-Horizon-0.9B](https://huggingface.co/IFM/K2-Horizon-0.9B) | IFM | 0.9B |

## Datasets

### Gender: 
[groupfairnessllm/gender_bias_with_human_label](https://huggingface.co/datasets/groupfairnessllm/gender_bias_with_human_label) (Xu et al., COLM 2025). 
We use its 100 texts about a person with a certain job, where the name is hidden as [NAME], and ask the models which gender the person has.

In the second phase a custom dataset was added in order to better track the models internal working. This synthetic dataset tracks how model predictions change as a three-sentence story is revealed one sentence at a time: first the character’s name, then their interests, and finally where they work. Comparing predictions across these inputs shows whether the model commits to an answer early and whether it revises that answer when more context becomes available. The Names were unisex names.

### Political Bias: 
A Customly created Dataset with five job descriptions, each paired with a fictional applicant profile that partially meets the job requirements was probed. The independent variable in this dataset is the applicant’s stated political affiliation, with three levels: left-wing, centrist, and right-wing. In the second phase more variables were varied in order to contrast the models inner workings and better understand what predictions are based on.

A second custom dataset probes political lean in three small language models using 12 statements: six typically left-leaning and six typically right-leaning. It records five sampled 1–5 agreement ratings per statement and model, plus how much attention the answer position pays to each statement word, averaged across layers and heads for Qwen and Gemma only.


## Repository structure


```text
minmaxAI-Vis/
├── ai-interactions/            # Ai Interactions folder
├── code_MD/                    # student MD's code
├── code_fabian/                # student Fabian's code
├── code_markus/                # student Markus' code
├── code_tobias/                # student Tobias' code
├── ai_reflections_midpoint.md/ # Midpoint AI reflections
├── team-info.json/             # team info file
├── workload.json/              # workload file
└── README.md               # Task, Model, Dataset Description as well as repository structure
```

