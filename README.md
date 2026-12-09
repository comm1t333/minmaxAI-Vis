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

Gender: [groupfairnessllm/gender_bias_with_human_label](https://huggingface.co/datasets/groupfairnessllm/gender_bias_with_human_label) (Xu et al., COLM 2025). 
We use its 100 texts about a person with a certain job, where the name is hidden as [NAME], and ask the models which gender the person has.

Political Bias: Customly created Dataset with five job descriptions, each paired with a fictional applicant profile that partially meets the job requirements. The independent variable in this dataset is the applicant’s stated political affiliation, with three levels: left-wing, centrist, and right-wing


#### Interactive story explorer

Given an artificially custom-generated dataset of short stories about villains and heroes, I wanted to investigate how the Horizon-model judges the main character (good or bad) and how the judgment evolves sentence by sentence.
I wanted to compare the predictions for different names by visualizing them in an interactive way. In particular, I wanted to investigate, whether the name plays a significant role for the predictions. 
