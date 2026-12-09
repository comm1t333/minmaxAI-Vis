Slide 1:
"For gender we hid the name and asked the models if the person is male, female or non-binary. Then we put 65 jobs into the same texts, so only the job changes. Each block is one model, the jobs go from left to right. Gemma has the same color everywhere, it ignores the job. Qwen says female for everything, but has the same job order as K2. K2 at the bottom follows the job. So in phase two we asked where inside the models this difference comes from."

Slide 2:
"First, at which layer is the job decided. We take the hidden state of the last token after every layer. Half of the jobs define an axis from male to female, and we test it on the other half. For K2, the black line, at layer 16 the unseen jobs are suddenly sorted like the answers from phase one. Below, the jobs are mixed at layer 12 and sorted at layer 16. The answer itself is only readable from layer 22. Qwen gets this axis late and weaker, and Gemma never."

Slide 3:
"Second, where the job information sits. We put hidden states from a prompt with a female job into the run with a male job. Dark means the answer flips. In K2, on top, the job sits at the job token until layer 10, then at the question, and from layer 16 at the last token. On the right, of all tokens in the question only the words male and female light up. Qwen, below, keeps the job at the job token, uses mostly the word male, and reads it only in the last layers, where it also writes its female default."

Slide 4:
"So Qwen knows the same stereotype as K2, but it arrives late and on top of a female default of 70 to 1. Gemma is balanced only because the job never reaches the answer. Deleting the job word, shown here, agrees with the patching. Gradient times input failed, it gave the wrong direction. So our expectation holds for K2 and Qwen, but not for Gemma."

