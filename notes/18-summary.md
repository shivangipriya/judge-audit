# Paper notes (Zheng et al., 2023, arXiv:2306.05685)

1. Problem: can a strong LLM act as a judge of chat-assistant answers, and how closely does it match human preferences?
2. Data used here: MT-Bench human judgments (80 questions, 2 turns, 6 models; expert-labeller votes) and GPT-4 pairwise verdicts. CC-BY-4.0.
3. Model: none is trained. GPT-4 verdicts are taken as released.
4. Evaluation: agreement = chance that two randomly chosen different judges agree on a random comparison (appendix D.3). Setup S1 counts ties, S2 drops them.

Applicability: no training, so no training time, hardware or hyperparameters. Reproduced: the S2 and S1 agreement counts for turn 1 and turn 2 (vote counts equal Table 5).
Not reproduced: Chatbot Arena data, single-answer grading, the human-majority judge (appendix D.3), position-bias experiments (section 3).
