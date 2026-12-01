# Fine-tuning Mistral-7B for safety classification

Cornell CS 6787 · Advanced Machine Learning Systems · Spring 2026  
Shriya Sudhakar, Rayhan Khanna, and Jacqueline Cai

[Read the full project report (PDF)](./report.pdf)

We compared full fine-tuning, LoRA, and QLoRA on Mistral-7B using WildGuardMix. The model classified whether a prompt was harmful, whether a response was harmful, and whether the response refused the request. We evaluated how the choice of fine-tuning method affected classification accuracy, GPU memory use, training time, and performance on tasks outside the training set.

## Results

- **Safety classification:** All three methods achieved 0.86–0.87 overall macro-F1 on WildGuardMix. We also evaluated performance on adversarial examples and harmful-prompt detection on HarmBench.
- **Compute costs:** Averaged across adapter ranks 8, 16, and 32, QLoRA reduced peak training memory by 46%, peak inference memory by 68%, and training time by 74% relative to full fine-tuning.
- **Capability retention:** Despite the similar safety-classification scores, full fine-tuning reduced MMLU accuracy from 60% to 27% and brought GSM8K accuracy down to 1.5%. LoRA and QLoRA better preserved performance on both benchmarks.
- **Checkpoint selection:** We used loss on the WildGuardMix test split to select the LoRA and QLoRA checkpoints, then reported macro-F1 on that same split.

## Code

| Task | Scripts |
| --- | --- |
| Full fine-tuning | [`script_fullft.py`](./script_fullft.py) |
| LoRA and QLoRA training | [`script_lora.py`](./script_lora.py), [`script_qlora.py`](./script_qlora.py) |
| Safety-classification evaluation | [`eval_lora_baseline_ft_f1.py`](./eval_lora_baseline_ft_f1.py), [`eval_qlora_f1.py`](./eval_qlora_f1.py) |
| Out-of-distribution evaluation | [`eval_ood.py`](./eval_ood.py) |
