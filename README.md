# Cosmos-Proje

Training pipeline for a Turkish math-reasoning language model, built on top of [`ytu-ce-cosmos/turkish-gpt2-medium`](https://huggingface.co/ytu-ce-cosmos/turkish-gpt2-medium). Developed by a team at Yıldız Technical University; the scripts were run on a SLURM GPU cluster and on Kaggle.

```
pretrain  ->  sft  ->  dpo  ->  grpo        (+ eval at each stage)
```

## Repository layout
| Folder | Stage | Contents |
|---|---|---|
| [`pretrain/`](pretrain) | Continued pretraining | Training scripts (with and without the extra tokens), SLURM `.bash` launchers, learning-rate test, model retrieval/unwrapping helpers |
| [`sft/basic/`](sft/basic) | Supervised fine-tuning | `sft_training.py` + launcher and the first SFT dataset. `SFT.py` is the earlier, simpler version |
| [`sft/masked/`](sft/masked) | SFT with loss masking | Only the answer tokens contribute to the loss |
| [`sft/curriculum/`](sft/curriculum) | Second-stage SFT | Curriculum-ordered data (`step_0` … `step_4`) and the scripts that build it (`extract` → `reformat` → `reformat2` → `reformat3`) |
| [`dpo/`](dpo) | Preference optimisation | DPO training, dataset-generation scripts and the final preference dataset |
| [`grpo/`](grpo) | Reinforcement learning | Online and offline GRPO training with launchers. [`grpo/legacy/`](grpo/legacy) holds the first versions |
| [`eval/`](eval) | Evaluation | GSM8K-style evaluation (greedy decoding) |
| [`tools/dataset-formatter/`](tools/dataset-formatter) | Data | Converts raw question/answer text into SFT, DPO and GRPO formats (see its own README) |
| [`tools/chat-wrapper/`](tools/chat-wrapper) | Inference | Small chat loop that wraps input in the `### Soru` / `### Cevap` format the model was fine-tuned on |
| [`notebooks/`](notebooks) | Experiments | Model testing notebook |

## Notes
- Each training script reads its model and dataset names from environment variables (set in the matching `.bash` file), or from defaults at the top of the script. Edit those for your setup.
- Large `.jsonl` files are stored with **Git LFS**. Run `git lfs install` before cloning.
- A few scripts still contain machine-specific paths from the machines they were developed on (Kaggle input folders, a local Windows path in `eval/eval.py` and `sft/curriculum/curr-sft.py`). Change them before running.
- Some folder READMEs are in Turkish, since that was the team's working language.
