# Reproduction guide

[Project overview](../README.md) · [LCU](../LCU/README.md) · [Diagnostics](../diagnostics/README.md)

Commands below start at the repository root. Parenthesized commands change directory only within that invocation. Model experiments use Linux and CUDA; the LCU example runs without a GPU.

## 1. Environment

```bash
conda create -n latentmas python=3.10 -y
conda activate latentmas
pip install -r requirements.txt
```

The core environment pins PyTorch 2.6.0 and Transformers 4.57.3. SDE and C2C retain their own dependency specifications in `systems/SDE/requirements.txt` and `systems/C2C/environment.yml`. Install those methods in separate environments as required by their READMEs. Cipher uses its upstream environment.

Model weights and benchmark resources are loaded by each system. A MedQA JSON fixture is included in `systems/LatentMAS/data/`. C2C fuser weights must be downloaded separately and their paths filled into `systems/C2C/audit_cfg/*.yaml`.

## 2. LCU core

```bash
python LCU/lcu.py
```

This runs illustrative scores through the decision rule. For numerical helpers, install NumPy. See [the API overview](../LCU/README.md).

## 3. Small LatentMAS evaluation

```bash
(cd systems/LatentMAS && python run.py --method baseline --model_name Qwen/Qwen3-4B --task gsm8k --max_samples 4 --max_new_tokens 2048 --generate_bs 1 --seed 1)
(cd systems/LatentMAS && python run.py --method latent_mas --model_name Qwen/Qwen3-4B --task gsm8k --max_samples 4 --latent_steps 10 --max_new_tokens 2048 --generate_bs 1 --seed 1)
```

These four-question examples exercise the runners. Full experiments use the complete selected evaluation set.

## 4. Main accuracy evaluation

```bash
(cd systems/LatentMAS && python run.py --method baseline --model_name Qwen/Qwen3-14B --task gpqa --max_new_tokens 8000 --generate_bs 1 --seed 1)
(cd systems/LatentMAS && python run.py --method latent_mas --model_name Qwen/Qwen3-14B --task gpqa --latent_steps 10 --max_new_tokens 8000 --generate_bs 1 --seed 1)
(cd systems/LatentMAS && python run.py --method text_mas --model_name Qwen/Qwen3-14B --task gpqa --prompt sequential --max_new_tokens 8000 --generate_bs 1 --seed 1)
```

Tasks include `gsm8k`, `aime2024`, `gpqa`, `arc_challenge`, `medqa`, `mbppplus`, and `humanevalplus`. Use seeds 1, 2, and 3 for the main evaluation. Select `--prompt hierarchical` for the hierarchical code-task setup.

## 5. Channel interventions

Use the HF runner with matching settings for ON, OFF, and shuffle:

```bash
(cd systems/LatentMAS && python run.py --method latent_mas --model_name Qwen/Qwen3-14B --task gpqa --latent_steps 10 --max_new_tokens 8000 --generate_bs 2 --seed 1)
(cd systems/LatentMAS && python run.py --method latent_mas --model_name Qwen/Qwen3-14B --task gpqa --latent_steps 10 --max_new_tokens 8000 --generate_bs 2 --seed 1 --ablate_channel)
(cd systems/LatentMAS && python run.py --method latent_mas --model_name Qwen/Qwen3-14B --task gpqa --latent_steps 10 --max_new_tokens 8000 --generate_bs 2 --seed 1 --shuffle_channel)
```

## 6. Representation and attention probes

```bash
python diagnostics/latentmas/e2_decode.py
python diagnostics/latentmas/e3_attention_matched.py
python diagnostics/latentmas/lex_sem.py
python diagnostics/latentmas/attn_probe.py
```

Models, step counts, offline-cache settings, and sample counts are configured in each probe. The [diagnostic index](../diagnostics/README.md) lists variants for DeepSeek, longer latent runs, cross-model transfer, and attention controls.

## 7. Self-consistency and sweeps

```bash
python experiments/self_consistency.py --model_name Qwen/Qwen3-14B --task medqa --K 4 --max_samples 300 --max_new_tokens 4096 --generate_bs 1 --seed 1
bash experiments/scripts/authorcfg_baseline.sh 0
bash experiments/scripts/authorcfg_latent.sh 0
bash experiments/scripts/authorcfg_text.sh 0
bash experiments/scripts/authorcfg_ablate.sh 0
bash experiments/scripts/authorcfg_eff.sh 0
```

The sweep scripts select task-specific budgets and batch sizes. Review their Conda path, GPU memory assumptions, and task lists before running. Result tables and logs are written at the repository root. Table formatting helpers live in `experiments/analysis/` and read the original named TSV files there.

## 8. SDE

After setting up the SDE environment:

```bash
python diagnostics/sde/sde_lcu_probe.py
(cd systems/SDE && bash scripts/sde_sweep.sh 0)
```

The sweep covers twelve fields, channel-on/off conditions, and five repeats. Additional launchers remain under `systems/SDE/`. Normal runs leave `SDE_ABLATE` unset. See [SDE's README](../systems/SDE/README.md) for its data and model setup.

## 9. Cipher

Obtain the upstream Cipher project and install its dependencies. Copy `diagnostics/cipher/cipher_lcu_probe.py` and `diagnostics/cipher/config.yml` into the upstream checkout, then execute the probe there. See [Cipher setup](../diagnostics/cipher/README.md).

## 10. C2C

Follow [the upstream setup](../systems/C2C/README.md), download the official `nics-efc/C2C_Fuser` checkpoint, and replace checkpoint-path placeholders in `systems/C2C/audit_cfg/`. Run its evaluation harness from `systems/C2C/` with the selected audit configuration. Its method implementation, configuration names, and internal directory layout are retained.

## Outputs and attribution

Model checkpoints and experiment output files are not bundled. Scripts print measurements and/or write local results according to their original behavior. Retain the run configuration alongside generated output when comparing methods. Upstream license notices are in each system directory and [NOTICE](../NOTICE).
