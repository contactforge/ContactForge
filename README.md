<h1 align="center">ContactForge: Amortizing Dexterous Skill Learning<br>via a Shared Contact-Centric World Model</h1>

<p align="center">
  Lifang Liang<sup>*</sup> &nbsp;
  <a href="https://lycui.com/">Leiyao Cui</a><sup>*</sup> &nbsp;
  <a href="https://leleucla.github.io/">Lecheng Ruan</a><sup>†</sup> &nbsp;
  <a href="https://zihangzhao.com/">Zihang Zhao</a><sup>†</sup>
</p>

<p align="center">
  HEC Future Lab<br>
  <sup>*</sup> Equal contributors &nbsp; <sup>†</sup> Corresponding authors
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.11705">arXiv</a> &nbsp;|&nbsp;
  <a href="https://arxiv.org/pdf/2612.11705">PDF</a> &nbsp;|&nbsp;
  <a href="https://contactforge.github.io/">Project Page</a>
</p>

![ContactForge overview](assets/images/teaser.png)

ContactForge learns dexterous manipulation policies using a shared world model supervised by per-point contact distances. During Joint Skill Acquisition, sequences share one world model, while each sequence has its own policy and critic. During Incremental Skill Acquisition, each new sequence uses the learned world model to initialize acquisition of a new policy.

The code has two parts: `preprocessing/` prepares the data, and `training/` uses the prepared data for Joint Skill Acquisition and Incremental Skill Acquisition. This release provides `pick_and_place` configurations for the SHARPA hand.

## Installation

Create a Conda environment using the software versions below. The dependencies in `requirements.txt` are pinned to the versions used in our experiments.

| Component | Version |
|---|---|
| Python | 3.12.16 |
| CUDA Toolkit | 13.0 (nvcc 13.0.88) |
| PyTorch | 2.14.1+cu130 |
| MuJoCo / MuJoCo Warp | 3.11.0 / 3.11.0 |
| Warp | 1.16.0 |

Run from the repository root:

```bash
conda create -n contactforge python=3.12.16 pip -y
conda activate contactforge
conda install -c nvidia cuda-toolkit=13.0 -y
python -m pip install -r requirements.txt
python -m pip install -r preprocessing/requirements.txt
```

`requirements.txt` specifies the PyTorch package index for CUDA 13.0. `preprocessing/requirements.txt` contains additional dependencies for IK and dataset downloads.

## Data Preprocessing

### Download the Dataset

We use [DexHOI](https://huggingface.co/datasets/Leiyao-Cui/DexHOI). After obtaining access, sign in to Hugging Face and download the data:

```bash
hf auth login
bash preprocessing/download_dataset.sh data/raw/DexHOI
```

The download includes all subjects and tasks, retaining MHR hand parameters, object poses, object meshes, camera calibration, and model resources. RGB videos, masks, and MANO parameters are excluded. Subject and recording names follow the dataset's anonymized identifiers.

### Generate Robot Reference Trajectories

```bash
python preprocessing/split_dataset.py --raw-root data/raw/DexHOI --available-only
python preprocessing/prepare_dataset.py --task pick_and_place --split candidates --hand sharpa_w01 --device cuda:0 --available-only
```

The preprocessing pipeline:

1. Extracts grasping segments from each recording using fixed start and end frames, and writes segment JSON files. The source frame rate is 400 Hz; both endpoints are included.
2. Decodes the MHR hand model and uses retargeting and IK to generate robot reference joint trajectories.
3. Resamples robot trajectories to 60 Hz and generates positions, velocities, simulation scenes, and contact labels for 2,377 points.

**IK runs offline during preprocessing. Both acquisition stages load the prepared robot trajectories without rerunning IK.**

Outputs are stored in `data/prepared/sharpa_w01/pick_and_place/`, organized into `train/` (Joint Skill Acquisition), `test/` (Incremental Skill Acquisition), and `unused/`. Each trajectory contains `reference.npz`, `scene.xml`, hand and control configurations, and `mhr_contact_labels2377.npz`. Use `--raw-root` and `--output` to change the input and output locations. Other robot hands require their corresponding models, configurations, and point mappings.

### Dataset Split

Our dataset split contains 80 sequences for Joint Skill Acquisition and 20 sequences for Incremental Skill Acquisition, with no subjects shared between the two sets. The Incremental Skill Acquisition subjects are `subject_014` and `subject_015`. See the [Joint Skill Acquisition](datasets/splits/pick_and_place_train.txt) and [Incremental Skill Acquisition](datasets/splits/pick_and_place_test.txt) sequence lists.

If a listed recording is missing from your download, replace its name and path in the manifest for the corresponding acquisition stage under `datasets/manifests/` with any prepared sequence for the same robot hand.

## Skill Acquisition

### Joint Skill Acquisition

```bash
bash training/run.sh pick_and_place
```

The configuration is `training/configs/pick_and_place.json`, which loads `datasets/manifests/pick_and_place_train.json` by default. All sequences in Joint Skill Acquisition share the world model, while their policies and critics are updated independently.

### Incremental Skill Acquisition

We provide the [SHARPA pick_and_place world model checkpoint](checkpoints/sharpa_pick_and_place_wm.pt) (approximately 71 MiB). The policies learned during Joint Skill Acquisition succeeded on all 80 sequences in that split under the 20 mm / 30° criterion over the full trajectory without resets.

```bash
bash training/run.sh pick_and_place_test --wm-checkpoint checkpoints/sharpa_pick_and_place_wm.pt
```

The configuration is `training/configs/pick_and_place_test.json`, which loads `datasets/manifests/pick_and_place_test.json` by default. Each sequence in Incremental Skill Acquisition starts from the same world model checkpoint and independently learns its own policy and critic. Updated models are not passed between sequences.

During the first 100 policy updates, world model weights and normalization statistics remain frozen, and the policy learns through imagined rollouts initialized from reference states. Simulation data is then collected to jointly update the world model, policy, and critic. This is the Incremental Skill Acquisition procedure for new sequences.

### Experiment Configuration

Joint Skill Acquisition and Incremental Skill Acquisition share [training/configs/hyperparameters.json](training/configs/hyperparameters.json). Adjust buffer capacity, update counts, learning rates, batch sizes, and other hyperparameters in this file without changing Python code.

| Field | Description | Default |
|---|---|---|
| `learner.shared_replay_pool_steps` | Shared replay capacity across all sequences, measured in parallel environment steps | 4000 |
| `learner.shared_replay_replace_fraction` | Replacement fraction per incoming batch once the shared pool is full | 0.25 |
| `learner.iterations` | Maximum acquisition iterations | 1000 |
| `learner.wm_batches` | World model gradient updates per iteration | 20 |
| `learner.wm_batch` | Sampled windows per world model update | 8192 |
| `learner.pi_batch` | Imagined rollout batch size per policy | 4096 |
| `learner.critic_epochs` | Critic optimization epochs per iteration | 5 |
| `learner.lr` | Initial learning rate for the world model, policy, and critic | 0.0008 |
| `learner.horizon` | Policy imagination horizon | 32 |
| `learner.wm_only_iters` | World model warmup iterations | 100 |
| `training.policy_warmup_iterations` | Policy warmup updates during Incremental Skill Acquisition | 100 |
| `runtime.num_envs` | Parallel simulation environments per sequence | 4096 |

The paper's experiment configurations are [training/configs/pick_and_place.json](training/configs/pick_and_place.json) for Joint Skill Acquisition and [training/configs/pick_and_place_test.json](training/configs/pick_and_place_test.json) for Incremental Skill Acquisition, with shared hyperparameters in [training/configs/hyperparameters.json](training/configs/hyperparameters.json). If GPU memory is insufficient, reduce the number of parallel environments, buffer capacity, or batch sizes.

Preprocessing options are configured in [preprocessing/configs/default.json](preprocessing/configs/default.json). Each run writes its results to `results/<experiment_name>/<timestamp>/`.

## License

DexHOI data, model assets, and third-party implementations are subject to their respective licenses.

## Citation

```bibtex
@misc{liang2026contactforge,
  title         = {ContactForge: Amortizing Dexterous Skill Learning via a Shared Contact-Centric World Model},
  author        = {Liang, Lifang and Cui, Leiyao and Ruan, Lecheng and Zhao, Zihang},
  year          = {2026},
  eprint        = {2612.11705},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.11705}
}
```
