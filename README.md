<h1 align="center">Reasoning with Image Generation</h1>

<p align="center"><b>Conference on Language Modeling (COLM) 2026</b></p>

<p align="center">
  <a href="https://nishadsinghi.github.io/">Nishad Singhi</a><sup>*&dagger;</sup>,
  <a href="https://hector.gr/">Hector Garcia Rodriguez</a><sup>*&dagger;</sup>,
  <a href="https://adityac8.github.io/">Aditya Arora</a><sup>&dagger;</sup>,
  <a href="https://rohrbach.vision/">Marcus Rohrbach</a>,
  <a href="https://anna-rohrbach.net/">Anna Rohrbach</a>
</p>

<p align="center">Technical University of Darmstadt &amp; hessian.AI</p>

<p align="center"><sub><sup>*</sup>Equal contribution &nbsp;&nbsp;&nbsp; <sup>&dagger;</sup>Core contributor</sub></p>

<p align="center"><b><a href="https://hector.gr/reimagin">Website</a> &nbsp;|&nbsp; <a href="https://arxiv.org/abs/2609.16409">Paper (arXiv)</a></b></p>

---

Chain-of-thought reasoning has revolutionized natural language processing by
enabling large language models to decompose problems into intermediate steps
before answering. Yet confining reasoning to the textual domain presents
limitations for tasks requiring direct manipulation of visual representations.
Recent efforts augment multimodal LLMs with external visual expert tools such as
depth estimation or object detection modules, but these remain fundamentally
limited by their reliance on narrow, rigid operations that cannot flexibly
generate or transform visual content. We propose **ReImaGin**
(**Re**asoning with **Ima**ge **G**enerat**i**o**n**), which leverages image
generation models as a flexible visual reasoning mechanism for multimodal LLMs:
unlike fixed-function tools, they accept natural-language commands and can
perform open-ended visual operations, like removing an occlusion or generating a
floorplan from multiple disjoint views of a room. Across six diverse visual
reasoning tasks including multi-view spatial reasoning and collision prediction,
ReImaGin consistently outperforms both text-only reasoning and specialist
vision-tool baselines, with gains of up to 24%.

<p align="center"><img src="assets/teaser.png" width="95%" alt="ReImaGin teaser"></p>

## Results

We compare ReImaGin to **No Tools** (no tool access) and **Visual Sketchpad**
(specialist vision tools). Occ. Count uses sMAPE (lower is better); all others
are accuracy.

<p align="center"><img src="assets/results_bars.png" width="80%" alt="ReImaGin vs. baselines (GPT-5)"></p>
<p align="center"><sub>Performance with GPT-5: ReImaGin consistently outperforms the No Tools and Visual Sketchpad baselines across all six tasks.</sub></p>

The six datasets are Depth (`blink_depth`, BLINK), Puzzle (`mira_puzzle`, MIRA),
Occluded counting (`capture_occlusion`, CAPTURe), Collision
(`spatial457_collision`, Spatial457), Spatial (`mmsi`, MMSI), and Tracing
(`path_tracing_dashed`).

<p align="center"><img src="assets/qualitative.png" width="98%" alt="Qualitative examples"></p>

## Method

At each turn the MLLM receives the question, the input images, the reasoning and
actions so far, and the tool definitions. It emits Python code that can call
deterministic image utilities or the generative `generate_image` tool; generated
images are fed back into the context for subsequent reasoning.

<p align="center"><img src="assets/method.png" width="98%" alt="Method overview"></p>
<p align="center"><sub>At each turn, the agent determines the next action, e.g., to generate an image needed for the reasoning; that image is then used in the next turn. Top: spatial reasoning (MMSI). Bottom: puzzle (MIRA).</sub></p>

## Installation

```bash
conda create -n reimagin python=3.10.20
conda activate reimagin
pip install -r requirements.txt
```

`requirements.txt` pins the package versions used for the paper results.

The **ReImaGin** and **No Tools** runs only need the agent dependencies plus API
access. The **Visual Sketchpad** baseline additionally requires the specialist
vision-expert servers (Depth-Anything, GroundingDINO, SAM); follow
[`vision_experts/installation.md`](vision_experts/installation.md).

## Credentials

Keys are read from the environment — nothing is stored in the repo:

```bash
export GEMINI_API_KEY=...          # Gemini reasoning + image generation (required for ReImaGin)
export OPENAI_API_KEY=...          # optional: only for GPT-5 runs
export OPENROUTER_API_KEY=...      # optional: only for Qwen (qwen/qwen3.5-27b) runs
export FAL_API_KEY=...             # optional: only for the fal.ai image editors
```

You can also override defaults with `MODEL_NAME` and `IMAGE_MODEL`.

## Data

The task data is distributed as an archive on Hugging Face
([nishadsinghi/reimagin-tasks](https://huggingface.co/datasets/nishadsinghi/reimagin-tasks));
it is not committed to the repo. Download, verify and extract it from the
repository root so the data lands under `tasks/`:

```bash
wget https://huggingface.co/datasets/nishadsinghi/reimagin-tasks/resolve/main/reimagin_tasks.tar.gz

# verify the download matches the released archive
echo "6627aa79cc48aa42bbfe943ca0930fada3b6da5bdd5d50a683769b7618d17929  reimagin_tasks.tar.gz" | sha256sum -c

# extract -> writes tasks/<task>/processed/...
tar -xzf reimagin_tasks.tar.gz
```

The archive contains the six evaluation datasets (550 instances total).

## Quick start

Run a few instances of one task with ReImaGin:

```bash
cd agent
python run_task.py \
  --task spatial457_collision \
  --prompt-type reimagin \
  --model gemini-3.1-pro-preview \
  --image-model gemini-3-pro-image-preview \
  --max-instances 5 \
  --output-dir ../outputs/quickstart
```

`--model` also accepts `gpt-5` and `qwen/qwen3.5-27b`; `--image-model` also
accepts fal.ai endpoints such as `fal-ai/flux-2/edit` (with `FAL_API_KEY`
set). `record_viewer.ipynb` visualizes a saved trajectory.

## Reproducing the paper

See **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)** for the full command set. The
one-shot launchers:

```bash
scripts/baselines.sh          # No Tools + Visual Sketchpad, all datasets
scripts/reimagin.sh           # ReImaGin, all datasets
scripts/test_time_scaling.sh  # TTC on MMSI (self-verify + baseline majority vote)
scripts/evaluate.sh <dir>     # score a run directory across all datasets
```

### Test-time scaling

<p align="center"><img src="assets/test_time_scaling.png" width="70%" alt="Test-time scaling"></p>

Spatial reasoning (MMSI) requires geometrically difficult generations whose
layouts vary across samples, so we apply test-time scaling with `N=10` samples,
selecting the most faithful generation instead of relying on a single output.
This lifts ReImaGin from 53.3 → 59.0 (Gemini-3.1-Pro) and 41.7 → 48.0
(Qwen-3.5-27B). We scale two ways: (1) the ReImaGin
**self-verification** prompt, which generates 10 candidate images per step and
selects the best; and (2) a **baseline** that gives the No-Tools and Visual
Sketchpad approaches extra compute via a **majority vote over 20 sampled
answers** per question (repeated over 3 independent reps for error bars). See `scripts/test_time_scaling.sh`.

## Acknowledgements

This codebase is built on
[Visual Sketchpad](https://github.com/Yushi-Hu/VisualSketchpad) (NeurIPS 2024):
the agent framework, the Visual Sketchpad baseline and its vision-expert tooling
all build on their code. We thank the authors for releasing it.

## Citation

```bibtex
@inproceedings{singhi2026reimagin,
  title     = {Reasoning with Image Generation},
  author    = {Singhi, Nishad and Garcia Rodriguez, Hector and Arora, Aditya and
               Rohrbach, Marcus and Rohrbach, Anna},
  booktitle = {Conference on Language Modeling (COLM)},
  year      = {2026}
}
```
