<div align="center">

# GeoAgentSeg

### Training-Free Agentic Medical Image Segmentation

**Segmentation by agentic selection: a training-free framework for medical image segmentation via constrained visual reasoning**

Yao Gao, ..., Balazs Feher

[Paper](#) · [Method](#method) · [Results](#results) · [Models](#model-compatibility) · [Data](#data) · [Code](#getting-started) · [Citation](#citation)

![Training](https://img.shields.io/badge/Training-Free-2563EB?style=flat-square)
![Architecture](https://img.shields.io/badge/Architecture-Agentic-0891B2?style=flat-square)
![Input](https://img.shields.io/badge/Input-Multimodal-7C3AED?style=flat-square)
![Model](https://img.shields.io/badge/Model-Agnostic-059669?style=flat-square)
![Status](https://img.shields.io/badge/Code-Available-16A34A?style=flat-square)

*Geometry proposes. Intelligence selects. Constraints verify.*

</div>

## Overview

**GeoAgentSeg** is a training-free medical image segmentation framework that combines geometric perception, multimodal reasoning and deterministic anatomical constraints. It does not learn segmentation from annotated masks. Instead, it treats segmentation as a **constrained agentic selection** problem.

| **Training-free** | **Multimodal** | **Agentic** | **Model-agnostic** | **Auditable** |
|:---|:---|:---|:---|:---|
| No task-specific training or fitting to masks | Images, geometric features and anatomical text | Visual reasoning with iterative inspection | Swappable foundation models via API | Every reasoning step and decision is logged |

## Method

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 18, "wrappingWidth": 400, "nodeSpacing": 40, "rankSpacing": 45}}}%%
flowchart LR
    A["Medical Image"] --> B["1. Geometric Perception
hierarchical candidates"]
    B --> C["2. Agentic Reasoning
VLM selects targets"]
    C --> D["3. Constraint Verification
deterministic checks"]
    D --> E["Segmentation"]
    S[("Task Specification")] -.-> B & C & D

    classDef geometry fill:#E2E8F0,stroke:#64748B,color:#334155
    classDef agent fill:#DBEAFE,stroke:#2563EB,color:#1E40AF
    classDef constraint fill:#E0F2FE,stroke:#0891B2,color:#155E75
    classDef output fill:#DCFCE7,stroke:#16A34A,color:#166534
    classDef spec fill:#F5F3FF,stroke:#7C3AED,color:#5B21B6

    class B geometry
    class C agent
    class D constraint
    class E output
    class S spec
```

| 1. Geometric Perception | 2. Agentic Reasoning | 3. Constraint Verification |
|:---|:---|:---|
| Label-free geometric operators generate a hierarchy of candidate regions and their parts. | A vision–language model identifies targets by reasoning over images, spatial features and anatomical descriptions. | Deterministic constraints, iterative inspection and controlled refinement keep every answer anatomically consistent. |

New anatomical targets are added through **declarative task specifications**, without retraining the underlying foundation model.

## Results

<div align="center">

| **11** Tasks | **21** Anatomical Targets | **8** Imaging Settings | **212** Test Cases |
|:---:|:---:|:---:|:---:|

</div>

<div align="center">

<table>
<tr>
<th colspan="2">General Medical Image Segmentation</th>
<th rowspan="7"></th>
<th colspan="3">Maxillary Sinus Segmentation</th>
</tr>
<tr>
<th align="left">Method</th><th>Mean Dice ↑</th>
<th align="left">Method</th><th>Train Scans</th><th>Dice ↑</th>
</tr>
<tr><td>Random selection</td><td align="center">0.199</td><td>nnU-Net</td><td align="center">5</td><td align="center">0.939</td></tr>
<tr><td>Rule-based selection</td><td align="center">0.586</td><td>nnU-Net</td><td align="center">20</td><td align="center">0.945</td></tr>
<tr><td>Text-only reasoning</td><td align="center">0.643</td><td><b>SinusAgent</b></td><td align="center"><b>0</b></td><td align="center"><b>0.945</b></td></tr>
<tr><td><b>GeoAgentSeg</b></td><td align="center"><b>0.709</b></td><td>nnU-Net</td><td align="center">52</td><td align="center">0.957</td></tr>
<tr><td>Reference oracle</td><td align="center">0.740</td><td>nnU-Net</td><td align="center">104</td><td align="center">0.963</td></tr>
</table>

</div>

- **General:** +0.123 Dice over rule-based selection, with a median selection efficiency of **97%**.
- **Maxillary sinus:** with **no task-specific training**, SinusAgent matches nnU-Net trained on 20 scans.

## Model Compatibility

GeoAgentSeg is a model-independent framework, not a fixed segmentation network. Its API-based design lets new vision–language models plug in without task-specific retraining, while the geometric operators and anatomical constraints stay the same.

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 18, "wrappingWidth": 400, "nodeSpacing": 40, "rankSpacing": 45}}}%%
flowchart LR
    A["Foundation Models
14 models, 5 providers"] --> B["Unified API Interface"]
    B --> C["GeoAgentSeg"]
    C --> D["Medical Image Segmentation
no retraining"]

    classDef agent fill:#DBEAFE,stroke:#2563EB,color:#1E40AF
    class C agent
```

<sub>Model compatibility was evaluated on the maxillary sinus segmentation task.</sub>
## Data

Evaluated on **CT · CBCT · MRI · X-ray · Echocardiography**.

<details>
<summary><b>Public evaluation datasets</b> (9)</summary>

| Dataset | Modality | Dataset | Modality |
|:---|:---|:---|:---|
| [NasalSeg](https://doi.org/10.5281/zenodo.13893419) | CT | [Medical Segmentation Decathlon](http://medicaldecathlon.com/) | MRI |
| [ToothFairy3](https://toothfairy3.grand-challenge.org/) | CBCT | [CHAOS](https://doi.org/10.5281/zenodo.3362844) | MRI |
| [TotalSegmentator](https://doi.org/10.5281/zenodo.10047263) | CT | CAMUS | Echocardiography |
| Montgomery CXR | X-ray | ACDC | Cardiac MRI |
| [COVID-19-CT-Seg](https://doi.org/10.5281/zenodo.3757476) | CT | | |

Dataset access and use are subject to their respective licenses.

</details>

## Getting started

### Repository layout

| Path | Contents |
|:---|:---|
| `agentic_seg/` | **GeoAgentSeg**: structure-independent framework (geometric operators, hierarchical candidates, VLM selection, constraint verification, task suite, evaluation) |
| `tasks/` | Declarative task specifications (JSON) for the general-segmentation suite |
| `sinus_vlm/` | **SinusAgent**: maxillary sinus pipeline (CT I/O, model adapters, agents, audit log, metrics), plus the supervised baselines (nnU-Net, MONAI networks) in `sinus_vlm/baselines/` |
| `config/examples/`, `models/templates/` | Model configurations for every provider used in the paper (no keys) |
| `tests/` | 601 unit tests on synthetic data; no dataset or API key needed |
| `download_montgomery.py` | Download helper for the Montgomery chest X-ray set (not on Zenodo) |

### Installation

Python 3.11 or 3.12.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt        # exact tested versions: requirements-tested.txt
pip install pydicom                    # only needed for CHAOS (DICOM)
python -m pytest                       # 601 tests, about 2 minutes on CPU
```

### API keys

Keys are read from files and never stored in the configuration. Put one key per text file in `keys/` (for example `keys/openai.txt`), then copy a configuration from `config/examples/` or `models/templates/` to `models/<name>.json`. `keys/` and `models/*.json` are ignored by git. Local open-weight models (Ollama, vLLM, LM Studio) need no key.

### Data

No imaging data is distributed in this repository. Download each dataset from its original source and accept its license:

```bash
python -m agentic_seg download --list          # open Zenodo records, sizes and licenses
python -m agentic_seg download --out data      # downloads with MD5 check and resume
python -m agentic_seg datasets --check --base data
```

Datasets that require registration or a data-use agreement (see the table above) must be requested from their providers and unpacked under the data root, one folder per dataset (`python -m agentic_seg datasets` lists the expected folder names). The data root defaults to `./data` and can be changed with the environment variable `VLMSEG_DATA` or `--base`.

### Reproducing the experiments

| Experiment | Command |
|:---|:---|
| General suite, model-free arms (random / rule-based / oracle) | `python -m agentic_seg suite --base data --n 20 --modes random,default,oracle --out benchmarks/suite` |
| General suite with a VLM (with images and text-only) | `python -m agentic_seg suite --base data --n 20 --model models/<name>.json --allow-upload --reuse-from benchmarks/suite --out benchmarks/suite_<name>` |
| Single task | `python -m agentic_seg evaluate --task <task> --dataset <folder> --modes random,default,oracle,vlm,vlm_blind --model models/<name>.json --allow-upload` |
| Maxillary sinus, all models | `python -m sinus_vlm.benchmark --all --configs config/examples --out benchmarks/full_all_models` |
| Maxillary sinus ablation | `python -m sinus_vlm.ablation --variant <variant>`, then `--compare` |
| nnU-Net (5-fold and few-shot) | `python -m sinus_vlm.baselines.nnunet all` and `... nnunet fewshot` |
| Generic 3D networks (MONAI) | `python -m sinus_vlm.baselines.generic_nets --models unet,segresnet,unetr,swinunetr` |
| Paired comparison report | `python -m sinus_vlm.benchmark --merge <result folders> --out benchmarks/paper_comparison` |

`--allow-upload` is required for any run that sends images to a cloud API. Finished cases are not repeated; an interrupted run continues where it stopped. Every model call, its inputs and its decision are written to an audit log next to the results.

> ⚠️ GeoAgentSeg is intended for research use only and is not validated for clinical deployment.

## Citation

If you find GeoAgentSeg useful in your research, please consider citing our work.

```bibtex
@article{gao_geoagentseg,
  title   = {Segmentation by agentic selection: a training-free framework for
             medical image segmentation via constrained visual reasoning},
  author  = {Gao, Yao and others},
  year    = {TBD}
}
```

<div align="center">

---

**GeoAgentSeg** · *From Learning Segmentation to Reasoning Segmentation.*

<sub>Built for the evolving era of multimodal intelligence.</sub>

</div>
