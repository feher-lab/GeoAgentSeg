
<div align="center">

# GeoAgentSeg

### Training-Free Agentic Medical Image Segmentation

**Segmentation by agentic selection: a training-free framework for medical image segmentation via constrained visual reasoning**

Yao Gao, ..., Balazs Feher

[Paper](#) · [Method](#method) · [Results](#results) · [Data](#data) · [Citation](#citation)

![Training](https://img.shields.io/badge/Training-Free-2563EB?style=flat-square)
![Architecture](https://img.shields.io/badge/Architecture-Agentic-0891B2?style=flat-square)
![Input](https://img.shields.io/badge/Input-Multimodal-7C3AED?style=flat-square)
![Model](https://img.shields.io/badge/Model-Agnostic-059669?style=flat-square)

*Geometry proposes. Intelligence selects. Constraints verify.*

</div>

---

## Overview

**GeoAgentSeg** is a training-free medical image segmentation framework that integrates geometric perception, multimodal reasoning, and deterministic anatomical constraints.

Instead of learning segmentation from annotated masks, GeoAgentSeg reformulates segmentation as a constrained agentic selection problem.

- **Training-free** — No task-specific training or parameter fitting to annotated masks.
- **Multimodal** — Integrates medical images, geometric features, and anatomical knowledge.
- **Agentic** — Enables visual reasoning, iterative inspection, and constrained decision-making.
- **Model-agnostic** — Supports interchangeable foundation models through API-based integration.
- **Auditable** — Records intermediate reasoning, decisions, and constraint execution.

---

## Method

```mermaid
flowchart LR
    A["Medical Image"] --> B["Geometric Perception"]
    B --> C["Agentic Reasoning"]
    C --> D["Constraint Verification"]
    D --> E["Segmentation"]

    classDef geometry fill:#E2E8F0,stroke:#64748B,color:#334155
    classDef agent fill:#DBEAFE,stroke:#2563EB,color:#1E40AF
    classDef constraint fill:#E0F2FE,stroke:#0891B2,color:#155E75
    classDef output fill:#DCFCE7,stroke:#16A34A,color:#166534

    class B geometry
    class C agent
    class D constraint
    class E output
```

**01 — Geometric Perception**

Generate hierarchical candidate regions using label-free geometric operators.

**02 — Agentic Reasoning**

Identify anatomical targets through multimodal reasoning over medical images, spatial features, and anatomical descriptions.

**03 — Constraint Verification**

Enforce anatomical consistency through deterministic constraints, iterative inspection, and controlled refinement.

New anatomical targets can be introduced through declarative task specifications without retraining the underlying foundation model.

---

## Results

<div align="center">

| Tasks | Anatomical Targets | Imaging Settings | Test Cases |
|:---:|:---:|:---:|:---:|
| **11** | **21** | **8** | **212** |

</div>

### General Medical Image Segmentation

| Method | Mean Dice ↑ |
|:---|:---:|
| Random selection | 0.199 |
| Rule-based selection | 0.586 |
| Text-only reasoning | 0.643 |
| **GeoAgentSeg** | **0.709** |
| Reference oracle | 0.740 |

GeoAgentSeg achieves a **12.3 percentage-point improvement** over rule-based selection, with a median selection efficiency of **97%**.

### Maxillary Sinus Segmentation

| Method | Training Scans | Dice ↑ |
|:---|:---:|:---:|
| nnU-Net | 5 | 0.939 |
| nnU-Net | 20 | 0.945 |
| **SinusAgent (GeoAgentSeg)** | **0** | **0.945** |
| nnU-Net | 52 | 0.957 |
| nnU-Net | 104 | 0.963 |

Without task-specific training, SinusAgent achieves segmentation accuracy comparable to nnU-Net trained on 20 scans.

---

## Model Compatibility

GeoAgentSeg is designed as a model-independent framework rather than a fixed segmentation network.

Its API-based architecture enables the integration of emerging vision–language models without task-specific retraining.

```mermaid
flowchart LR
    A["Foundation Models"] --> B["Unified API Interface"]
    B --> C["GeoAgentSeg"]
    C --> D["Medical Image Segmentation"]

    classDef agent fill:#DBEAFE,stroke:#2563EB,color:#1E40AF
    class C agent
```

<div align="center">

| Foundation Models | Providers | Task-specific Retraining |
|:---:|:---:|:---:|
| **14** | **5** | **None** |

<sub>Model compatibility evaluated on the maxillary sinus segmentation task.</sub>

</div>

The framework can benefit from advances in foundation models while retaining its geometric operators and anatomical constraints.

---

## Data

GeoAgentSeg is evaluated across multiple medical imaging modalities.

<div align="center">

**CT · CBCT · MRI · X-ray · Echocardiography**

</div>

<details>
<summary><b>Public evaluation datasets</b></summary>

<br>

| Dataset | Modality |
|:---|:---|
| [NasalSeg](https://doi.org/10.5281/zenodo.13893419) | CT |
| [ToothFairy3](https://toothfairy3.grand-challenge.org/) | CBCT |
| [TotalSegmentator](https://doi.org/10.5281/zenodo.10047263) | CT |
| Montgomery CXR | X-ray |
| [COVID-19-CT-Seg](https://doi.org/10.5281/zenodo.3757476) | CT |
| [Medical Segmentation Decathlon](http://medicaldecathlon.com/) | MRI |
| [CHAOS](https://doi.org/10.5281/zenodo.3362844) | MRI |
| CAMUS | Echocardiography |
| ACDC | Cardiac MRI |

Dataset access and use are subject to their respective licenses.

</details>

---

## Availability

The source code, anatomical task specifications, evaluation protocols, and decision logs will be released upon publication.

- [ ] Core segmentation framework
- [ ] Anatomical task specifications
- [ ] Foundation model integration
- [ ] Evaluation and benchmarking
- [ ] Reproducibility documentation

GeoAgentSeg is currently intended for research use only and is not validated for clinical deployment.

---

## Citation

If you find GeoAgentSeg useful in your research, please consider citing our work.

```bibtex
@article{gao_geoagentseg,
  title   = {Segmentation by agentic selection:
             a training-free framework for medical
             image segmentation via constrained visual reasoning},
  author  = {Gao, Yao and others},
  year    = {TBD}
}
```

---

<div align="center">

**GeoAgentSeg**

### From Learning Segmentation to Reasoning Segmentation.

*Built for the evolving era of multimodal intelligence.*

</div>
