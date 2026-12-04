<div align="center">

# GeoAgentSeg

**Segmentation by agentic selection: a training-free framework for medical image segmentation via constrained visual reasoning**

*Author One, Author Two, Author Three*

[Paper](#) · [Method](#method) · [Results](#results) · [Data](#data) · [Citation](#citation)

</div>

> **Geometry proposes, a vision–language model selects, constraints verify.**

Instead of fitting a network to annotated masks, we split segmentation into two sub-problems. **Label-free geometric operators** list a hierarchy of candidate regions. A **general VLM** (no task-specific training) assigns them to target structures. A **deterministic controller** enforces anatomical constraints on every answer.

| 🔧 Training-free | 🩻 8 imaging settings | 🔁 Model-swappable | 🔍 Auditable |
|:---:|:---:|:---:|:---:|
| no parameters fitted to masks | CT · CBCT · MRI · X-ray · Echo | 14 VLMs, no retraining | every decision logged |

---

## Method

```mermaid
flowchart LR
    IN["🖼️ Image<br/>2D / 3D"] --> S1
    subgraph S1["① Candidate generation"]
        direction TB
        C1["Calibrate + window"] --> C2["Basins · trims<br/>planes · seeds"] --> C3["Forest of regions<br/>and parts"]
    end
    S1 -->|"candidates"| S2
    subgraph S2["② VLM decision"]
        direction TB
        E1["Review sheets"] --> V{{"VLM"}}
        E2["Feature table"] --> V
        E3["Target text"] --> V
    end
    S2 -->|"ids + reason"| S3
    subgraph S3["③ Constraint execution"]
        direction TB
        K1["Cardinality"] --> K2["Exclusivity"] --> K3["Part–whole"] --> K4["Position gates"]
    end
    S3 --> OUT["✅ Mask"]
    SPEC[("Task spec θ")] -.-> S1 & S2 & S3
```

All anatomy lives in a declarative **task spec**. Operators, prompt and controller contain no structure-specific code.

<table>
<tr>
<th width="50%">Hierarchical candidates</th>
<th width="50%">Controlled decision</th>
</tr>
<tr>
<td>

```mermaid
flowchart TB
    F["Foreground"] --> R7["#7 · 360 mL"]
    F --> R22["#22 · 333 mL"]
    F --> R1["#1"]
    R7 --> P26["#26 · 57 mL<br/>part of #7"]
    R7 --> P2["…"]
    style P26 fill:#d4edda,stroke:#28a745,stroke-width:2px
    style R7 fill:#f8d7da,stroke:#dc3545
    style R22 fill:#f8d7da,stroke:#dc3545
    style R1 fill:#f8d7da,stroke:#dc3545
```

<sub>BRATS_027: the rules picked the red regions (Dice 0.12). The VLM picked part #26 (Dice 0.90). A region and its own part can never be selected together.</sub>

</td>
<td>

```mermaid
flowchart TB
    A["VLM answer"] --> T{"low confidence<br/>or needs views?"}
    T -->|yes| B["Second look<br/>3 planes"] --> P
    T -->|no| P{"Valid?"}
    P -->|no| D["Rule default"]
    P -->|yes| E["Veto gates +<br/>complete omitted"]
    E --> M["Mask + record"]
```

<sub>All five policies (random, rules, blind, VLM, oracle) pass through the same controller.</sub>

</td>
</tr>
</table>

### Error decomposition

Every policy works on the same candidates, so the error splits cleanly:

$$1 - Q(\pi) = \underbrace{1 - Q(\pi_{\text{ref}})}_{\text{representation gap}} + \underbrace{Q(\pi_{\text{ref}}) - Q(\pi)}_{\text{selection gap}}, \qquad \eta(\pi) = \frac{Q(\pi) - Q(\pi_{\text{rand}})}{Q(\pi_{\text{ref}}) - Q(\pi_{\text{rand}})}$$

```mermaid
pie showData
    title GPT-6.1-sol: where the Dice goes (pooled)
    "Achieved Dice" : 0.709
    "Selection gap" : 0.031
    "Representation gap" : 0.260
```

**The remaining error lies mostly in the candidates, not in the selection.**

---

## Results

**11 tasks · 21 targets · 8 imaging settings · 212 scored test cases**

```mermaid
xychart-beta
    title "Mean Dice, 403 target–case pairs"
    x-axis ["Random", "DeepSeek", "Rules", "GPT no-img", "GPT-6.1-sol", "Oracle"]
    y-axis "Dice" 0 --> 0.8
    bar [0.199, 0.517, 0.586, 0.643, 0.709, 0.740]
```

| | Rules | **GPT-6.1-sol** | Oracle |
|---|:---:|:---:|:---:|
| Mean Dice | 0.586 | **0.709** | 0.740 |
| Median selection efficiency η | 0.79 | **0.97** | 1.00 |
| Median HD95 (mm) | 24.9 | **14.1** | 13.1 |
| Targets improved vs rules | – | **19 / 21** (0 worse) | – |

- **+0.123 Dice** over rules (95% CI 0.097–0.151).
- **Images matter where position is ambiguous.** They added +0.17 for cardiac blood pools and +0.004 for abdominal organs.
- **Model capability matters.** A weaker VLM fell below rules (−0.068) through well-formed but wrong answers, such as swapped kidney labels.

<details>
<summary><b>Task suite</b> (11 tasks)</summary>

| Task | Dataset | Imaging | Targets |
|---|---|---|---|
| Nasal cavity / airway | NasalSeg | CT | L/R nasal cavity, pharynx |
| Pharyngeal airway | ToothFairy3 | CBCT | pharynx |
| Lungs + trachea | TotalSegmentator | CT | L/R lung, trachea |
| Lung fields | Montgomery | X-ray | L/R lung field |
| COVID-19 infection | COVID-19-CT-Seg | CT | infection |
| Brain tumour | MSD Brain | FLAIR MRI | whole tumour |
| Kidneys + spleen | CHAOS | T2 MRI | L/R kidney, spleen |
| LV + LA | CAMUS | Echo | LV, LA |
| LV + RV | ACDC | Cine MRI | LV, RV |
| Left atrium | MSD Heart | 3D MRI | LA |

</details>

### Maxillary sinus (SinusAgent)

```mermaid
flowchart LR
    A["Candidates"] --> B["Identify"]:::m --> C["Side check"]:::c --> D["Lobe pruning"]:::m --> E["Ostium gate<br/>locator → critic"]:::m --> F["Refine<br/>1-mm shell"]:::c --> G["Final review"]:::m
    classDef m fill:#cfe2ff,stroke:#0d6efd,stroke-width:2px
    classDef c fill:#e2e3e5,stroke:#41464b
```

<sub>Blue: model decisions · Grey: deterministic checks</sub>

```mermaid
xychart-beta
    title "Dice on 19 leak-free scans vs training scans"
    x-axis ["nnU-Net 5", "nnU-Net 10", "nnU-Net 20", "SinusAgent 0", "nnU-Net 52", "nnU-Net 104"]
    y-axis "Dice" 0.93 --> 0.97
    bar [0.939, 0.941, 0.945, 0.945, 0.957, 0.963]
```

With **zero training scans**, SinusAgent matches nnU-Net trained on 20 scans. Across 14 VLMs from five providers, Dice ranges from 0.787 to 0.944. Networks trained on 52 or more scans remain more accurate.

---

## Usage

> ⚠️ Code, task specs and per-decision logs will be released upon publication. The commands below are placeholders.

```bash
git clone https://github.com/<org>/GeoAgentSeg.git && cd GeoAgentSeg
pip install -e .
export OPENAI_API_KEY=...        # any supported VLM provider

python -m geoagentseg.run --task brain_tumour --policy vlm --model gpt-6.1-sol
python -m geoagentseg.evaluate --task left_atrium --policies all
```

A new structure needs only a spec (illustrative):

```yaml
task: brain_tumour
window: [l, u]
generator: { operator: basins, split: two_level }
targets:
  tumour:
    description: "Bright FLAIR signal of a glioma with its oedema, not the bright rim at the brain surface."
    max_parts: 3
    gates: { volume_ml: [min, max] }
```

## When to use

| ✅ Good fit | ❌ Poor fit |
|---|---|
| Geometric operators can enumerate the target | No candidate contains the true boundary |
| Few or no annotations available | Large annotated sets exist |
| Reviewable initial masks are needed | Clinical use (this is a research tool) |

## Data

All datasets are public: [NasalSeg](https://doi.org/10.5281/zenodo.13893419) · [ToothFairy3](https://toothfairy3.grand-challenge.org/) · [TotalSegmentator](https://doi.org/10.5281/zenodo.10047263) · Montgomery CXR · [COVID-19-CT-Seg](https://doi.org/10.5281/zenodo.3757476) · [MSD](http://medicaldecathlon.com/) · [CHAOS](https://doi.org/10.5281/zenodo.3362844) · CAMUS · ACDC. ToothFairy3 and CHAOS are non-commercial (CC BY-NC-SA).

## Citation

```bibtex
@article{geoagentseg,
  title  = {Segmentation by agentic selection: a training-free framework for medical
            image segmentation via constrained visual reasoning},
  author = {One, Author and Two, Author and Three, Author},
  year   = {TBD}
}
```

**License:** TBD
