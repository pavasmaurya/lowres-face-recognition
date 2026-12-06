# Low-Resolution Face Recognition in Surveillance

**Ongoing research** at the **Vision and Graphics Group, IIT Delhi**: COD310 (Jan – May 2026) → COD300 (Aug 2026 – present).
Supervisor: Prof. Chetan Arora · Team: Pavas Maurya, Yashwardhan Singh.

> **Problem.** State-of-the-art face recognition (FR) models are trained on high-quality web photos. In surveillance, a
> blurry, tiny, often night-IR CCTV face (the *probe*) has to be matched against high-quality mugshots (the *gallery*), and
> accuracy collapses. We ask **why** it collapses (resolution? pose? where the model looks?) and **how** to make
> identification safer and more accurate on real CCTV, including with vision-language models that can reason about facial regions.

---

## Research timeline

### Phase A — Benchmarking and reproducing SOTA (Jan – Mar 2026)
- Set up **IJB-S, D-LORD and TinyFace** evaluation pipelines on the lab server, reconstructing an undocumented prior codebase line by line.
- **D-LORD baselines → LoRA fine-tuning** on low/high-quality frames extracted from the training videos:

  | Model | Base R-1 / R-5 | LoRA fine-tuned R-1 / R-5 | LQ probe + LQ gallery R-1 / R-5 |
  |---|---|---|---|
  | AdaFace ViT (WebFace4M) | 79.90 / 84.22 | **83.86 / 89.12** | 90.58 / 94.06 |
  | ViT-KPRPE (WebFace12M) | 80.69 / 83.77 | 82.91 / 87.42 | 90.43 / 93.21 |

- **Reproducing PETALface** (quality-gated dual LoRA adapters): the public preprocessing gave TinyFace R-1 25.4%. We traced it to an
  unspecified aligner, obtained the correct aligned set from the author and **matched the paper exactly**. Final TinyFace table:

  | Backbone | Pretrain | Loss | Fine-tune | R-1 | R-5 | R-20 |
  |---|---|---|---|---|---|---|
  | Swin | WebFace4M | ArcFace | — | 73.31 | 76.69 | 79.24 |
  | ResNet100 | WebFace12M | AdaFace | — | 75.13 | 77.66 | 79.32 |
  | ViT-KPRPE | WebFace12M | AdaFace | PETALface | 76.29 | 79.02 | 81.17 |
  | **Swin** | **WebFace12M** | **ArcFace** | **PETALface** | **76.36** | **79.39** | **81.46** |

- Designed three ways to fuse PETALface's LoRA backbone into **FaceXFormer** (multi-task face transformer), then showed FaceXFormer's
  recognition token carries no identity signal (never trained with an FR objective), so we dropped the plan.

### Phase B — A Trojan-safe in-house backbone (Mar – May 2026)
- Off-the-shelf weights can hide backdoors that clean benchmarks never reveal. Demo: a green-sunglasses sticker trigger planted in a ResNet-18
  FR model gives a **100% attack success rate** on unseen identities with clean accuracy intact; **trapdoor detection** (L1 + TV-regularised
  perturbation) recovered the trigger around the eyes.
- Obtained WebFace260M under licence and **pre-trained Swin-B + ArcFace on WebFace12M** ourselves (~170 GPU-hours):
  zero-shot TinyFace R-1 70.68 → **72.80** after fixing the recipe (gradient accumulation, warm-up, decoupled weight decay, random erasing).

### Phase C — Real CCTV open-set benchmark (Apr – May 2026)
- 21,750 frames from 6 fixed CCTV feeds, a 5,141-image dossier gallery and 61 confirmed suspects (data under licence, not included).
- Curation pipeline in [`face_alignment_retinaface/`](face_alignment_retinaface): RetinaFace-R50 with 2× upscaling, 5-point similarity
  alignment, near / far / no-face routing by face area.
- Open-set evaluation with a cosine-threshold sweep: best model (Swin, LoRA on TinyFace) **P 0.683 / R 0.459 / F1 0.549**.

### Phase D — Where does an FR model look? (Aug – Sep 2026)
- Grad-CAM population study on D-LORD (n = 4,744 probes), with face parsing on galleries and landmarks on probes.
- **Finding:** the share of attention on the face (49–62%) matches the face's share of the image (~55%), so models don't prefer the face.
  Eyes, nose and mouth are under-attended, and on wrong retrievals nose/mouth attention drops further while their area stays constant.
  The 10 m distance bin is the hardest (~41.5% R-1) and the blurriest (variance of Laplacian).

### Phase E — Region-grounded VLM re-ranking (Sep 2026 – ongoing)
- **Zero-shot** Qwen3-VL-8B on a 20-identity gallery: adding 7 SAM3 region crops to the global image lifts R-1 33.3 → 38.3 and R-5 61.7 → 68.3,
  but on ~5,000 real probes zero-shot VLMs are far below FR and refuse up to 80% of night-IR comparisons. **The VLM must be trained.**
- Built a **1:10 matching dataset** over TinyFace / QMUL-SurvFace / D-LORD (23.5k training lists, hard negatives mined from FR embeddings)
  and an attribute-captioning set (7,804 SAM3-segmented images).
- **Curriculum SFT of Qwen3-VL-8B** (LLaMA-Factory, full fine-tune on 8 GPUs, stages S1 → S2 → S3):

  | System | D-LORD R-1 | TinyFace R-1 |
  |---|---|---|
  | FR alone (PETALface ViT-KPRPE) | 81.57 | 76.29 |
  | VLM re-ranker S3 | 75.96 | 73.44 |
  | VLM S3 retrained on FR-aligned 256-px crops | 78.86 | 72.93 |
  | **FR + VLM score fusion** | **85.31** | **77.49** |

- **Landmark pointing ("point-then-rank")**: teaching the VLM to localise eyes / nose / mouth before ranking. Diagnosed that a naive version
  learned a layout prior instead of looking (later coordinates predictable from earlier ones, R² 0.40–0.73). The fixed version (v2) has real
  pointing skill (+0.59 D-LORD / +0.72 TinyFace) and fused R-1 up to **85.69 / 77.25**.

### Now working on
- **Attention supervision** of the VLM with SAM3 face/part masks, so it grounds its decision in the face.
- **GRPO reinforcement fine-tuning** (TRL) of Qwen3-VL-4B with region-grounded reasoning.
- A paper write-up of the region-grounded re-ranking results.

---

## Code in this repo
| Folder | What |
|---|---|
| [`COD310_project/`](COD310_project) | loss and method code, PETALface weight download, COD310 end-term presentation (`reports/`) |
| [`face_alignment_retinaface/`](face_alignment_retinaface) | RetinaFace detection + 5-point alignment for CCTV frames (RetinaFace adapted from [biubug6/Pytorch_Retinaface](https://github.com/biubug6/Pytorch_Retinaface), MIT) |
| [`misc_scripts/`](misc_scripts) | LoRA fine-tuning script |

The VLM training / evaluation code (COD300) lives on the lab cluster and will be added once the work is published.
Datasets (TinyFace, D-LORD, IJB-S, QMUL-SurvFace, WebFace260M, CCTV data) are licensed and **not included**.

**Related work:** [PETALface](https://github.com/Kartik-3004/PETALface) · [FaceXFormer](https://github.com/Kartik-3004/facexformer) · [AdaFace](https://github.com/mk-minchul/AdaFace) · [KP-RPE](https://github.com/mk-minchul/CVLface)

**Stack:** PyTorch · timm · RetinaFace · SegFace · SAM3 · Qwen3-VL · LLaMA-Factory · TRL · Grad-CAM · PBS multi-GPU jobs
