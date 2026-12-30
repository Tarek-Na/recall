# Few-shot personalization and instance-level identity for household objects (2023-2026)

Scope: (a) detecting one specific object instance (this person's glasses or keys) from a few reference photos, and (b) appearance embeddings that tell apart similar instances at 10-40 px, for fixed ceiling cameras with OWLv2 B/16 already running and an RTX 4060/4070 for deployment. Research date: 2026-12-19. Budget-limited pass of about 15 tool calls. Items marked "not verified this session" come from background knowledge and need a check before anyone relies on them.

## Q1. Visual-prompt / image-conditioned detection (OWLv2 image-guided, T-Rex2, YOLOE, Grounding DINO with exemplars, counting-style exemplar detectors)

### Takeaway
All of these detectors work at the category or "looks-like" level, and none reports small-object or same-category instance discrimination. They are useful for recall ("find glasses-like things, primed by a photo of these glasses"), but not for identity. YOLOE is fast and supports visual prompts but is AGPL-3.0. T-Rex2 is mainly served through an API under a custom IDEA licence. OWLv2 image-guided queries are already available in the current stack.

### Cited Findings
- **OWL-ViT / OWLv2 image-guided detection.** Image-derived query embeddings replace text embeddings, which allows one- or few-shot detection with no change to pre-training. For few-shot use, embeddings of several query examples are averaged, which gave further gains. The original evaluation is COCO AP50 on held-out categories, averaged over 3 runs. This is a category-level protocol, not an instance-level one — [OWL-ViT paper](https://arxiv.org/pdf/2205.06230)
- OWLv2 exposes this in Hugging Face transformers as `image_guided_detection` — [Analytics Vidhya tutorial](https://www.analyticsvidhya.com/blog/2023/10/owlv2-googles-breakthrough-in-zero-shot-object-detection/) (secondary source)
- A 2024 study of few-shot, target-driven *instance* detection with open-vocabulary models (YOLO-World on the TEgO dataset) found performance rises with model size, the number of examples, and image augmentation — [arXiv 2410.16028](https://arxiv.org/abs/2410.16028)
- **OWLv2 as an instance reranker.** A 2026 instance-retrieval paper uses an OWLv2 crop reranker on ILIAS 100M, raising mAP@1000 from 29.2 to 42.0 — [Beyond Resolution, arXiv 2610.11489 (Oct 2026)](https://arxiv.org/abs/2610.11489)
- **YOLOE (Mar 2025).** YOLOE uses a Semantic-Activated Visual Prompt Encoder (SAVPE) that fuses region masks with PAN multi-scale features. In visual-prompt and prompt-free settings, YOLOE-v8-L beats T-Rex2 by 3.3 APr on LVIS. APr is LVIS rare-category AP, not a size metric — [YOLOE arXiv 2503.07465](https://arxiv.org/html/2503.07465v2)
- YOLOE repo details:
  - Licence is **AGPL-3.0**, and the code is built on Ultralytics.
  - It has `predict_visual_prompt.py` and supports "cross-image prompts", with advice to lower the confidence threshold for visual prompts.
  - Text-prompt speed on a T4 with TensorRT is 305.8 FPS (v8-S) to 102.5 FPS (v8-L).
  - Small objects are not discussed.
  - [THU-MIG/yoloe GitHub](https://github.com/THU-MIG/yoloe)
- A 2026 paper evaluates **YOLOE-26** (YOLOv26 NMS-free plus YOLOE) across text, visual-prompt and prompt-free modes. I did not see a per-size breakdown in the snippet — [arXiv 2602.00168](https://arxiv.org/pdf/2602.00168)
- **T-Rex2 (ECCV 2024).** It takes text prompts, box/point visual prompts, or both, with one set of weights. The repo uses the "IDEA License 1.0", and access is through an API on the DeepDataSpace dashboard. Free API access for research has been offered. I could not confirm that weights are downloadable — [IDEA-Research/T-Rex](https://github.com/IDEA-Research/T-Rex); [arXiv 2403.14610](https://arxiv.org/abs/2403.14610)
- **CountGD (NeurIPS 2024, Oxford VGG).** It is built on GroundingDINO and accepts text, visual exemplars, or both — [arXiv 2407.04619](https://arxiv.org/abs/2407.04619)
- **GeCo (NeurIPS 2024).** It does low-shot counting by detection and segmentation, and beats PSECO by 1 AP and 2 AP50 on detection — [arXiv 2409.18686](https://arxiv.org/abs/2409.18686)
- **GECO2.** A dense, multi-scale query representation aims to detect both large and small objects. Code is at [github.com/jerpelhan/GECO2](https://github.com/jerpelhan/GECO2) — [arXiv 2511.08048](https://arxiv.org/pdf/2511.08048v1)
- On the instance-detection benchmark HR-InsDet, **off-the-shelf GroundingDINO proposals plus DINOv2 matching reach 51.68 AP**. That beats every end-to-end detector trained with cut-paste-learn (CPL): 19.5-28.0 AP for FasterRCNN, RetinaNet, CenterNet, FCOS and DINO — [IDOW, arXiv 2503.00359](https://arxiv.org/html/2503.00359v1)

### Inferences
- The evidence favours **propose-then-match**: a class-agnostic or category detector (the existing OWLv2) gives boxes, and a separate instance embedding decides identity. That fits the current tracker design, which binds a track when given an embedding and refuses to bind when the margin is weak. Exemplar detectors are built to find "more of the same kind", which is the opposite of telling one pair of glasses from another.
- OWLv2's image-guided query embedding could serve as a cheap second-opinion feature, since it comes from the same forward pass. Its discriminative power within a category at 16-40 px is untested.
- YOLOE's AGPL-3.0 is a problem for a closed or commercial deployment. T-Rex2's API-only access fails a local, privacy-preserving home system.

### Gaps
- I found no published small-object (APs) or same-category-instance results for OWLv2 image-guided queries, YOLOE visual prompts, T-Rex2 or CountGD/GeCo.
- I did not check DINOv (Microsoft, visual in-context prompting) or Grounding DINO 1.5/1.6 visual prompts (API-only, as I recall) this session.
- Licences for CountGD and GECO2 are unconfirmed.

## Q2. Personalized segmentation/detection and instance-detection benchmarks (PerSAM, Matcher, PDM, PerSeg, HR-InsDet, RoboTools, FSOD)

### Takeaway
The strongest and most relevant evidence comes from the **instance detection (InsDet)** line of work. On HR-InsDet, IDOW (MIT licence) uses GroundingDINO or SAM proposals plus a **DINOv2 ViT-S/14 fine-tuned with a triplet metric loss** on the few reference views. It reaches 57.0 AP, against 51.7 AP without fine-tuning and at most 28 AP for cut-paste-trained detectors. PerSAM and PDM target segmentation or retrieval of one personalized object. PDM in particular targets the multi-instance confusion (several look-alikes in one scene) that matters here.

### Cited Findings
- **HR-InsDet (NeurIPS 2023 Datasets & Benchmarks).**
  - About 100 instances, each with 24 multi-view profile photos — [Shen et al., par.nsf.gov](https://par.nsf.gov//servlets/purl/10533485); [arXiv 2310.19257](https://arxiv.org/pdf/2310.19257)
  - Its test scenes are 160 high-resolution scenes from 14 indoor settings. Results are split by clutter/occlusion and by object size — [CF-GAP, arXiv 2609.09025](https://arxiv.org/pdf/2609.09025)
- **IDOW (Mar 2025): method.**
  - It fine-tunes DINOv2 ViT-S/14 with a triplet loss (margin 0.5, cosine distance).
  - It uses distractors: SAM segments from random background photos, plus batch-level hard negatives.
  - It optionally adds Zip-NeRF novel views, which peak at 36 synthesized views at test time. More than 24 synthesized training views hurt.
  - [arXiv 2503.00359](https://arxiv.org/html/2503.00359v1)
- **IDOW results.**
  - HR-InsDet AP: CPL-DINO 27.99; OTS-FM (SAM) 41.61; OTS-FM (GroundingDINO) 51.68; IDOW (SAM) 48.75; IDOW (GroundingDINO) 57.01.
  - RoboTools novel-instance AP: VoxDet 18.7; OTS-FM (GroundingDINO) 56.7; IDOW (GroundingDINO) 59.4.
  - Code is MIT licensed — [IDOW project](https://shenqq377.github.io/IDOW/); [arXiv 2503.00359](https://arxiv.org/html/2503.00359v1)
- **PerSAM / PerSAM-F (ICLR 2024).**
  - PerSAM is training-free one-shot personalization of SAM from one image and mask. PerSAM-F tunes 2 parameters in about 10 s, adding +2.7 mIoU and +5.9 bIoU.
  - PerSeg has 40 objects: daily necessities, animals and buildings.
  - PerSAM beats Painter, Visual Prompting and SEEM on PerSeg.
  - [arXiv 2305.03048](https://arxiv.org/abs/2305.03048); [ICLR 2024](https://iclr.cc/virtual/2024/poster/19398)
- **PDM, "Where's Waldo" (NeurIPS 2024).**
  - It is training-free and uses diffusion-model features: appearance comes from self-attention Q/K, and semantics from cross-attention.
  - The authors say DINOv2 and SAM-based methods struggle when **several instances of the same class** share an image. They built the multi-instance benchmarks PerMIR and PerMIS from BURST, and report beating self-supervised, weakly supervised and supervised baselines.
  - [arXiv 2405.18025](https://arxiv.org/abs/2405.18025); [NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/e73f4935d2ef5e23997de852e8a52661-Abstract.html)
- **Small-object retrieval ("Find your Needle", Mar 2025).** It targets objects down to about 0.5% of image area. It finds that α-CLIP and DINOv2 gain slightly from higher input resolution, but further increases hurt — [arXiv 2503.07038](https://arxiv.org/html/2503.07038v1)

### Inferences
- An IDOW-style pipeline fits this project best:
  1. OWLv2 proposals for "glasses", "keys", "hearing aid".
  2. A crop embedding from a small DINOv2 (Apache-2.0).
  3. A per-household metric fine-tune or linear adapter trained on install-time photos, with hard negatives such as stock or visitor glasses and SAM background segments.
  4. A cosine-margin gate in the tracker.
- ViT-S/14 is light enough to embed many crops per second on an RTX 4060. This is an inference; I did not benchmark it.
- PDM needs a full diffusion backbone per query, so it is likely too heavy for continuous tracking. It may suit an occasional "where are my keys" retrieval over stored keyframes.
- HR-InsDet's objects are tabletop items in high-resolution images, larger than 10-40 px in 720p ceiling views. Expect much lower absolute numbers in this deployment.

### Gaps
- I did not fetch Matcher (ICLR 2024, DINOv2 plus SAM one-shot) results or licence this session.
- I did not fetch the IDOW small/medium/large AP breakdown (the extracted table was garbled), or CF-GAP's per-size numbers.
- I did not survey FSOD 2024-2026 (e.g. DE-ViT, FM-FSOD) this session. These are category-level and less relevant to identity.

## Q3. Instance embeddings (DINOv2/v3, SigLIP 2, CLIP, object re-ID): discriminativeness on 16-40 px crops

### Takeaway
No study isolates instance discrimination on 16-40 px crops. The closest 2026 evidence says cross-scale retrieval failures come mainly from **object-to-image ratio mismatch** rather than resolution loss: in 9 of 12 backbones it explains more than 80% of the degradation, and tight queries matched against wide gallery images work better than the reverse. DINO-family features beat CLIP for near-identical instance retrieval. Practical implications: register references as tight crops, rendered or downscaled to the expected on-camera size, and apply scale augmentation on the query side.

### Cited Findings
- **Beyond Resolution (Oct 2026).**
  - Benchmark: 3,021 Objaverse objects rendered at 5 camera distances.
  - O2I mismatch explains more than 80% of cross-distance degradation for 9 of 12 pretrained backbones. The failure is asymmetric: tight query against wide gallery is easier.
  - Fixes: query-side scale augmentation plus an OWLv2 crop reranker, giving ILIAS 100M SOTA of 29.2 mAP@1000 rising to 42.0 after reranking. A LoRA fine-tune matches the augmentation gains in one forward pass.
  - [arXiv 2610.11489](https://arxiv.org/abs/2610.11489)
  - A search snippet attributed to this paper reports that DINOv3-L beats DINOv2-G (1.1B params) despite being 3.6x smaller — [arXiv 2610.11489 PDF](https://arxiv.org/pdf/2610.11489)
- **Doppeldwarf-306 (Nov 2026), near-identical instance retrieval.** DINOv2 misidentifies 116 queries against CLIP's 289. Adding SIFT re-weighting lifts DINOv2 from 93.14% to 94.03% and CLIP from 82.91% to 86.34% — [arXiv 2611.27490](https://arxiv.org/pdf/2611.27490)
- DINOv2 local representations are more robust to small degradations, less robust to rotation and scaling (similar to supervised ViT), and degrade under strong blur at a rate similar to other models — [arXiv 2401.00463](https://arxiv.org/html/2401.00463v1)
- A multimodal-RAG study found DINOv2 and SigLIP more robust than CLIP under image transformations — [arXiv 2601.17644](https://arxiv.org/pdf/2601.17644)
- **Licences.**
  - **DINOv3** uses a custom "DINOv3 License". It allows commercial use but is not OSI-standard: redistribution must include the licence, and there are trade-control and military-use restrictions — [Meta DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license); [GitHub issue #31](https://github.com/facebookresearch/dinov3/issues/31)
  - Some Meta DINOv3-derived (EUPE) variants are **FAIR Noncommercial Research License**, so the licence must be checked per checkpoint — [search summary of Meta/Lightly docs](https://docs.lightly.ai/train/0.16.3/pretrain_distill/models/dinov3.html)
  - **DINOv2** was relicensed to Apache-2.0 — [GitHub issue #31 (dinov3) noting the DINOv2 change](https://github.com/facebookresearch/dinov3/issues/31)
  - **SigLIP 2** and **OWLv2** are Apache-2.0 per their Google releases on Hugging Face (not verified this session).

### Inferences
- At 16-40 px a ViT/14 or /16 sees about 1-3 patches of the object. Upsampling a crop to 112-224 px adds no information but matches the training scale. The gain should come from comparing like with like: registered references downscaled and blurred to the deployment pixel size, then matched as tight crops (the O2I finding).
- Generic embeddings are unlikely to separate two pairs of black-framed glasses at 20 px. Use **context plus temporal cues**: a per-household fine-tuned head, multi-frame embedding averaging along the track, location priors, and person-object interaction (who put it down). Keep the tracker's existing refuse-on-weak-margin rule.
- Prefer DINOv2 ViT-S/B (Apache-2.0) as the default backbone. Treat DINOv3 as allowed only after legal review of the custom licence. Avoid any FAIR-NC checkpoints.

### Gaps
- I found no object re-ID model (as opposed to person or vehicle re-ID) designed for tiny household items.
- I found no quantitative curve of instance retrieval accuracy against pixel size at 16-40 px for DINOv2, SigLIP 2 or CLIP. This needs an in-house test: photograph two or three similar glasses or keys, render them at 16/24/32/40 px, and measure the cosine margin.

## Q4. Synthetic data / copy-paste / NeRF / 3D-scan augmentation for a per-household detector

### Takeaway
For few-shot *instance* detection, training an end-to-end detector on cut-paste data (CPL) does much worse than foundation-model propose-and-match (about 28 vs 52-57 AP on HR-InsDet). Synthesis is best spent on **training the embedding** (novel views, scale and blur augmentation, distractors) rather than a per-household detector. NeRF novel views help up to about 24-36 views.

### Cited Findings
- Cut-paste-learn (Dwibedi et al. 2017): patch-level realism is enough. Synthetic data plus 10% real data beat all-real training across domains — [arXiv 1708.01642](https://arxiv.org/abs/1708.01642v1)
- CPL detectors on HR-InsDet reach 19.5-28.0 AP, against 57.0 for IDOW — [arXiv 2503.00359](https://arxiv.org/html/2503.00359v1)
- In IDOW, Zip-NeRF novel views (COLMAP poses) improve embedding fine-tuning. More than 24 synthesized training views hurt, and 36 views are best at test time — [arXiv 2503.00359](https://arxiv.org/html/2503.00359v1)
- Copy-paste with text-to-image generated objects did not fix the high false-positive rate of novel categories in FSOD (Lin et al. 2023) — [arXiv 2303.13221](https://arxiv.org/abs/2303.13221)
- Diffusion Copy-Paste and 3D Random Placement both beat Cut-Paste for object-centric synthesis. The paper frames instance detection as needing fine-grained appearance learning (Nov 2025) — [arXiv 2511.23450](https://arxiv.org/html/2511.23450v1)
- Diffusion-generated training data gave detection comparable to thousands-of-image training from a few hundred inputs (Paiano et al. 2024) — [arXiv 2402.06784](https://arxiv.org/abs/2402.06784v2)

### Inferences
- Install-time recipe:
  1. Capture about 20-30 turntable or handheld views of each item, plus a short clip of it lying in its usual places.
  2. Optionally build a NeRF or Gaussian splat for novel views.
  3. Composite the item into empty frames from the household's own ceiling cameras at 10-40 px, with realistic blur, JPEG/H.264 artifacts and ceiling-angle views. Use these to fine-tune the embedding head with triplet loss against hard negatives, and optionally a small OWLv2 or YOLO category head for recall.
- Hearing aids and keys are tiny, often specular, and frequently held in the hand. Expect recall to be limited by the detector before identity becomes the issue.

### Gaps
- I found no study of synthetic-data instance detection for objects under 40 px from overhead cameras.
- I found no hearing-aid or keys-specific dataset.

## Q5. Licences (summary)

### Takeaway
A fully permissive stack is possible: OWLv2, DINOv2, SigLIP 2, SAM/SAM 2, GroundingDINO and IDOW code. Flagged items:
- YOLOE: AGPL-3.0.
- T-Rex2: IDEA License, API-only.
- DINOv3: custom Meta licence, commercial use allowed with restrictions.
- Some DINOv3 derivatives: FAIR non-commercial.
- CountGD and GECO2: unverified.

### Cited Findings
- YOLOE: AGPL-3.0, built on Ultralytics — [GitHub](https://github.com/THU-MIG/yoloe)
- T-Rex2: IDEA License 1.0, API access — [GitHub](https://github.com/IDEA-Research/T-Rex)
- DINOv3: custom DINOv3 License (commercial use allowed, with restrictions) — [Meta](https://ai.meta.com/resources/models-and-libraries/dinov3-license)
- DINOv3 EUPE variants: FAIR Noncommercial — [Lightly docs (via search)](https://docs.lightly.ai/train/0.16.3/pretrain_distill/models/dinov3.html)
- IDOW code: MIT — [project page](https://shenqq377.github.io/IDOW/)
- DINOv2: Apache-2.0 after relicensing — [dinov3 issue #31](https://github.com/facebookresearch/dinov3/issues/31)

### Inferences
- For a product, use OWLv2 (proposals) + DINOv2-S/B (embedding, fine-tuned per household) + optionally SAM 2 (masks for clean reference crops), all permissive.

### Gaps
- Not verified this session:
  - OWLv2 and SigLIP 2 Apache-2.0 (Hugging Face model cards).
  - PerSAM code licence (MIT as I recall).
  - Matcher licence.
  - CountGD and GECO2 licences.
  - Whether T-Rex2 weights are available.
