# Open-vocabulary and small-object detectors (2024-2026) vs OWLv2 B/16 for tiny household objects

Scope: candidates to replace or complement OWLv2 B/16 for 5-40 px household objects (glasses, keys, phone, remote, wallet, hearing aid) seen from 1280x720 ceiling cameras, on an RTX 4060/4070. Research date: 2026-12-19. About 16 searches and fetches; several numbers come from search-result summaries of primary sources and are marked "(snippet)" where I could not open the table myself.

## Which newer open-vocabulary detectors exist, with licences, LVIS numbers, speed and weight availability?

### Takeaway
On LVIS, the best permissively licensed open-weight option is **LLMDet** (Apache-2.0, Jan 2025, in HF Transformers since v4.55). The next is **MM-Grounding-DINO** (Apache-2.0, Jan 2024, also in HF Transformers). **OmDet-Turbo** (Apache-2.0) is the fast, permissive option. YOLOE and YOLO-World are fast but copyleft (AGPL-3.0 / GPL-3.0), and DINO-X / Grounding DINO 1.5-1.6 Pro are cloud-API only, so all four are disqualified for self-hosted permissive use. None of these models publish AP_small on LVIS, so their gains over OWLv2 at 10-30 px are unproven.

### Cited Findings
**LLMDet (CVPR 2025; arXiv 2501.18954, Jan 2025): code Apache-2.0, weights public**
- LVIS minival AP / APr (fixed AP), from the official model zoo:
  - Swin-T: 44.7 / 37.3
  - Swin-B: 48.3 / 40.8
  - Swin-L: 51.1 / 45.1
  - Swin-L with chunk size 80: 52.4 / 44.3
- LVIS val 1.0 AP / APr:
  - Swin-T: 34.9 / 26.0
  - Swin-L: 42.0 / 31.6
  - Source: [LLMDet GitHub](https://github.com/iSEE-Laboratory/LLMDet)
- The repo is Apache-2.0, and the HF model card for `llmdet_large` also lists apache-2.0. The model was merged into HF Transformers 4.55.0 and is used through `AutoModelForZeroShotObjectDetection` with the ID `iSEE-Laboratory/llmdet_tiny`. Checkpoints are on HF (`fushh7/LLMDet`) and ModelScope. — [GitHub](https://github.com/iSEE-Laboratory/LLMDet); [HF llmdet_large card](https://huggingface.co/iSEE-Laboratory/llmdet_large/blob/main/README.md)
- Method: co-training with an LLM that generates detailed image captions. This improves on the MM-GDINO baseline by 3.3 / 3.8 / 14.3 AP and 3.1 / 3.3 / 17.0 APr for Swin-T / B / L. — [arXiv 2501.18954](https://arxiv.org/html/2501.18954v1)
- It is built on Grounding DINO, so expect a Swin + DETR decoder cost similar to Grounding DINO. I found no published FPS figure.

**MM-Grounding-DINO (arXiv 2401.02361, Jan 2024; MMDetection): Apache-2.0, weights public, in HF Transformers**
- Tiny model trained on O365 + GoldG + V3Det: LVIS minival 41.4 AP (+12.6 over the Grounding DINO baseline) and val 31.9 AP. Minival APr / APc / APf = 34.2 / 37.4 / 46.2. — [arXiv 2401.02361](https://arxiv.org/html/2401.02361v2); [HF Transformers docs](https://huggingface.co/docs/transformers/en/model_doc/mm-grounding-dino)
- No AP_small figure was found in the paper or the model docs (snippet).

**OmDet-Turbo (arXiv 2403.06892, Mar 2024): Apache-2.0, weights public**
- OmDet-Turbo-Tiny (Swin-T, O365 + GoldG) reaches 30.3 zero-shot LVIS AP. The paper's state-of-the-art claims are on ODinW (30.1 AP) and OVDEval, not LVIS. — [OmDet GitHub](https://github.com/om-ai-lab/OmDet); [arXiv 2403.06892](https://arxiv.org/abs/2403.06892)
- The weights are described as Apache-2.0. — [HF mirror](https://huggingface.co/LibreYOLO/LibreOMDetTurbot)
- It is designed for real-time speed. I did not verify exact FPS.

**YOLOE (arXiv 2503.07465, Mar 2025, rev. Oct 2025): AGPL-3.0, disqualified**
- The official repo licence is AGPL-3.0, and the code base is "built with ultralytics". — [THU-MIG/yoloe](https://github.com/THU-MIG/yoloe)
- LVIS minival AP / APr with text prompts:
  - v8-S: 27.9 / 22.3
  - v8-M: 32.6 / 26.9
  - v8-L: 35.9 / 33.2
  - 11-L: 35.2 / 29.1
- Text-prompt FPS: 305.8 (v8-S) and 102.5 (v8-L). The README says the measurements were taken on a T4 with TensorRT and on an iPhone 12 with CoreML. — [THU-MIG/yoloe](https://github.com/THU-MIG/yoloe)
- YOLOE-v8-S beats YOLO-Worldv2-S by 3.5 AP with 3x less training cost and 1.4x faster inference. — [arXiv 2503.07465](https://arxiv.org/abs/2503.07465)
- A HF README mirror in a PR ref claims MIT, which conflicts with the official repo. Treat the official AGPL-3.0 as authoritative. — [HF mirror](https://huggingface.co/jameslahm/yoloe/raw/refs%2Fpr%2F1/README.md)

**YOLO-World / v2 (Tencent AILab, 2024): GPL-3.0 upstream, AGPL-3.0 in the Ultralytics port, disqualified**
- Roboflow's licensing guidance: self-hosted commercial use requires an Enterprise add-on or open-sourcing the application. — [Roboflow YOLO-World licensing](https://roboflow.com/model-licenses/yolo-world); [AILab-CVC/YOLO-World](https://www.github.com/AILab-CVC/YOLO-World)

**Grounding DINO 1.5 / 1.6 Pro and DINO-X (IDEA, May and Nov 2024): API only, no public weights, disqualified for local deployment**
- Grounding DINO 1.5 Pro: 55.7 AP on LVIS-minival and 47.6 AP on LVIS-val zero-shot. — [arXiv 2405.10300](https://arxiv.org/html/2405.10300v2) (snippet)
- DINO-X Pro: LVIS-minival rare 63.3 AP and LVIS-val rare 56.5 AP, which is +5.8 / +5.0 over Grounding DINO 1.6 Pro (57.5 / 51.1). — [arXiv 2411.14347](https://arxiv.org/pdf/2411.14347)
- Access is through the cloud API (DINO-X-API, now the dds-cloudapi-sdk V2). — [DINO-X-API repo](https://github.com/idea-research/dino-x-api)
- I could not confirm an explicit statement that the weights are withheld. The only access route documented is the API.

**Rex-Omni (IDEA, arXiv 2510.12798, Oct 2025; CVPR 2026): a 3B MLLM detector built on Qwen2.5-VL-3B**
- It reports competitive F1 on LVIS and state-of-the-art mean IoU, and beats other MLLMs zero-shot on COCO at IoU 0.5. — [arXiv 2510.12798](https://arxiv.org/html/2510.12798v1); [CVPR 2026 paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Jiang_Detect_Anything_via_Next_Point_Prediction_CVPR_2026_paper.pdf)
- The licence and weight terms are not verified (see Gaps). A 3B autoregressive model is far heavier per frame than OWLv2.

**Florence-2 (Microsoft, Jun 2024; 0.23B and 0.77B): MIT, weights on HF**
- Its detection mAP is below dedicated detectors. Small-object evidence is anecdotal only: in a soccer-ball example the detection is faint. — [Roboflow Florence-2 blog](https://blog.roboflow.com/florence-2/)

**RF-DETR (Roboflow, arXiv 2511.09554, Nov 2025): closed-set real-time DETR**
- Licences by size:
  - Nano / Small / Medium / Large: code and weights Apache-2.0.
  - Atto / Femto / Pico / XL / 2XL: Roboflow PML 1.0. Commercial self-hosting needs an Enterprise add-on, so these sizes are disqualified.
- COCO AP / T4 TensorRT FP16 latency / RF100-VL AP:
  - Nano: 48.4 / 2.3 ms / 57.7
  - Small: 53.0 / 3.5 ms / 60.2
  - Medium: 54.7 / 4.4 ms / 61.2
  - Large: 56.5 / 6.8 ms / 62.2
- No AP_small figures are published. — [roboflow/rf-detr](https://github.com/roboflow/rf-detr); [arXiv 2511.09554](https://arxiv.org/html/2511.09554v2)

**D-FINE (Oct 2024) and DEIM (Dec 2024), plus DEIMv2 (Sep 2025, DINOv3 features): closed-set**
- D-FINE-L / X: 54.0 / 55.8 COCO AP at 124 / 78 FPS on a T4. — [arXiv 2410.13842](https://arxiv.org/abs/2410.13842)
- DEIM-D-FINE-L / X: 54.7 / 56.5 AP at the same speed. — [arXiv 2412.04234](https://arxiv.org/html/2412.04234v3)
- DEIMv2-X: 57.6 AP with 50.3M parameters. — [arXiv 2509.20787](https://arxiv.org/html/2509.20787v3)
- Licences were not verified in this session (see Gaps).

### Inferences
- On rare LVIS classes, LLMDet Swin-L (minival APr 45.1) and MM-GDINO-T (34.2) are the strongest self-hostable permissive models. The OWLv2 baseline numbers were not re-verified here (see Gaps).
- LVIS AP is dominated by medium and large objects, so higher LVIS AP does not imply better recall at 10-30 px. Grounding-DINO-family models (MM-GDINO, LLMDet) have documented small and crowded-object weaknesses (next section). This is the main reason to doubt they would beat OWLv2 on keys and wallets out of the box.
- For keys, glasses and hearing aids, the realistic shortlist is LLMDet-T/B (A/B test against OWLv2 on the existing LVIS-label harness), OmDet-Turbo (speed and complement), and a fine-tuned RF-DETR-Small/Medium or D-FINE (closed-set specialist).

### Gaps
- No official AP_small on LVIS or COCO for LLMDet, MM-GDINO, OmDet-Turbo, YOLOE or RF-DETR was found.
- The OWLv2 paper's LVIS APr numbers were not re-fetched, so compare them yourself from arXiv 2306.09683.
- Not verified:
  - the licence files for D-FINE, DEIM and DEIMv2 (commonly believed to be Apache-2.0);
  - the weight licence for Rex-Omni (its Qwen2.5-VL-3B base has its own licence);
  - the APE and T-Rex2 licences and weight status;
  - LLMDet and OmDet-Turbo FPS on an RTX 4060/4070.
- I found no OWLv2 successor from Google released in 2024-2026.

## Which have evidence specifically on small objects or household items?

### Takeaway
I found no dedicated 2024-2026 open-vocabulary tiny-object benchmark that compares these models. The domain evidence that exists (aerial, mining, informal indoor tests) points the same way: zero-shot open-vocabulary detectors, Grounding DINO especially, are weak on small objects. OWLv2 is often the more robust zero-shot choice, and fine-tuned closed-set detectors beat both by a wide margin.

### Cited Findings
- **Underground-mine personnel benchmark (Sensors, 2026):** small-target recall was 0.864 for fine-tuned YOLO26s, 0.386 for zero-shot Grounding DINO and 0.313 for OWLv2. — [MDPI Sensors 26(17):5646](https://www.mdpi.com/1424-8220/26/17/5646)
- **Aerial-imagery transfer study (arXiv 2601.22164, Jan 2026):** OWLv2 was the most effective open-vocabulary detector tested. Grounding DINO had very low recall and collapsed several nearby instances into one box. — [arXiv 2601.22164](https://arxiv.org/pdf/2601.22164)
- **Lexical-sensitivity benchmark (arXiv 2611.29851, 2026 preprint):** on LVIS, Grounding DINO's mean / P10 / CVaR20 scores were 51.6 / 38.8 / 35.0 against 71.6 / 69.5 / 68.7 for OWLv2. OWLv2 is much less sensitive to how the prompt is worded. — [arXiv 2611.29851](https://arxiv.org/pdf/2611.29851)
- **Informal indoor test (GitHub PR):** OWLv2, Grounding DINO and YOLOE all missed small table objects (a chocolate bar and an earbud case). This is weak, single-scene evidence. — [GitHub PR](https://github.com/vincvloo/EchoTwin/pull/15)
- **XS-VID (Jul 2024):** a large benchmark for extremely small objects in video, usable for closed-set evaluation. — [arXiv 2407.18137](https://arxiv.org/pdf/2407.18137)

### Inferences
- The project's own measurements (OWLv2 glasses at 50% recall at about 16 px, keys at 7-17%) are probably more informative than any public benchmark. Any candidate should be run through the same LVIS-label harness before adoption.
- Prompt robustness favours keeping OWLv2 in an ensemble, for example OWLv2 plus a fine-tuned specialist, rather than replacing it with a Grounding-DINO-family model.

### Gaps
- No AI-TOD, SODA, TinyPerson or household-item results were found for LLMDet, MM-GDINO, OmDet-Turbo, YOLOE or OWLv2.
- No benchmark specific to hearing aids, keys or wallets was found.

## What do SAHI, super-resolution, higher-resolution input and ROI zoom report for tiny objects, and at what cost?

### Takeaway
Slicing alone gives roughly +5 to +7 AP on aerial benchmarks. Slicing combined with fine-tuning on slices gives about +13 to +15 AP. The compute cost scales roughly linearly with the number of slices, and adaptive slicing cuts it by 20-25%.

### Cited Findings
- **SAHI (Akyon et al., 2022):** inference-only slicing raised AP by 6.8 / 5.1 / 5.3 for FCOS / VFNet / TOOD on VisDrone and xView. With slicing-aided fine-tuning the cumulative gain was 12.7 / 13.4 / 14.5 AP. — [arXiv 2202.06934](https://arxiv.org/abs/2202.06934v2)
- SAHI small-object AP50 on VisDrone with FCOS rose from 14.2 (full image) to 18.9 (SAHI with patch-only inference). — [arXiv 2202.06934](https://arxiv.org/pdf/2202.06934) (snippet)
- **ASAHI (2026 preprint):** an adaptive slice count reached 56.8% mAP50 on VisDrone-val and 22.7% on xView-test, with 20-25% less inference time than standard SAHI. — [arXiv 2604.19233](https://arxiv.org/abs/2604.19233)

### Inferences
- The project has already tried tiling. SAHI's gains came mostly from making objects larger relative to the model input, and the largest gains came from also fine-tuning on slices. That fine-tuning step is unavailable to a frozen zero-shot OWLv2 but available for a closed-set fine-tune.
- OWLv2 B/16 runs at 960 px input. A 1280x720 frame in 2x2 tiles with overlap gives about 2x upsampling per object. Beyond that, gains are limited by the pixel information the camera actually captured, not by the model.
- A cheaper alternative to full tiling is ROI zoom: run a full-frame detector, then re-run on cropped and upscaled tables or sofas only, or where motion was detected.

### Gaps
- No 2024-2026 source was found that quantifies super-resolution front-ends (for example Real-ESRGAN) before open-vocabulary detection on tiny objects. This needs further search or an in-house test.
- No published SAHI + OWLv2 or SAHI + LLMDet numbers were found.

## Is fine-tuning a closed-set detector likely to beat zero-shot open-vocabulary detection at small sizes?

### Takeaway
Yes, the evidence strongly supports fine-tuning. RF100-VL shows that zero-shot open-vocabulary detectors and MLLMs reach only about 5-16 mAP on out-of-distribution domains, while even 10-shot fine-tuning lifts Grounding DINO to 33 mAP. Domain small-object studies show fine-tuned YOLO-class models more than double zero-shot small-target recall.

### Cited Findings
- **RF100-VL (arXiv 2505.20612, May 2025):**
  - Zero-shot open-vocabulary detectors and MLLMs scored 5.4-15.7 mAP.
  - 10-shot fine-tuned Grounding DINO reached 33.3 mAP, against about 21-23 for YOLOv8 variants.
  - Gradient fine-tuning beat visual or in-context prompting.
  - Qwen2.5-VL and Gemini 2.5 Pro reached about 7.5-9.2 mAP.
  - Source: [arXiv 2505.20612](https://arxiv.org/html/2505.20612v3) (figures partly from secondary summaries)
- RF-DETR is tuned for fine-tuning transfer. Its Apache sizes score 57.7-62.2 AP on RF100-VL (fine-tuned, full data), and the paper reports that 2XL beats Grounding DINO-T on RF100-VL by 1.2 AP while running 20x faster. — [roboflow/rf-detr](https://github.com/roboflow/rf-detr); [arXiv 2511.09554](https://arxiv.org/html/2511.09554v1)
- **Mine study:** fine-tuned YOLO26s reached 0.864 small-target recall against 0.386 / 0.313 for zero-shot Grounding DINO / OWLv2. YOLO26 is Ultralytics (AGPL), but the result is still evidence for fine-tuning over zero-shot. — [MDPI Sensors](https://www.mdpi.com/1424-8220/26/17/5646)

### Inferences
- A fine-tuned RF-DETR-Small/Medium (Apache) or D-FINE / DEIM is likely to beat zero-shot OWLv2 on a fixed few-class set (keys, glasses, hearing aid, wallet, remote, phone). This holds if the training data matches a high-angle indoor view and small scales. Train on slices or crops (SAHI-style fine-tuning) and on synthetic copy-paste of the objects onto ceiling-view living-room frames.
- The keys and wallet categories, where OWLv2 is at about 6-17% recall, have the most to gain.
- A sensible architecture is a fine-tuned closed-set specialist for the core items, with OWLv2 kept for open-ended queries.
- Public data source for these classes: LVIS / Objects365 / OpenImages contain keys, eyeglasses, remote, cell phone and wallet. Hearing aids are likely sparse.

### Gaps
- No published experiment directly compares a fine-tuned RF-DETR or D-FINE with zero-shot OWLv2 on household objects at 10-30 px.
- Public training data for hearing aids was not checked.

## Which candidates have permissive licences?

### Takeaway
Permissive and self-hostable: LLMDet, MM-Grounding-DINO, OmDet-Turbo, Florence-2 (MIT), RF-DETR Nano to Large, and OWLv2 itself. Disqualified: YOLOE (AGPL-3.0), YOLO-World (GPL-3.0 / AGPL-3.0), any Ultralytics model including YOLO26 (AGPL), RF-DETR XL / 2XL and the tiny sizes (PML 1.0), and DINO-X / Grounding DINO 1.5-1.6 Pro (API only).

### Cited Findings
**Permissive**
- LLMDet: Apache-2.0. — [GitHub](https://github.com/iSEE-Laboratory/LLMDet); [HF](https://huggingface.co/iSEE-Laboratory/llmdet_large/blob/main/README.md)
- MM-Grounding-DINO: Apache-2.0 via MMDetection and HF Transformers. — [HF docs](https://huggingface.co/docs/transformers/en/model_doc/mm-grounding-dino) (licence inferred from MMDetection; see Gaps)
- OmDet-Turbo: Apache-2.0. — [GitHub](https://github.com/om-ai-lab/OmDet)
- Florence-2: MIT. — [Roboflow blog](https://blog.roboflow.com/florence-2/)
- RF-DETR Nano / Small / Medium / Large: Apache-2.0. — [roboflow/rf-detr](https://github.com/roboflow/rf-detr)

**Disqualified**
- RF-DETR Atto / Femto / Pico / XL / 2XL: PML 1.0. — [roboflow/rf-detr](https://github.com/roboflow/rf-detr)
- YOLOE: AGPL-3.0. — [THU-MIG/yoloe](https://github.com/THU-MIG/yoloe)
- YOLO-World: GPL-3.0 (Roboflow lists AGPL-3.0). — [Roboflow](https://roboflow.com/model-licenses/yolo-world)
- DINO-X / Grounding DINO 1.6: API. — [DINO-X-API](https://github.com/idea-research/dino-x-api)

### Inferences
- MM-GDINO and LLMDet pretrain on datasets such as GoldG, V3Det and GRIT. The weights are Apache-labelled, but dataset terms are a separate (usual) caveat.

### Gaps
- Not checked directly:
  - the MM-Grounding-DINO and MMDetection licence files;
  - the D-FINE, DEIM and DEIMv2 licences;
  - the Rex-Omni, APE and T-Rex2 licences.
