# Inference efficiency for open-vocabulary ViT detectors (OWLv2 B/16 and similar) on RTX 4060/4070, 2023-2026

Scope note: about 16 tool calls. Primary sources were the NVIDIA-AI-IOT GitHub, arXiv papers, the official model repos and NVIDIA blogs. **Many requested numbers do not exist publicly.** In particular, nobody has published OWLv2 TensorRT, INT8 or FP8 numbers, and almost nobody publishes RTX 4060/4070 detector timings. These are listed under Gaps rather than guessed. Every number below gives its hardware.

## 1. TensorRT / ONNX Runtime / torch.compile paths for OWLv2 / OWL-ViT and Grounding-DINO-class models

### Takeaway
NVIDIA's NanoOWL (Apache-2.0) is the only maintained TensorRT port in this family. It covers OWL-ViT v1 (B/32 and B/16 at 768 px), not OWLv2, and reports 25 FPS for B/16 on a Jetson AGX Orin. Using it for OWLv2 B/16 at 960 px would mean doing the ONNX→TensorRT export yourself. Grounding DINO has an official NVIDIA TAO TensorRT path (FP32/FP16 only), but one 2026 benchmark found TensorRT gives transformer open-vocab detectors much smaller gains than it gives CNNs.

### Cited Findings
- NanoOWL is a project that "optimizes OWL-ViT for real-time inference on NVIDIA Jetson Orin platforms with NVIDIA TensorRT". It also adds a "tree" prompt pipeline that chains OWL-ViT and CLIP for nested detect-then-classify, e.g. `[an owl [a wing, an eye]]` and `(indoors, outdoors)`. Licence: Apache-2.0. — [NVIDIA-AI-IOT/nanoowl](https://github.com/NVIDIA-AI-IOT/nanoowl)
- NanoOWL's reported performance at 768 px input: OWL-ViT B/32 runs at 95 FPS on Jetson AGX Orin (mAP 28), and OWL-ViT B/16 runs at 25 FPS on Jetson AGX Orin (mAP 31.7). The Orin Nano figures are listed as "TBD". The README does not state the precision or the mAP dataset. — [NVIDIA-AI-IOT/nanoowl](https://github.com/NVIDIA-AI-IOT/nanoowl)
- NanoOWL builds only the image encoder as a TensorRT engine, using torch2trt (`python3 -m nanoowl.build_image_encoder_engine data/owl_image_encoder_patch32.engine`). The text side stays in PyTorch/Transformers. OWLv2 is not mentioned. — [NVIDIA-AI-IOT/nanoowl](https://github.com/NVIDIA-AI-IOT/nanoowl)
- NVIDIA TAO Deploy documents building a Grounding DINO TensorRT engine from ONNX. The documented `data_type` options are FP32 and FP16, with no INT8 option shown, and the docs give no timings. — [NVIDIA TAO Grounding DINO docs](https://docs.nvidia.com/tao/tao-toolkit/latest/text/tao_deploy/grounding_dino.html); [TAO 5.5.0 archive](https://docs.nvidia.com/tao/archive/5.5.0/text/tao_deploy/grounding_dino.html)
- An industrial edge-inference benchmark (arXiv 2607.11356, ~July 2026) reports Grounding DINO on Jetson at 1082.7 ms with TensorRT versus 1290.8 ms with PyTorch, about a 1.19x gain. According to the search snippet, the paper also says the advantage TensorRT shows for CNNs is lost for Grounding DINO on desktop GPUs, where PyTorch was the strongest option. I saw this only in the snippet: the PDF text could not be extracted, so the desktop GPU model and its numbers are unverified. — [arXiv 2607.11356](https://arxiv.org/pdf/2607.11356)
- NVIDIA's TensorRT benchmarking guide shows the generic route for a ViT: export the PyTorch FP16 model to ONNX with a dynamic batch dimension, then benchmark with `trtexec`. It says loading or converting the model in FP16 is key to good performance. — [TensorRT Performance Benchmarking docs](https://docs.nvidia.com/deeplearning/tensorrt/11.4.1/performance/benchmarking.html)
- OmDet-Turbo, a transformer open-vocab detector, goes from 18.6 FPS in PyTorch to 100.2 FPS with TensorRT plus language caching (Base, A100). Tiny goes from 21.5 to 140.0 FPS. That is roughly a 5-6.5x gain from TensorRT + caching on a detector designed for export. — [arXiv 2403.06892](https://arxiv.org/abs/2403.06892); [om-ai-lab/OmDet](https://github.com/om-ai-lab/OmDet)

### Inferences
- The user's T4 measurement (0.40 s FP32 → 0.11 s FP16, 3.6x) already captures the largest single win. TensorRT on top of FP16 PyTorch is plausibly another 1.2-2x for a plain ViT encoder. That range comes from the CLIP-encoder and Grounding DINO data points; there is no OWLv2-specific measurement.
- OWLv2's image path is a plain ViT plus small MLP heads (box, class, objectness), with no deformable attention. Exporting it to ONNX/TensorRT should be easier than Grounding DINO, whose multiscale deformable attention is the usual TensorRT pain point. Not verified: no public OWLv2 TensorRT port was found.
- NanoOWL's design (TensorRT image encoder, cached text embeddings, class logits computed as image-embedding · text-embedding) carries over directly to OWLv2. With fixed prompts, the text encoder can be run once at startup and dropped from the per-frame path.
- At 960 px, OWLv2 B/16 has (960/16)² = 3600 patch tokens. NanoOWL B/16 at 768 px has 2304. Attention cost grows roughly quadratically and the MLPs linearly, so OWLv2 at 960 px costs about 1.6-2.4x the NanoOWL B/16 workload. That is arithmetic, not a measurement.
- A rough RTX 4060/4070 estimate: the RTX 4060 has more FP16 tensor throughput than a T4, so an FP16 OWLv2 B/16 pass well below the T4's 0.11 s is plausible, and four cameras batched should fit comfortably in a 2 s budget. This must be benchmarked on the target card.

### Gaps
- No public OWLv2 TensorRT, ONNX Runtime-TensorRT-EP or torch.compile benchmark was found, and no OWLv2 or OWL-ViT numbers on RTX 40-series cards.
- No NanoOWL accuracy-loss figures (TensorRT vs PyTorch) were published. The README's mAP column does not say which precision it was measured at.
- The desktop-GPU Grounding DINO numbers in arXiv 2607.11356 could not be read because PDF extraction failed.

## 2. FP16, INT8 (PTQ/QAT, SmoothQuant-style) and FP8 on Ada GPUs: accuracy impact, especially on small objects

### Takeaway
FP16 is effectively lossless and is the safe default. INT8 and FP8 on Ada typically add only about 1.1-1.5x over FP16 for transformer workloads in NVIDIA's own benchmarks, and gains on consumer cards (RTX 4090) were smaller than on the workstation RTX 6000 Ada. Naive INT8 PTQ of ViTs is known to cost more than 1% accuracy, and small-object detection is reported to degrade the most. For a small-object-sensitive home use case, staying at FP16 and spending the savings on resolution or tiling looks safer.

### Cited Findings
- On Ada and later (compute capability 8.9 or above), FP8 is supported only for GEMMs. An FP8 TensorRT engine of a CLIP image encoder gave a 1.39x speedup over FP16 (1.45x for the text encoder) on an RTX 6000 Ada. — [NVIDIA blog: FP8 checkpoints into TensorRT engines](https://developer.nvidia.com/blog/model-quantization-turn-fp8-checkpoints-into-high-performance-inference-engines-with-nvidia-tensorrt/)
- TensorRT Model Optimizer benchmark (SDXL, 1024², 30 steps, batch size 1): the RTX 6000 Ada gains 1.43x with INT8 and 1.45x with FP8 over FP16. The RTX 4090 gains only 1.20x with INT8 (2058 ms) and 1.14x with FP8. — [NVIDIA TensorRT-Model-Optimizer benchmark.md](https://github.com/NVIDIA/TensorRT-Model-Optimizer/blob/main/benchmark.md)
- PTQ4ViT notes that applying standard PTQ directly to vision transformers "results in more than 1% accuracy drop even with 8-bit quantization". That gap is why ViT-specific PTQ methods exist. — [PTQ4ViT, arXiv 2111.12293](https://arxiv.org/pdf/2111.12293.pdf)
- Early ViT PTQ work evaluated DETR (R50) on COCO as well as classification. FQ-ViT targets "fully quantized" ViTs, including LayerNorm and Softmax. — [arXiv 2106.14156](https://arxiv.org/pdf/2106.14156); [FQ-ViT, arXiv 2111.13824](https://arxiv.org/pdf/2111.13824)
- FIMA-Q (2025) evaluates PTQ on Swin-backbone Mask R-CNN and Cascade R-CNN on COCO, calibrating with 256 unlabeled COCO images. — [FIMA-Q, arXiv 2506.11543](https://arxiv.org/pdf/2506.11543)
- A PTQ-for-detection paper observes that different detection levels have different sensitivities to quantization. A 2025 thesis on YOLOv11 states that INT8 "disproportionately degrades the detection of small objects", measured with APsmall. That thesis studies CNN QAT, not ViTs. — [arXiv 2304.09785](https://arxiv.org/pdf/2304.09785v2); [Johannsen 2025 thesis, Leiden](https://theses.liacs.nl/pdf/2025-2026-JohannsenL.pdf)
- For YOLO models, Ultralytics reports TensorRT FP16 within 0.001 mAP50-95 of the reference. — [Ultralytics: ONNX vs TensorRT](https://www.ultralytics.com/blog/onnx-vs-tensorrt)

### Inferences
- FP16 (or BF16) is the clear choice: near-zero accuracy loss, and about 3.6x on the user's own T4 measurement.
- INT8 or FP8 might give another 1.1-1.4x on an RTX 4060/4070, by analogy with the 4090 and RTX 6000 Ada numbers. That would require calibration and a check on the user's own small-object test set. The evidence (PTQ4ViT, the YOLO small-object thesis) suggests small objects are the first casualty, so the trade looks poor when small objects are the reason for tiling.
- FP8 needs TensorRT 9+/10 with Model Optimizer and only quantizes GEMMs. Because softmax and LayerNorm stay at higher precision, ViT accuracy is generally better preserved than with full INT8. That is reasoning from the FP8 GEMM-only note, not a measured detection result.

### Gaps
- No published INT8 or FP8 results for OWL-ViT, OWLv2 or Grounding DINO were found, and no APsmall breakdown for any quantized ViT detector.
- SmoothQuant-style activation smoothing has been applied to ViT classification, but no published OWL-family detection results were found.

## 3. Token pruning/merging, efficient backbones, prompt-embedding caching, batching cameras/tiles

### Takeaway
Caching the fixed text embeddings is free and standard (NanoOWL, OmDet-Turbo's "language cache", YOLO-World and YOLOE re-parameterization). Token merging (ToMe) gives about 2x throughput on ViT classification for a 0.2-0.3% loss. For dense prediction, plain ToMe breaks the spatial token layout, and the spatially aware follow-ups report only about 1.25x on SAM. No ToMe-on-OWL detection result exists. Batching the 4 cameras (or tiles) into one forward pass is the obvious throughput lever.

### Cited Findings
- ToMe is training-free. Off the shelf, it doubles throughput of ViT-L @ 512 and ViT-H @ 518 with a 0.2-0.3% accuracy drop, and gives 2.2x on video ViT-L (ICLR 2023). — [ToMe, arXiv 2210.09461](https://arxiv.org/abs/2210.09461)
- CubistMerge (2025) argues that ToMe "fails to maintain spatial structure after merging, which is critical for architectures with spatial components". Its spatial-preserving merging gives a 1.25x speedup on SAM-H with a 0.7% mIoU drop on COCO, off the shelf. — [CubistMerge, arXiv 2509.21764](https://arxiv.org/html/2509.21764v1)
- OmDet-Turbo uses "language cache techniques" together with TensorRT to reach 100.2 FPS (A100). — [arXiv 2403.06892](https://arxiv.org/abs/2403.06892)
- YOLOE's RepRTA folds the refined text embeddings into the classification head after training, giving "zero overhead for deployment". YOLO-World's "prompt-then-detect" likewise turns the vocabulary embeddings into model parameters for faster inference. — [YOLOE, arXiv 2503.07465](https://arxiv.org/html/2503.07465v2); [AILab-CVC/YOLO-World](https://github.com/AILab-CVC/YOLO-World)
- NVIDIA's TensorRT ViT benchmarking recipe exports with a dynamic batch dimension so that batched throughput can be measured. — [TensorRT Benchmarking docs](https://docs.nvidia.com/deeplearning/tensorrt/11.4.1/performance/benchmarking.html)

### Inferences
- With fixed prompts, compute the OWLv2 text embeddings once and store them as a tensor. Each frame then needs only the image encoder plus the heads, followed by one matmul against N cached queries.
- Batching: 4 cameras × 1 frame each fits one batch of 4. On a GPU, batch 4 usually costs well under 4x batch 1 when batch 1 underutilizes the GPU, but a 3600-token ViT-B already loads a 4060 heavily, so the gain could be small. Benchmark batch sizes 1, 2 and 4 with a TensorRT dynamic-batch profile. VRAM matters too: the RTX 4060 has 8 GB.
- Tiling trade-off: one 960 px pass of 3600 tokens versus, for example, 4 tiles each at 960 px input (4 × 3600 tokens). Because attention cost is quadratic in tokens, the alternative of feeding one bigger image (e.g. 1920 px = 14400 tokens) is far more expensive than tiling. Tiles batched together are the efficient way to buy small-object resolution.
- ToMe-style merging in OWLv2 is risky: OWL predicts one box per output token, so merging tokens removes candidate boxes. That is an inference from the architecture and the CubistMerge spatial-structure argument. A safer variant is to use OWLv2's objectness head to drop low-objectness tokens after the encoder, which saves head and post-processing cost but not encoder cost.

### Gaps
- No ToMe or token-pruning results on OWL-ViT, OWLv2 or ViTDet-style detection with AP or APsmall were found.
- No published batch-scaling curves for OWLv2 on RTX 40-series cards.

## 4. Motion/change-gated inference (re-detect only changed regions)

### Takeaway
Gating the detector on frame differences or background subtraction is standard practice. Reported savings range from modest (about 17-29% fewer detector calls on real surveillance footage) to large in research settings (up to 34x on static-camera benchmarks, claimed with a learned early-exit module). Indoor home scenes are mostly static, so savings should sit at the high end, but lighting changes (lamps, sunlight, IR switching) are the main false-trigger risk.

### Cited Findings
- A 2024 surveillance study: motion gating with MOG2 saved about 29% of detector calls on clean video, but only about 17% under camera shake (about 1% with frame differencing). Its best static-camera setting ran the detector on every 8th frame and still covered 99.7% of event frames. — [arXiv 2412.05331](https://arxiv.org/pdf/2412.05331)
- A 2021 static-camera study (CDnet) reports up to 34x faster per-frame detection with about 2.2% mAP loss, using a learned early-exit module. I saw this only in a search snippet and did not verify it in the full text. — [arXiv 2106.11208](https://www.arxiv.org/pdf/2106.11208)
- Motion detection is the standard trigger for analysing only frames with new content, but it struggles with camera jitter and illumination changes, and no single method handles all of them. — [arXiv 2111.15451](https://arxiv.org/pdf/2111.15451)
- Skipping detection even for a few frames can badly hurt tracking when objects enter, leave or are occluded. Aperiodic (content-driven) skipping beats fixed-interval skipping on surveillance video. — [arXiv 2309.02666](https://arxiv.org/pdf/2309.02666)
- FrameHopper uses a lightweight RL agent at the camera to decide which frames to send to the detector. — [arXiv 2203.11493](https://arxiv.org/pdf/2203.11493)

### Inferences
- For a 2 s sweep cadence with fixed cameras, a cheap per-camera change mask (downscaled grayscale diff or MOG2) can decide (a) whether to run OWLv2 on that camera at all, and (b) which tiles to re-run. Unchanged tiles reuse their cached detections. In a mostly empty room at night this could skip most passes. Without home-specific data, the size of the saving is unquantified.
- Static or quasi-static items (e.g. keys, glasses) do not move by themselves, so a change-gated system should still do a periodic full refresh (e.g. every N minutes) so it does not miss items whose earlier detection failed.

### Gaps
- No published measurement of gating savings specifically in indoor home or eldercare camera footage was found.

## 5. Real-time open-vocabulary detectors designed for speed (YOLO-World, YOLOE, OmDet-Turbo, etc.): speed, small objects, licences

### Takeaway
YOLOE and YOLO-World are 10-100x faster than OWLv2. YOLOE-v8-L reaches 35.9 LVIS AP at 102.5 FPS (T4, TensorRT, 640 px). Neither is permissively licensed: YOLOE's repo is **AGPL-3.0** (built on Ultralytics), YOLO-World is **GPL-3.0**, and Ultralytics itself is AGPL-3.0. OmDet-Turbo is **Apache-2.0** and is in HF Transformers ≥4.45, reporting 140 FPS (Tiny, TensorRT, A100). That makes it the strongest permissive "fast open-vocab" alternative or pre-filter. None of these papers report small-object AP.

### Cited Findings
- YOLOE results on LVIS minival (fixed AP), with FPS on T4/TensorRT and on iPhone 12/CoreML:
  - YOLOE-v8-S: 27.9 AP, 305.8 / 64.3 FPS.
  - YOLOE-v8-M: 32.6 AP, 156.7 / 41.7 FPS.
  - YOLOE-v8-L: 35.9 AP (APr 33.2), 102.5 / 27.2 FPS.
  - YOLOE-11-L: 35.2 AP, 130.5 FPS (T4).
  - YOLO-Worldv2-L for comparison: 35.5 AP (APr 25.6), 80.0 FPS (T4).
  - The models are listed at 640 px. — [YOLOE, arXiv 2503.07465 (ICCV 2025)](https://arxiv.org/html/2503.07465v2); [THU-MIG/yoloe](https://github.com/THU-MIG/yoloe)
- YOLOE's prompt-free mode uses a built-in 4,585-name vocabulary and runs at 25.3 FPS for v8-L (T4, PyTorch). — [THU-MIG/yoloe](https://github.com/THU-MIG/yoloe)
- YOLOE licence: the repository is **AGPL-3.0**. It is also shipped inside the Ultralytics package, which is AGPL-3.0 or commercial. A Hugging Face card on a PR branch lists "mit", which conflicts with the repo; treat the repo's AGPL as authoritative. — [THU-MIG/yoloe](https://github.com/THU-MIG/yoloe); [Ultralytics YOLOE docs](https://docs.ultralytics.com/models/yoloe); [HF card (PR branch)](https://huggingface.co/jameslahm/yoloe/raw/refs%2Fpr%2F1/README.md)
- YOLO-World licence: the README states it is under GPL-3.0 and "supported for commercial usage", with a separate commercial licence available from the authors. Input sizes are 640, 800 and 1280 (e.g. YOLO-World-S at 640: LVIS AP 18.5). The repo documents ONNX export and TFLite INT8; TensorRT was marked "coming soon". — [AILab-CVC/YOLO-World](https://github.com/AILab-CVC/YOLO-World)
- OmDet-Turbo results (A100):
  - Base: zero-shot COCO 53.4 AP, 100.2 FPS with TensorRT + language cache.
  - Tiny (Swin-T): COCO 42.5 / LVIS 30.3, 21.5 FPS in PyTorch and 140.0 FPS in TensorRT.
  - Licence: repo is Apache-2.0. It was integrated into HF Transformers 4.45.0 (`omlab/omdet-turbo-swin-tiny-hf`). ONNX export works (fixed input size, no post-processing), but there are no TensorRT export instructions. — [om-ai-lab/OmDet](https://github.com/om-ai-lab/OmDet); [arXiv 2403.06892](https://arxiv.org/abs/2403.06892)
- NanoOWL (OWL-ViT v1 on TensorRT) is Apache-2.0, as noted in section 1. — [NVIDIA-AI-IOT/nanoowl](https://github.com/NVIDIA-AI-IOT/nanoowl)

### Inferences
- A cascade is a good fit for this budget: a fast permissive detector (OmDet-Turbo-Tiny, or a closed-set detector) runs on every frame or tile, and OWLv2 confirms only candidate regions or uncertain cases. OWLv2 B/16 stays the accuracy anchor but runs far less often.
- YOLO-class models at 640 px are weak on small objects in 1280x720 frames unless tiled. They are cheap enough that tiling them (e.g. 6 tiles per frame) still costs much less than a single OWLv2 pass. That is an inference: no RTX 4060 numbers or APsmall figures were published.
- Licence flag: YOLOE (AGPL-3.0), Ultralytics (AGPL-3.0) and YOLO-World (GPL-3.0) fail a "permissive only" requirement. OmDet-Turbo, NanoOWL and OWLv2 (Apache-2.0 via HF/big_vision) pass. The OWLv2 licence is from background knowledge and was not re-fetched this session.

### Gaps
- No RTX 4060/4070 FPS numbers for YOLOE, YOLO-World or OmDet-Turbo. The published hardware is T4, A100 and iPhone 12. The T4 has fewer FP16 tensor TFLOPS than an RTX 4060, so the T4 figures are a reasonable lower bound (inference).
- None of these papers report APsmall. OmDet-Turbo weight licence terms on HF were not separately confirmed.
- Grounding DINO 1.5 Edge and similar were not covered: the main release is API-only (unverified this session).

## 6. Power and thermal considerations for 24/7 inference on a desktop GPU

### Takeaway
The RTX 4060's nominal TGP is 115 W. Real idle draw is about 11-15 W, although software sensors misreport about 50 W because the card lacks full power sensing. Duty-cycled inference (one batch every 2 s, plus gating) keeps average power near idle, and a lower power limit costs little performance on Ada. No source specific to 24/7 inference was found.

### Cited Findings
- RTX 4060 nominal TGP is 115 W. Some partner boards run around 130 W, e.g. about 130 W measured on an Asus Dual OC. — [Tom's Hardware RTX 4060 review](https://www.tomshardware.com/reviews/nvidia-geforce-rtx-4060-review-asus-dual/8); [Igor's Lab 115 W limit test](https://www.igorslab.de/en/nvidia-geforce-rtx-4060-8-gb-mit-echtem-115-watt-limit-getestet-ende-der-pracht/)
- The RTX 4060 cannot measure power accurately below about 50 W. Software shows about 51-52 W at idle, but independent measurement found 8-15 W, and an NVIDIA representative stated idle should be 11-12 W. — [Tom's Hardware forum thread](https://forums.tomshardware.com/threads/isnt-this-an-unusually-high-board-power-draw-for-an-8gb-rtx-4060.3863192); [TechSpot thread](https://www.techspot.com/community/topics/unusually-high-board-power-draw-on-a-rtx-4060-8gb.289410/)
- Igor's Lab measured real-rail draw in games exceeding the stated limit at stock settings. — [Igor's Lab](https://igorslab.de/en/nvidia-geforce-rtx-4060-8-gb-in-an-objective-review/8)

### Inferences
- Energy arithmetic: about 12 W idle ≈ 0.29 kWh/day, and 115 W sustained ≈ 2.8 kWh/day. With FP16 TensorRT OWLv2 taking perhaps 0.1-0.3 s per 4-camera batch every 2 s (a 5-15% duty cycle, unmeasured), plus motion gating, the average is likely to be tens of watts at most. Measure at the wall.
- `nvidia-smi -pl` can cap power for 24/7 thermals and fan noise. Ada cards usually lose a small share of performance at moderate caps, but no source quantified this for inference.
- Short periodic bursts keep temperatures low. The main 24/7 risks are fan wear and dust in a home desktop, not GPU silicon limits (general knowledge, not sourced here).

### Gaps
- No published 24/7 inference reliability or thermal study for RTX 40-series consumer cards was found.
- No inference-specific power-limit versus throughput curves for the RTX 4060/4070.
