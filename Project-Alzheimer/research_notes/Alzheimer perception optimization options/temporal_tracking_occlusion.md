# Temporal, tracking and scene-memory methods for a fixed-camera "where did I leave my X" system (2022-2026)

Scope note: about 17 tool calls (searches plus fetches of primary pages). Claims below are sourced. Things I believe but could not verify in this session are marked as unverified in Inferences or Gaps. Search date: 2026-12-19.

## Correlated detector misses: temporal aggregation, test-time augmentation and prompt ensembling on static scenes

### Takeaway
I found no paper that measures how correlated per-frame detector misses are on a static surveillance scene. That suggests the system's independence assumption has never been checked in the literature. The best evidence is that flip plus multi-scale test-time augmentation (TTA) raises small-object recall a little, about +3 AR points at 2-3x compute. Temporal feature aggregation mostly helps moving objects; for tiny stationary objects it is explicitly designed to do no harm, not to help.

### Cited Findings
- Ultralytics YOLOv5 TTA (3 scales plus a left-right flip, merged before NMS) raised COCO small-object AR@100 from 0.524 to 0.553. Inference typically takes about 2-3x as long. — [Ultralytics TTA docs](https://docs.ultralytics.com/yolov5/tutorials/test_time_augmentation/)
- A small-bird detection competition entry (arXiv 2401.01018, Jan 2024) combined higher input resolution, multi-scale inference, flips and weighted boxes fusion. I saw no per-component ablation in the excerpts. — [arXiv 2401.01018](https://arxiv.org/pdf/2401.01018)
- WACV 2023 workshop work on tiny objects in static-camera video (a spatio-temporal YOLOv5) says standard temporal aggregation methods "were found to be ineffective" for tiny object detection because object features correlate poorly between frames. Its design improves tiny *moving* objects "without deteriorating performance on stationary objects". — [Corsel et al., WACVW 2023](https://openaccess.thecvf.com/content/WACV2023W/RWS/papers/Corsel_Exploiting_Temporal_Context_for_Tiny_Object_Detection_WACVW_2023_paper.pdf)
- A 2022 journal paper says misaligned aggregation of small objects "blurs the already limited visual differences among small object categories" and lowers precision. — [Applied Intelligence 2022](https://link.springer.com/article/10.1007/s10489-022-03529-w)
- A tubelet-based small-object video detector (FANet, 2020) reports +5.4% mAP over a single-frame baseline on USC-GRAD-STDdb. — [arXiv 2004.00451](https://arxiv.org/abs/2004.00451v2)
- LSTFE-Net (CVPR 2023) is a long/short-term feature enhancement network for video small-object detection. — [CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Xiao_LSTFE-NetLong_Short-Term_Feature_Enhancement_Network_for_Video_Small_Object_Detection_CVPR_2023_paper.pdf)
- OWL-ViT supports one-shot and few-shot *image-conditioned* queries: the text query embedding is replaced by the embedding of a detected box on an example image, and k examples are averaged. The paper reports significant COCO AP50 gains as k grows (k=10 best). — [OWL-ViT, ECCV 2022 / arXiv 2205.06230](https://arxiv.org/pdf/2205.06230)
- OWL-ViT-style inference can ensemble several prompt templates (for example "a photo of a {}"). — [PoliTo thesis 2025](https://webthesis.biblio.polito.it/35402/1/tesi.pdf)
- OWLv2's self-training (OWL-ST) raised LVIS rare-class AP from 31.2% to 44.6% for L/14. This is an AP figure, not recall. — [arXiv 2306.09683](https://arxiv.org/pdf/2306.09683v3.pdf)

### Inferences
- On a static scene the input pixels barely change from frame to frame, so a deterministic detector gives nearly the same output each time. Misses are then close to perfectly correlated, apart from sensor noise and lighting drift. The effective number of independent trials is roughly the number of *distinct inputs*, not the number of frames. Each meaningfully different view is roughly one independent trial: a TTA variant, another camera, a different prompt or image query, or a frame after the scene or lighting changed.
- Practical design implication: in the absence rule, count misses only from distinct views, not from consecutive frames. Alternatively, add a correlation discount: treat N consecutive misses on an unchanged image as about one miss, and use a cheap pixel-difference check to decide whether a frame is "new". This directly addresses problem (1).
- Image-conditioned OWL queries (crops of the user's actual glasses, phone and wallet captured from these cameras) probably give errors that differ from text queries. A per-object union of text and image queries is a plausible way to decorrelate misses. This is unverified for OWLv2 specifically.
- TTA changes the input deterministically, so its gains are bounded. The roughly 3-point AR gain on COCO small objects suggests it cannot turn a 6% wallet detector into a reliable one.

### Gaps
- No source measured the correlation of per-frame misses on static scenes, or of misses across TTA views. Searches for "ensemble diversity / correlated failures" returned nothing relevant. The project would need to measure this itself, for example by logging per-frame hit/miss for a stationary object and computing the autocorrelation or the run-length distribution against a geometric distribution.
- No published OWLv2 recall numbers for image-conditioned versus text-conditioned queries were found.

## Change detection and background modelling (put-down / removed object at pixel level)

### Takeaway
Dual-background (short-term and long-term) subtraction is the classic, cheap and mature way to flag regions that became newly static (put down) or newly empty (removed). Zero-shot, SAM-based scene change detectors from 2024-2026 can compare a "before" and "after" keyframe without training. Both are best used as *triggers and confirmers* for the detector, not as sole evidence.

### Cited Findings
- Dual-background method: two background models updated at different rates (short and long). A pixel that is foreground in the long-term model but background in the short-term model is "temporally static". This indicates abandoned *or removed* items. — [Singh et al., AVSS 2009 (Imperial)](https://spiral.imperial.ac.uk/bitstream/10044/1/21532/2/Abandoned%20object%20detection%20-%20Abhinav%20%28AVSS%2c%20camera%20ready%29.pdf); dual foregrounds: [Porikli et al. 2007](https://eld.bl.uk/catalog/100088941191_0x000001)
- 2024: an adaptive dual-background model combined with a small-object YOLO variant (SAO-YOLO) for abandoned-object detection. — [Zhou & Xu, Sensors, Oct 2024 (PMC11510867)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11510867/)
- Dual-background models robust to illumination changes. — [Park et al., Sensors 2019 (PMC6928649)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6928649/)
- Ghimire and Lee compare single- versus dual-background schemes for temporarily stationary objects. They use normalized cross-correlation to monitor the static object and claim robustness to partial or short full occlusion and to illumination, in real time. The paper was posted to arXiv June 2025 (journal reference 2012). The abstract does not give numbers. — [arXiv 2506.14256](https://arxiv.org/abs/2506.14256)
- GeSCF (arXiv 2409.06214, Sep 2024, revised Mar 2025) is a zero-shot, training-free scene change detector built on SAM. It correlates intermediate SAM encoder features with a skewness-based adaptive threshold, then does geometric-semantic mask matching. F1 scores: VL-CMU-CD 75.4, TSUNAMI 72.8, ChangeSim 54.8. It is invariant to time order (TC = 1.0). By contrast, the trained C-3PO drops from 77.6 F1 in-domain to 4.6 with reversed order and 8.0 on TSUNAMI. Code is at github.com/1124jaewookim/towards-generalizable-scene-change-detection; the page states no licence and gives no runtime. — [GeSCF arXiv](https://arxiv.org/html/2409.06214v4)
- ZeroSCD (Sep 2024) does zero-shot street-scene change detection from place-recognition and segmentation models. — [arXiv 2409.15255](https://arxiv.org/abs/2409.15255)
- Open-vocabulary change detection (2025+): DynamicEarth (training-free, reusing VLMs), UniVCD (frozen SAM2 plus CLIP, Dec 2025), and OmniOVCD (SAM 3, Jan 2026). AnyChange (SAM-based) finds changed regions but gives class-agnostic masks only. These are mostly remote-sensing oriented. — [DynamicEarth 2501.12931](https://arxiv.org/html/2501.12931v1); [UniVCD 2512.13089](https://arxiv.org/html/2512.13089v1); [OmniOVCD 2601.13895](https://arxiv.org/html/2601.13895v1)

### Inferences
- Fixed cameras are the ideal setting for background modelling, and the method is cheap (CPU, per pixel). A long-term/short-term background pair per camera can:
  - **(a) confirm removal.** If the object's last box region now differs from the long-term background in a way consistent with "something left", absence becomes much more credible than a run of detector misses.
  - **(b) veto removal.** If the pixels in the last box are unchanged since the last positive detection, the object is very likely still there, and the misses are the detector's correlated failure. This is the single most direct fix for problem (1).
  - **(c) trigger detection** on newly static regions (put-down events), using crops or upscaled crops, which helps small-object recall.
- SAM-based zero-shot change detection (GeSCF) is heavier: a SAM ViT encoder per image pair. It suits periodic keyframe comparison (for example every few seconds, or when a person leaves a region) rather than every frame. Its 54.8 F1 on ChangeSim (indoor, simulated) suggests indoor small-object change is still hard.
- Lighting changes (lamps switched on or off, daylight) are the main false-positive source for pixel-level change. Use NCC or feature-level comparison rather than raw differences (as in arXiv 2506.14256).

### Gaps
- No runtime figures for GeSCF and no licence stated. GeSCF's code licence needs a check of the repo LICENSE file.
- I found no 2023-2026 benchmark of abandoned/removed-object detection specifically for small household items indoors. CDnet's "intermittent object motion" category is relevant, but I did not fetch its numbers.

## Hand-object interaction and event logging (pick-up / put-down), egocentric episodic memory adapted to fixed cameras

### Takeaway
Mature, MIT-licensed hand-contact detectors exist: 100DOH (2020) and Hands23 (NeurIPS 2023). They output per-hand contact state and the contacted object box, which is exactly the signal needed to log "picked up X / put down X" events. The closest system-level precedent is Lost & Found (RA-L 2025). Ego4D episodic-memory work (VQ2D/VQ3D) solves "where was X last seen" for wearable cameras, and its query-then-localize pattern carries over to fixed cameras.

### Cited Findings
- 100DOH hand_object_detector is MIT licensed. It is a Faster R-CNN ResNet-101 that outputs per-hand box, score, contact state, offset vector to the object, and left/right. Contact states: N (none), S (self), O (other person), P (portable object), F (stationary object or furniture). Object boxes are reliable, but the object state/offset outputs were not trained. Two variants exist: 100K YouTube frames, and 100K+ego, which the authors say is much better on egocentric data. Known limitations: false positives with no people present, and difficulty parsing state when many people are present. No speed is reported. — [ddshan/hand_object_detector](https://github.com/ddshan/hand_object_detector); paper [CVPR 2020, arXiv 2006.06669](https://arxiv.org/pdf/2006.06669.pdf)
- Hands23 detector ("Towards a richer 2D understanding of hands at scale", NeurIPS 2023) is MIT licensed. It is a Faster R-CNN X-101-32x8d FPN that outputs hand box, side, mask, contact state, grasp type, touched-object box, and a second-object box (for example a tool acting on an object). No speed is reported. — [EvaCheng-cty/hands23_detector](https://github.com/EvaCheng-cty/hands23_detector)
- Lost & Found (Behrens et al., arXiv 2411.19162, Nov 2024; IEEE RA-L 2025) updates a 3D scene graph from human-object interactions. It uses hand tracking and device pose from Aria glasses fused with a prior static reconstruction, matches hand-object tracker output to object instances, then tracks the object. It reports 34% lower translational and 56% lower orientational error than the second-best object pose tracker. A robot used the interaction history to retrieve an object from a drawer. The dataset has 96 pick-and-place sequences with 9 objects (Zenodo). — [arXiv 2411.19162](https://arxiv.org/abs/2411.19162v2); [project page](https://behretj.github.io/LostAndFound); [dataset](https://zenodo.org/records/14967441)
- Ego4D Visual Queries 3D: given a video and an image crop of the object, localize its 3D position where it was last seen. EgoLoc (ICCV 2023) shows camera re-localization errors dominated earlier failures. EgoCOL (2023 challenge) recovered 59-62% more camera poses than the baseline. — [EgoLoc arXiv 2212.06969](https://arxiv.org/abs/2212.06969); [EgoCOL arXiv 2306.16606](https://arxiv.org/pdf/2306.16606)
- EAGLE (Nov 2025) unifies 2D/3D visual-query localization with appearance and geometry episodic memory banks; state of the art on Ego4D-VQ. Online episodic-memory VQL (Nov 2024) requires single-pass processing with stored past computations, which is the setting of a live home system. — [EAGLE arXiv 2511.08007](https://arxiv.org/html/2511.08007v1); [Online EM-VQL arXiv 2411.16934](https://arxiv.org/html/2411.16934v1)
- Object permanence: TCOW (CVPR 2023) is a benchmark and model for tracking through occlusion and containment. The authors report "a considerable performance gap" before trackers have true object permanence. — [arXiv 2305.03052](https://ar5iv.labs.arxiv.org/html/2305.03052); [CVPR 2023 paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Van_Hoorick_Tracking_Through_Containers_and_Occluders_in_the_Wild_CVPR_2023_paper.pdf)
- Tracking Any Object Amodally (Dec 2023): adds a plug-in "amodal expander" to existing trackers, +3.3% detection and +1.6% tracking of occluded objects on TAO-Amodal. — [arXiv 2312.12433](https://arxiv.org/abs/2312.12433v2)
- SAM 2 video tracking: the memory bank has limited capacity, and greedy selection of the last n frames brings in bad features during occlusion. SAMURAI adds motion-aware memory selection; SAM2Long (training-free memory tree) improves handling of occlusion and reappearance with negligible overhead. EfficientTAM is a lightweight SAM2 for mobile. — [SAM2Long arXiv 2410.16268](https://arxiv.org/html/2410.16268v3); [SAMURAI arXiv 2411.11922](https://pdf.arxiv.org/pdf/2411.11922); [FMOX benchmark 2512.09633](https://arxiv.org/pdf/2512.09633)

### Inferences
- Proposed event-logging design for fixed cameras: per camera, run a hand-contact detector only inside person boxes. When a hand is in state P (portable object contact) near a tracked object's last location, and the object then stops being detected there, log a pick-up. Mark the object as "carried by person", which is a state distinct from both "present" and "gone". When contact ends and a newly static region appears (from the background model), log a put-down and run the detector on that region. The system then answers "last seen being picked up in the kitchen at 14:02; possibly put down near the sofa at 14:05" rather than a wrong location. This fits the "I don't know" preference.
- Domain shift risk: 100DOH and Hands23 are trained on YouTube and egocentric frames. From a 2.6 m ceiling corner at 1280x720, hands are small (tens of pixels), so contact classification accuracy will likely drop. Upscaled crops of person boxes will probably be needed. This is unverified; I found no third-person overhead evaluation.
- Faster R-CNN X-101 backbones are heavy, but contact detection only needs to run when a person is near a tracked object's location, which keeps cost bounded on an RTX 4060/4070.
- An RGB SAM 2 tracker (memory-based mask propagation) seeded on the object at pick-up could follow a carried object across a few seconds. TCOW and the SAM2 occlusion literature indicate this fails often under hand occlusion, so treat it as a hint.

### Gaps
- No benchmark of hand-object contact detection from fixed overhead or oblique home cameras was found.
- SAM 2 and EfficientTAM licences and speeds were not verified in this session. I believe SAM 2 is Apache 2.0, but this needs a check of the official repo.
- No fixed-camera "where did I leave X" benchmark was found; all episodic-memory benchmarks are egocentric.

## Multi-camera tracking with occlusion reasoning; probabilistic belief maps; Bayesian absence reasoning

### Takeaway
The object-search literature (POMDP-style robots) already uses the right formalism: a per-object belief over locations, updated with a detector observation model that has explicit true-positive and false-positive rates. COS-POMDP shows the gain is largest when the detector is weak (true-positive rate below 40%), which matches the phone and wallet case. None of these papers models temporally correlated misses, which must be added.

### Cited Findings
- COS-POMDP (Zheng et al., 2021/22): correlational observation model avoiding joint belief over all objects; in AI2-THOR it "significantly outperforms" the baseline for targets with true-positive detection rate below 40%. — [arXiv 2110.09991](https://arxiv.org/pdf/2110.09991)
- Language-conditioned observation models for visual object search (2023): the camera observation model's detection probability is conditioned on the object description. It cites OO-POMDP, which factorizes belief into independent per-object distributions. — [arXiv 2309.07276](https://ar5iv.labs.arxiv.org/html/2309.07276)
- Zero-shot object search with a large-scale object-relationship prior (2023): a GNN prior of where objects tend to be, updated online from detections, tested on a Stretch RE2 robot. — [arXiv 2303.06228](https://arxiv.org/pdf/2303.06228)
- POMDP with belief summarized as a metric-semantic grid map (2025). — [arXiv 2502.20606](https://arxiv.org/pdf/2502.20606v1)

### Inferences
- Recommended belief model per object: a distribution over {each discrete location/surface cell, "carried by person k", "out of view / unknown"}. Update rules:
  - **Detection:** up-weight the cell.
  - **Miss in a camera that has the cell in view, unoccluded, with the pixels changed since last seen:** down-weight by the measured per-camera miss probability.
  - **Miss with the pixels unchanged:** almost no update (correlated miss).
  - **Person box over the cell:** no update (occlusion).
  - **Hand-contact event:** move mass to "carried".
- Answer only when the top location's posterior exceeds a high threshold; otherwise say "I don't know; last seen X at time T". This gives a calibrated version of the current consecutive-miss rule.
- Object-relationship priors (glasses on a nightstand, keys by the door) can rank where to look when belief is diffuse. They should never be stated as an answer.

### Gaps
- No paper found on Bayesian absence reasoning with explicitly *correlated* detector observations in surveillance. I also did not find multi-camera small-object (non-person) trackers from fixed home cameras. Multi-view work (MVDet and similar) targets pedestrians, and I did not survey it in this session.

## Person detection / pose for occlusion masks from overhead or oblique views; licences

### Takeaway
Apache-2.0 real-time detectors (RT-DETR/RT-DETRv2, RTMDet, YOLOX, RF-DETR) avoid Ultralytics' AGPL-3.0. For overhead fisheye views, standard upright-box detectors miss non-upright people and rotation-aware methods (RAPiD) exist. A 2.6 m ceiling-corner rectilinear camera is oblique rather than top-down, so COCO-trained detectors should mostly work. No recall figures for that geometry were found.

### Cited Findings
- Licences: RT-DETR and RT-DETRv2 are Apache 2.0, RTMDet (OpenMMLab) is Apache 2.0, YOLOX is Apache 2.0, and RF-DETR is Apache 2.0. Ultralytics YOLO is AGPL-3.0, with custom-trained models also AGPL, and commercial use requires an enterprise licence. These are vendor blogs, so verify the repo LICENSE files. — [Roboflow: commercially usable models](https://roboflow.com/blog/best-commercially-usable-object-detection-models); [Roboflow: Apache vs AGPL](https://roboflow.com/blog/apache-2-rf-detr-vs-agpl); [Lightly 2026](https://lightly.ai/blog/best-ultralytics-alternatives-in-2026)
- RT-DETR reports beating similar-scale YOLOs in both speed and accuracy. — [arXiv 2304.08069](https://arxiv.org/pdf/2304.08069). RTMDet matches or beats YOLOX at comparable sizes. — [arXiv 2212.07784](https://arxiv.org/pdf/2212.07784)
- Overhead fisheye: standard YOLO-style detectors miss non-upright bodies. RAPiD (CVPRW 2020) is a rotation-aware YOLOv3 extension. CEPDOF has 8 classroom videos with up to 13 people and 25,504 annotated frames. WEPDTOF (WACV 2022) is in-the-wild YouTube overhead fisheye footage. A 2023 large-scale fisheye detector beats RAPiD by 7.5% mAP on CEPDOF. — [RAPiD](https://arxiv.org/pdf/2005.11623); [CEPDOF](https://vip.bu.edu/projects/vsns/cossy/datasets/cepdof); [WEPDTOF WACV 2022](https://openaccess.thecvf.com:443/content/WACV2022/papers/Tezcan_WEPDTOF_A_Dataset_and_Benchmark_Algorithms_for_In-the-Wild_People_Detection_WACV_2022_paper.pdf); [arXiv 2307.08252](https://arxiv.org/pdf/2307.08252)

### Inferences
- For occlusion masks, recall matters more than box precision, because a missed person means a false "absent" update. Use a low confidence threshold, dilate the boxes, and keep the existing 6 s hold. Person *segmentation* masks would occlude less area than boxes, but boxes are the safer (conservative) choice for discounting.
- Seated or lying people and partial bodies at frame edges are the likely failure modes for corner cameras (by analogy with the fisheye finding). The person detector's own misses could be logged and checked against the background-model foreground.

### Gaps
- No published person-detector recall numbers for 2-3 m ceiling-corner rectilinear home cameras were found. The project should measure this on its own footage.
- No sourced compute numbers for these detectors on an RTX 4060/4070 were collected in this session.
- Lightweight pose models (for example RTMPose, Apache 2.0 under OpenMMLab) were not verified here. Pose would give wrist keypoints, which are useful for gating hand-contact detection.
