# Alternative / Complementary Sensing and Prior Assistive Systems for Finding Misplaced Objects (Dementia, Home), 2019-2026

Research date: 2026-12-19. About 20 tool calls; web search plus targeted fetches. Many hardware figures come from vendor or maker sources, and each is flagged as such where it appears.

## Q1. Tag-based localisation (BLE RSSI/AoA, UWB, UHF RFID, NFC; hearing-aid BLE)

### Takeaway
BLE RSSI (Bermuda/ESPresense) is reliable only at **room level**, and only with a proxy in each room. BLE 5.1 AoA and UWB can reach **~10 cm** under good conditions, but they need dedicated anchors: Nordic/SiLabs arrays for AoA, DW3000 modules for UWB. Apple's and Samsung's UWB ecosystems are closed to third-party integration. Small (~28 mm) glasses tags exist, but their batteries last only weeks. Hearing aids are not dependable beacons. Manufacturer apps mostly record the *phone's GPS at the time of last connection* rather than locating the aid continuously.

### Cited Findings
**BLE RSSI room presence (Bermuda / Home Assistant)**
- Bermuda in practice works per room: put an ESP32 Bluetooth proxy in each room, assign it to that room's area in Home Assistant, and the room with the strongest RSSI wins. Its own wiki still lists full 2D trilateration ("location-on-a-map") as a future goal. The author describes it as giving "reasonably good room-based presence detection (assuming you have a proxy in that room)". — [Bermuda GitHub wiki](https://github.com/agittins/bermuda/wiki); [Bermuda README](https://raw.githubusercontent.com/agittins/bermuda/main/README.md); [Derek Seaman blog, Dec 2025](https://www.derekseaman.com/2025/12/home-assistant-track-whos-in-each-room-with-esphome-bermuda-ble.html)
- Users report frequent "Unknown" areas and devices jumping between rooms. Some add a "double trigger" to avoid false automations. A maintainer says altitude/floor estimation is much less accurate and multi-floor homes need more proxies. — [HA community thread](https://community.home-assistant.io/t/bermuda-bluetooth-ble-room-presence-and-tracking-custom-integration/625780/1)
- A third-party fork, "BLE Trilateration", claims 2D/3D and multi-floor tracking with at least 3 ESP32/Shelly anchors. Its accuracy is unverified. One user found ESPresense harder to configure than Bermuda. — [philbert/ble-trilateration](https://github.com/philbert/ble-trilateration)

**BLE 5.1 direction finding (AoA)**
- An OST (Switzerland) thesis measured AoA error within ±2° in an anechoic chamber and claims ~10 cm localisation precision "under ideal conditions". — [OST abstract](https://www.ost.ch/fileadmin/dateiliste/97_daten/abstracts/6a260dcd-fe42-4fbb-ad98-ac6a97b803cb.pdf)
- An experimental paper compares BLE 5.1 direction finding indoors and outdoors (2021). — [arXiv 2103.04121](https://ar5iv.labs.arxiv.org/html/2103.04121)
- Commercial reference hardware: u-blox XPLR-AOA kits on the Nordic nRF52833 (2021), with C211 antenna-array anchors plus tags. Silicon Labs offers a 16-antenna reference array with an SDK. TI publishes a compact PCB AoA array design (TIDA-029). — [Nordic news 2021](https://www.nordicsemi.com/News/2021/07/Nordics-nRF52833-SoC-powers-u-bloxs); [Nordic Direction Finding](https://www.nordicsemi.com/Products/Wireless/Bluetooth-Direction-Finding); [TI design](https://ti.com/lit/tida029); [SiLabs AoX talk](https://silabs.com/documents/public/presentations/q-a-tech-talks-bluetooth-aox-solutions.pdf)
- A University of Porto paper built and evaluated a BLE 5.1 circular antenna array (2022). It is unclear whether the design files are public. — [arXiv 2204.12188](https://www.arxiv.org/abs/2204.12188)
- An Arduino forum thread notes that AoA has no hardware or library support in the Arduino ecosystem. — [Arduino forum](https://forum.arduino.cc/t/how-to-get-angle-of-arrival-bluetooth-5-1/957675)

**UWB**
- An open-hardware ESP32 + DWM3000 system reaches up to 10 cm accuracy using two-way ranging between one tag and five anchors. Each ranging cycle can be cut to 50 ms without losing accuracy (arXiv 2403.10194, 2024). — [arXiv 2403.10194](https://arxiv.org/abs/2403.10194)
- Maker repos for ESP32-DWM3000 RTLS claim ~10 cm with DS-TWR, but only after per-device antenna-delay calibration. — [GitHub DhamuVkl](https://github.com/DhamuVkl/ESP32-DWM3000-UWB-Indoor-RTLS-Tracker); [Circuit Digest repo](https://github.com/Circuit-Digest/ESP32-DWM3000-UWB-Indoor-RTLS-Tracker)
- As of 2023 there was "no fully functional Arduino library" for DW3000; a Makerfabs library was suggested as a starting point. — [Arduino forum 2023](https://forum.arduino.cc/t/building-an-indoor-positioning-system-using-esp32-uwb/1146441.md)
- In the ULoc research system (UCSD, 2021), a low-power UWB design gave a tag life of 876 days, against 180 days for a "traditional" system. This is research hardware, not DW3000. — [ULoc paper](https://www.acsu.buffalo.edu/~roshana/assets/pdf/uloc.pdf)
- Apple has not given third parties access to AirTag/U1 precision finding. Developers can range only between Apple U1 devices and FiRa/U1-compatible third-party UWB accessories, through the Nearby Interaction API (iOS 15+). — [Apple dev forum](https://developer.apple.com/forums/thread/678600); [TechCrunch](https://techcrunch.com/?p=2464604)
- As of Feb 2026, the Moto Tag was the only Android Find Hub tracker with UWB. Third-party Find My tags do not get UWB. — [9to5Google, Feb 2026](https://9to5google.com/2026/02/15/android-find-hub-trackers-uwb/)
- Open BLE options: OpenHaystack ESP32 tags (Find My compatible, with privacy warnings). Nordic's $29 nRF54L15 Tag board supports both Apple Find My and Google Find Hub; whether it has UWB is not stated. — [Hackster OpenHaystack](https://www.hackster.io/news/eric-nam-demonstrates-openhaystack-s-esp32-powered-airtag-compatibles-but-raises-privacy-warnings-fa65045568b4); [Hackster nRF54L15 Tag](https://www.hackster.io/news/this-29-board-is-like-a-hackable-airtag-5bb8146b8cf8)
- UWB used for dementia-care item loss: the "PinPoint" UWB RTLS uses ~1 cm² tags ("paper clip / micro SD" size) with a claimed 1-year battery and ~1 ft location accuracy. Items tagged were denture cases, hearing-aid cases, glasses cases, jewellery boxes, clothing and wheelchairs. **Caveats:** the accuracy and battery figures are claims, not measurements; two authors are affiliated with the developer companies; the tags were shown to staff but not tested in use. — [Siddoju et al., Gerontechnology 2024 (PMC12734797)](https://pmc.ncbi.nlm.nih.gov/articles/PMC12734797/)

**Passive UHF RFID**
- Phase-based localisation with a UHF RFID array gives a mean indoor accuracy of <30 cm. Larger arrays could reach centimetre scale in simulation. These are lab setups, not consumer hardware. — [PMC4970029](https://pmc.ncbi.nlm.nih.gov/articles/PMC4970029); [PMC8126140](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8126140/)
- A UHF RFID reader carried on a robot has been used for localisation with a Kalman smoother (2021). — [PMC7865928](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7865928/)
- Passive read range varies from "a few feet to well over 30 feet" depending on conditions. Repeated scans from a moving scanner can leave tag position uncertain. — [US patent 11907798](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11907798)

**Glasses tags (commercial)**
- Orbit Glasses tracker: sticks inside the frame arm, has a siren and last-seen GPS, battery "up to 1 month". A forum user reports 4-6 weeks. Retailers list it as discontinued. — [Adorama](https://www.adorama.com/orbitglasses.html); [MacRumors forum](https://forums.macrumors.com/threads/orbit-x-glasses-world-smallest-find-my-tracker.2408009)
- Findy (CES 2021) measures 28 mm × 5 mm and is marketed as the "smallest and lightest eyeglass finder". tag8 Dolphin Spec Finder is rechargeable and has setup complaints. — [Vision Monday 2021](https://www.visionmonday.com/launchpad/eyecare-1/article/findy-a-compact-eyeglass-finder-debuts-at-ces-2021-1/); [tag8](https://shop.kesari.in/products/eyewear-tracker)

**Hearing aids**
- myPhonak (v6.9+; Infinio, Lumity, Terra+) shows the last known location where the aids were connected, then gives signal-strength guidance when nearby. Oticon Companion and Philips HearLink 2 offer similar "Find my hearing aids" features, which need location permission set to "Always". Philips shows the date and time of last connection. — [Phonak KB](https://www.phonak.com/en-us/support/knowledge-base/articles/how-can-i-find-my-hearing-aid-if-i-ve-lost-it); [Oticon](https://www.oticon.com/support/troubleshooting/oticon-app/how-to-use-find-my-hearing-aids); [Philips](https://www.hearingsolutions.philips.com/en-us/support/troubleshooting/accessory-and-app-troubleshooting/how-to-use-find-my-hearing-aids)
- Miracle-Ear's app uses the phone's GPS, not the aids, for last-known location. — [Miracle-Ear](https://www.miracle-ear.com/blog-news/lost-hearing-aid)
- Third-party scanner apps (HearFind, "Find My Hearing Aid") work only if the aid is charged and "actively advertising" over BLE. One app warns that some aids use proprietary Bluetooth links. Reviews report failures. — [HearFind](https://apps.apple.com/us/app/hearfind/id1520443343); [Find My Hearing Aid & Devices](https://apps.apple.com/app/id1477013648)

### Inferences
- A hybrid design looks sensible: Bermuda answers "which room", cameras or the robot answer "where in the room". Bermuda's room-level answer could narrow the camera or robot search. That holds only if each room has a proxy and tags advertise often enough.
- Glasses and hearing aids are where cameras fail, but they are also hard to tag. Glasses tags are ~28 mm long, need recharging every few weeks, and a person with dementia may remove them. Tagging the **cases** (glasses or hearing-aid case), as the PinPoint study did, may be more practical.
- An ESP32 + DWM3000 UWB setup gives decimetre accuracy and is open. It needs several anchors (3-5 per area), per-device calibration, and immature libraries. A DW3000 tag is also far larger than a coin-cell BLE tag, so it is hard to fit on glasses.
- A hearing aid's own BLE advertising appears to depend on the model and state, and stops when the aid is switched off, in its case, or out of battery. A switched-off aid in a drawer would therefore be invisible. It may be a usable signal when the aid is on but unworn, but that must be tested per model.

### Gaps
- No measured, independent accuracy or battery figures for small commercial UWB tags in homes. The PinPoint figures are unverified claims.
- I found no authoritative statement on whether specific hearing-aid models advertise continuously when unpaired. Signia and ReSound features were not found.
- NFC was not researched in depth. Its centimetre read range makes it a check-in mechanism (e.g. a "tap keys on the hook" station), not a locator. I found no sources for this in the time available.
- No price data for consumer UHF RFID readers suitable for the home.
- I could not confirm whether ESP32 variants (C6/H2/S3) support BLE 5.1 CTE/AoA. My working assumption is that they do not, and the forum source only covers Arduino.

## Q2. Camera options (4K, PTZ/zoom, FOV, IR/night, RGB-D)

### Takeaway
Optical zoom (PTZ) is the one camera upgrade that physically adds pixels on target. ZoomPatch (2025) shows the method for small-object video analytics. 4K roughly doubles linear pixels per object over 1080p (e.g. 16 px glasses become ~32 px at 4K, or ~24 px at 1440p), but small sensors lose that gain in low light and IR. No independent benchmarks compare 1080p and 4K for small-object detection at night.

### Cited Findings
- ZoomPatch (Applied Sciences/MDPI, 2025) is a real-time adaptive PTZ scheduling framework for small-object video analytics. It treats optical zoom as resolution "software enhancement cannot recover" and models expected accuracy gain as a function of object size and zoom factor. It spreads PTZ latency across frames because small objects persist, and notes that mechanical latency and configuration complexity are the main obstacles. — [MDPI Appl. Sci. 16(6):2934](https://www.mdpi.com/2076-3417/16/6/2934)
- An industrial PTZ marker-tracking paper reports ~130 ms control latency and uses 8 discrete calibrated zoom levels. — [arXiv 2311.02937](https://arxiv.org/pdf/2311.02937)
- Patents describe the "zoom → wait until stationary → re-detect" loop. In one, a too-small detection triggers zoom and the detector runs again after PTZ settles. — [US 9418320](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/9418320); [US 8170277](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/8170277)
- Resolution and night trade-off (vendor sources): at 40 ft, 1080p gives ~48 pixels per foot and 4K ~96. High-resolution small sensors have smaller pixels that are "starved for light" at night, giving noise or washed-out images. IR night vision is monochrome, and IR can reflect off glass and fog the image. — [Reolink resolution comparison](https://reolink.com/blog/security-camera-resolution-comparison-examples/); [Reolink night vision](https://reolink.com/blog/night-vision-security-camera/); [Eufy 12MP vs 4K](https://www.eufy.com/blogs/security-camera/12mp-vs-4k-security-camera)
- "A light-sensitive 2MP camera is better at night than a 4K one that produces a grainy, dark image." (vendor opinion) — [Eagle Eye Networks](https://www.een.com/fr/?p=194054)
- RGB-D in elderly homes: MISO (2023) is an RGB-D inactivity monitor for older adults living alone. It keeps frames only in RAM and has no internet connection. — [arXiv 2311.02249](https://arxiv.org/pdf/2311.02249)

### Inferences
- Under the current geometry, narrowing FOV or adding zoom is the main way to lift keys and hearing aids above a detectable pixel count. Going from 100° to ~50° FOV roughly doubles pixels on target. The cost is coverage, so a fixed wide camera plus one PTZ "look-closer" camera per main room is a plausible hybrid.
- Consumer PTZ models (e.g. Tapo C2xx-class, Reolink E1 Zoom-class) usually expose ONVIF PTZ. This is my assumption, not verified here; check ONVIF Profile S/PTZ support before buying.
- Off-the-shelf depth cameras have range and resolution limits at 3-5 m that make them unlikely to help with tiny objects from ceiling corners. They fit better on the robot for close-range verification. I found no direct source for this.
- IR night mode will probably degrade small-object detection further: monochrome, more noise, and reflections from glasses lenses, which matches the earlier finding that glasses saturate. Nighttime search may be better left to the robot with its own light, or done after turning room lights on.

### Gaps
- No independent benchmark of 1080p, 1440p and 4K small-object detection under indoor IR.
- No data on PTZ consumer-camera zoom latency or ONVIF reliability for this use case.

## Q3. Active search with the mobile robot

### Takeaway
Since 2023 there has been a clear line of robot object-search work that suits a "fixed cameras unsure → send robot" design: OK-Robot, OneMap, uncertainty-aware active perception, and especially memory-based search with absence detection (Nov 2026). A 2023 HRI system on a Fetch robot was built specifically to log objects for people with memory problems.

### Cited Findings
- Ayub et al. (University of Waterloo, HRI 2023) reprogrammed a Fetch mobile manipulator to detect, track and keep a memory log of user-specified objects. Users query it from a phone or PC, and it reports when and where it last saw the item. Studies with people with dementia were planned. The press release gives no accuracy figures. — [Yahoo/The Conversation, 28 May 2023](https://uk.news.yahoo.com/home-robot-could-help-people-150000062.html)
- OK-Robot (Jan 2024) combines open-knowledge models for pick-and-drop. It achieved 58.5% success across 10 real homes, with an iPhone pre-scan to build the map. — [arXiv 2401.12202](https://arxiv.org/html/2401.12202v2)
- OneMap (Sep 2024) builds a real-time, reusable open-vocabulary semantic map for consecutive object searches and runs on a Jetson Orin AGX. — [arXiv 2409.11764](https://arxiv.org/html/2409.11764v2)
- Uncertainty-Informed Active Perception for open-vocabulary object-goal navigation (ECMR 2025) uses an uncertainty-aware frontier exploration planner. — [arXiv 2506.13367](https://arxiv.org/abs/2506.13367)
- Active Open-Vocabulary Recognition (Nov 2023): an embodied agent with CLIP moves to get better viewpoints. — [arXiv 2311.17938](https://export.arxiv.org/pdf/2311.17938)
- HomeRobot open-vocabulary mobile manipulation benchmark (2023/24). — [arXiv 2306.11565](https://arxiv.org/html/2306.11565v2)
- Paul, Butani, Martinson (arXiv 2611.07493, 5 Nov 2026) report that existing text- and visual-embedding memory search reaches at most 9% specificity, so it almost never says "not here". Their two-stage design, caption-based retrieval followed by **visual verification**, matches exhaustive search reliability with about an order of magnitude fewer detector calls. It runs on board a mobile manipulator with a single consumer GPU. — [arXiv 2611.07493](https://arxiv.org/abs/2611.07493)
- A robot-assisted smart-home multi-agent system (RAS) pairs a smart home with a mobile robot to support older adults' activities. It is not specific to object finding, and the date was not confirmed. — [NSF PAR 10096204](https://par.nsf.gov/servlets/purl/10096204)

### Inferences
- A suitable pattern: the fixed cameras plus a room hint from BLE give candidate locations and confidence. A low-confidence result sends the robot to the world coordinate, where it verifies close up with its own camera (a few pixels become hundreds). This is the "retrieve then verify" split shown in 2611.07493, and it also gives a principled "not found here" answer, which matters to avoid misleading a person with dementia.
- A robot-mounted camera at 0.5-1 m from a table solves the pixel problem for keys and hearing aids. Its weaknesses are objects inside drawers or bags and in places the robot cannot reach, such as high shelves or under furniture.

### Gaps
- No user study found of a robot object-finder actually deployed with people with dementia. The Waterloo dementia studies were only "planned".
- Small-object-specific active-search metrics for keys or hearing aids were not found.

## Q4. Prior assistive object-finding systems for dementia / older adults

### Takeaway
The evidence is thin and mostly feasibility-level. MemPal (2025, wearable camera + LLM, 15 older adults at home) is the strongest in-home study. TROUVE (France, 2013-16) and a 2024 UWB dementia-care interview study supply the usability lessons: sound cues help find hidden items, but programming burden, unpleasant sounds and tag removal are problems. A 2026 scoping-review protocol confirms that most systems never got past the prototype stage.

### Cited Findings
- **MemPal** (MIT Media Lab; arXiv Feb 2025; ACM IUI 2025): a wearable camera feeds a multimodal LLM that keeps a real-time text diary of activities, with voice-based retrieval of lost objects. In a within-home study with N=15 older adults reporting memory decline, audio assistance reduced search time and the number of objects searched compared with no aid, and user perceptions were positive overall. — [arXiv 2502.01801](https://arxiv.org/abs/2502.01801); [MIT Media Lab](https://www.media.mit.edu/publications/mempal); [DSpace@MIT](https://dspace.mit.edu/handle/1721.1/159037)
- **TROUVE** (France, co-design with older adults with MCI or Alzheimer's, published 2016): existing item locators did not fit the needs of older adults with cognitive disorders. With the Loc8tor, participants disliked the sound and found the device too hard to program. — [IRBM / ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S1959031816000269)
- **UWB RTLS in dementia care** (Siddoju et al., Gerontechnology 2024): 30 interviews with staff in 21 Minnesota long-term care facilities. Item loss causes search time, care disruption and accusations of theft. Staff valued security, tracking several items at once with colour coding, and time saved. They asked for waterproof and heat-proof tags that survive laundry, adhesion residents cannot remove, **audible beeps for items in drawers or piles**, access control and HIPAA compliance, geofencing and location history. Cost and who pays were concerns, and assisted living was seen as a better fit than skilled nursing. Results are from a demonstration only, with no pilot. — [PMC12734797](https://pmc.ncbi.nlm.nih.gov/articles/PMC12734797/)
- The same paper cites a dementia symptom-tracking tool in which 28% of 2,775 users chose "misplacing objects" as a symptom to monitor. The items most often reported lost across studies are keys, glasses, phones and ID papers. — [PMC12734797](https://pmc.ncbi.nlm.nih.gov/articles/PMC12734797/)
- **Scoping review protocol** (Ye, McDonough, Chui, Mihailidis; *Gerontology* 72(5):397-404, March 2026): PRISMA-ScR across 7 databases covering 2015-2025, with 6,556 records screened initially. It expects most systems to be conceptual or prototype, and usability and privacy to be barriers. It notes that caregivers, often ageing spouses, share the stress of lost items. Results have not been published yet. — [Karger](https://karger.com/ger/article/72/5/397/946280/Technology-for-Finding-Misplaced-Objects-in-a-Home)
- **IDEALI** (2022): intuitive localisation of connected devices to support autonomy. — [arXiv 2211.13058](https://arxiv.org/pdf/2211.13058)
- A loss-prevention device service-design study for older adults with dementia (2023). — [PMC10514846](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10514846/)
- A clinical-trial protocol for a mobile informatics memory aid (NCT04700540). — [ClinicalTrials.gov doc](https://cdn.clinicaltrials.gov/large-docs/40/NCT04700540/Prot_SAP_000.pdf)

### Inferences
- What users find useful: audio guidance (MemPal), "last seen at / when" answers (MemPal, Waterloo, hearing-aid apps), beeping for hidden items, and tracking several items at once.
- What users find burdensome: programming or setup (TROUVE), unpleasant sounds, charging tags, tags being removed, and privacy or data-access worries.
- Design implication: the person with dementia should do **no setup**. Answers should be spoken, short, and include "last seen" context. Setup and maintenance belong to the caregiver.

### Gaps
- No RCTs, and no long-term deployments in private homes with people with moderate dementia.
- I could not fetch the TROUVE full text or the 2023 loss-prevention study, so their detailed findings are missing.

## Q5. Privacy-preserving approaches when the person may not be able to consent

### Takeaway
Current practice is: process on the device, keep frames in RAM only, store derived data (detections or poses) rather than video, cut internet access, use privacy filters, and keep cameras out of bathrooms and bedrooms where people dress. Consent follows capacity law. If the person has capacity their choice stands; if not, a best-interests decision is made, using the least intrusive option.

### Cited Findings
- Alzheimer's Society (UK): if the person has capacity, their decision about cameras must be respected even if family disagree. Without capacity, a best-interests decision is required. Consider less intrusive alternatives such as pressure pads, place cameras only where needed, and never where the person toilets, washes or dresses. — [Alzheimer's Society blog](https://www.alzheimers.org.uk/blog/can-i-install-cctv-for-my-loved-one-with-dementia)
- Berridge, Halpern & Levy (AJOB Empirical Bioethics, 2019) discuss cameras in nursing-home rooms: residents' privacy and dignity, and cameras extending to monitoring staff. — [PubMed 30794112](https://pubmed.ncbi.nlm.nih.gov/30794112/)
- A 2017 study of caregivers' views on home surveillance for dementia found caregivers generally accepted it with privacy caveats. People with dementia may start self-monitoring their behaviour when filmed. (Outside the 2019-2026 window but foundational.) — [PMC5486509](https://pmc.ncbi.nlm.nih.gov/articles/PMC5486509/)
- MISO (2023): frames are held only temporarily in RAM for on-the-fly analysis, then discarded. No images or video are stored, and the device has no internet connection. — [arXiv 2311.02249](https://arxiv.org/pdf/2311.02249)
- An edge-AI elderly monitoring system (Micromachines 2023) runs AI only when it detects a person (a wake-up function). — [PMC10536670](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10536670/)
- A YOLOv8n + MediaPipe pipeline converts frames to skeletal coordinates, stores only the pose data, and deletes video, all processed on the device. — [AJIP journal](https://www.accesson.kr/ajip/assets/pdf/58751/journal-14-3-330.pdf)
- PACAS: a fully local embedded smart camera, on the principle of keeping data "as close as possible to its source". — [NSF PAR 10596263](https://par.nsf.gov/servlets/purl/10596263)
- A CHI 2024 study (FHNW) of privacy-preserving video filters in active and assisted living, including stakeholder views. — [FHNW repository](https://irf.fhnw.ch/bitstreams/601c2fb8-d56a-4732-b8d7-d5ca330cb575/download)
- Privacy-Aware Camera 2.0 technical report (2026). — [arXiv 2603.04775](https://arxiv.org/pdf/2603.04775)
- The 2026 Gerontology protocol expects privacy and security concerns to hinder adoption and ethics to be a low priority for developers. — [Karger](https://karger.com/ger/article/72/5/397/946280/Technology-for-Finding-Misplaced-Objects-in-a-Home)
- OpenHaystack/Find My-style tags carry privacy warnings about tracking. — [Hackster](https://www.hackster.io/news/eric-nam-demonstrates-openhaystack-s-esp32-powered-airtag-compatibles-but-raises-privacy-warnings-fa65045568b4)

### Inferences
- For this project: run detection locally on the RTX box. Keep only an object-location table (label, world coordinate, timestamp, confidence), not frames. Block the cameras from the internet (VLAN, no vendor cloud). Mask or omit bathroom and dressing areas. If close-up crops of objects are kept for verification, blur people in them.
- Tags are generally less privacy-invasive than cameras because they track objects, not the person. This favours a "tags first, camera or robot verification only on request" approach. The robot camera, by contrast, can be active only during an explicit search.
- Document a best-interests or consent process (capacity assessment, family involvement, periodic review) in line with the Alzheimer's Society guidance.

### Gaps
- I found no formal international ethics standard specific to object-finding cameras. Guidance is general CCTV and dementia guidance.
- I did not cover GDPR or other jurisdiction-specific household-exemption analysis.
