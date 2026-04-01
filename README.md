# Face Identity & Engagement Analysis System

This project implements a video analytics pipeline to detect faces, recognize known individuals, track unknown identities across frames, and estimate engagement levels (“energy”) in multi-person environments.

It generates:
- `report.html` — offline visual report  
- `integration_output.json` — structured output  

---

## Key Highlights

- **Cross-frame identity tracking (unknowns)**  
  Designed a memory-based system that assigns persistent IDs (`UNKNOWN_001`, etc.) and maintains consistency across frames using embedding similarity. Includes adaptive updates (running average) to handle lighting and pose variations.

- **Strict threshold-based recognition**  
  Used a conservative matching threshold (0.55) to reduce false positives and avoid incorrect identity assignment.

- **Handling small and low-quality detections**  
  - Discarded extremely small or unreliable face crops  
  - Upscaled valid small faces using bicubic interpolation (`cv2.INTER_CUBIC`) to preserve feature quality  

- **Compute-efficient processing**  
  - Detection performed at reduced resolution for speed  
  - Video sampled into a fixed number of keyframes (default: 20) instead of processing every frame  

- **Multi-factor engagement estimation**  
  Combined brightness, eye openness (via facial landmarks), and motion (optical flow) into a unified energy score (0–100).

- **Noise control and deduplication**  
  Prevented duplicate detections within frames and ensured stable identity assignment across time.

- **End-to-end pipeline design**  
