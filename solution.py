import cv2
import json
import base64
import time
import numpy as np
from pathlib import Path
from datetime import date

KNOWN_FACES_DIR = Path("known_faces")
VIDEO_PATH      = Path("video_sample_1.mov/Class_8_cctv_video_1.mov")
REPORT_HTML_OUT  = Path("report.html")
INTEGRATION_OUT  = Path("integration_output.json")

SCHOOL_NAME      = "Demo School"   
MATCH_THRESHOLD  = 0.55            
MAX_KEYFRAMES    = 20              


def load_known_faces(folder: Path) -> dict:
    
    import face_recognition
    known = {}
    for f in folder.iterdir():
        if f.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        encs = face_recognition.face_encodings(face_recognition.load_image_file(str(f)))
        if not encs:
            print(f"  WARNING: no face in {f.name}, skipping.")
            continue
        known.setdefault(f.stem, []).extend(encs)
        print(f" loaded: {f.stem}")
    return known



def extract_keyframes(video_path: Path, max_frames: int) -> list:

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  ERROR: could not open {video_path}")
        return []

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step  = max(total // max_frames, 1)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    print(f"  Total frames: {total}")

    frames, i = [], 0
    while len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if i % step == 0:
            l, a, b = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB))
            frame   = cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)
            frames.append((i, frame))
        i += 1

    cap.release()
    return frames



def detect_and_match(frame: np.ndarray, known: dict, threshold: float) -> list:
    """
    Detect all faces in frame, compare each against known encodings.
    Return a list of dicts - one per detected face:
      {
        "name":       str,          real name OR "UNKNOWN_001" etc.
        "matched":    bool,
        "confidence": float,        1.0 = perfect match
        "bbox":       (x, y, w, h),
        "face_crop":  np.ndarray
      }
    Unknowns are labelled UNKNOWN_001, UNKNOWN_002, ...
    Same unknown face seen across multiple frames keeps the same label.
    Dedup removes multiple detections of the same face in one frame.
    """
    import face_recognition

    SCALE= 0.5  #scaling down the frame for faster detection
    small= cv2.cvtColor(cv2.resize(frame, (0, 0), fx=SCALE, fy=SCALE), cv2.COLOR_BGR2RGB)
    inv= int(round(1.0 / SCALE))  # = 2

    locs= face_recognition.face_locations(small, number_of_times_to_upsample=1)
    encs= face_recognition.face_encodings(small, locs)

    pool_encs= [e for enc_list in known.values() for e in enc_list]
    pool_names= [n for n, enc_list in known.items() for _ in enc_list]

#persistent state across frames(stored as function attributes)
    counter = getattr(detect_and_match, "_counter",   0)
    unk_encs = getattr(detect_and_match, "_unk_encs",  [])
    unk_names = getattr(detect_and_match, "_unk_names", [])

    fh,fw = frame.shape[:2]  #full-frame dimensions for bbox 
    raw = []
    for (t,r,b,l), enc in zip(locs, encs):
        #scale back to full resolution then clamp to frame bounds
        t_f = max(t* inv, 0);  b_f = min(b* inv, fh)
        l_f = max(l* inv, 0);  r_f = min(r* inv, fw)

        crop = frame[t_f:b_f, l_f:r_f]
        if crop.size == 0 or min(crop.shape[:2]) < 20: #dropping extremely small crops
            continue
        if min(crop.shape[:2]) < 100: #upscaled small crops using Intercubic
            s    = 100 / min(crop.shape[:2])
            crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)

        name, conf, matched = "UNKNOWN", 0.0, False
        if pool_encs:
            dists = face_recognition.face_distance(pool_encs, enc)
            idx   = int(np.argmin(dists))
            if dists[idx] <= threshold:
                name, conf, matched = pool_names[idx], round(1.0 - float(dists[idx]), 4), True

        raw.append({"name": name, "matched": matched, "confidence": conf,
                    "bbox": (l_f, t_f, r_f - l_f, b_f - t_f), "face_crop": crop, "_enc": enc})

    #sort confidence
    raw.sort(key=lambda x: x["confidence"], reverse=True)
    kept= []
    for c in raw:
        is_dup= False
        for k in kept:
            if c["matched"] and k["matched"]:
                is_dup = c["name"] == k["name"]
            else:
                is_dup = face_recognition.face_distance([k["_enc"]], c["_enc"])[0] < threshold
            if is_dup:
                break
        if not is_dup:
            kept.append(c)

    memory_threshold = threshold + 0.1 #loosening the threshold for unk images
    for det in kept:
        if det["matched"]:
            continue
        if unk_encs:
            dists= face_recognition.face_distance(unk_encs, det["_enc"])
            best = int(np.argmin(dists))
            if dists[best] <= memory_threshold:
                det["name"]= unk_names[best]
                #update stored encoding with running average to track drift
                unk_encs[best]= (unk_encs[best] + det["_enc"]) / 2.0
                continue
        #new unknown(store n assign)
        counter += 1
        det["name"]= f"UNKNOWN_{counter:03d}"
        unk_encs.append(det["_enc"].copy())
        unk_names.append(det["name"])

    #save state back to function attributes
    detect_and_match._counter   = counter
    detect_and_match._unk_encs  = unk_encs
    detect_and_match._unk_names = unk_names

    for det in kept:
        det.pop("_enc")

    return kept


def compute_face_brightness(face_crop: np.ndarray) -> float:
    
    gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
    return round(float(np.mean(gray)) / 2.55, 2)


def compute_eye_openness(face_crop: np.ndarray) -> float:
    try:
        import mediapipe as mp
        LEFT  = [33, 160, 158, 133, 153, 144]
        RIGHT = [362, 385, 387, 263, 373, 380]

        def ear(pts):
            A=np.linalg.norm(np.array(pts[1]) - np.array(pts[5]))
            B=np.linalg.norm(np.array(pts[2]) - np.array(pts[4]))
            C=np.linalg.norm(np.array(pts[0]) - np.array(pts[3]))
            return (A + B) / (2.0 * C) if C else 0.0

        with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
                                             min_detection_confidence=0.5) as mesh:
            res = mesh.process(cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB))
            if not res.multi_face_landmarks:
                return 50.0
            lm   = res.multi_face_landmarks[0].landmark
            h, w = face_crop.shape[:2]
            pts  = lambda idx: [(lm[i].x * w, lm[i].y * h) for i in idx]
            raw  = float(np.mean([ear(pts(LEFT)), ear(pts(RIGHT))]))
            return round(float(np.clip((raw - 0.15) / 0.20, 0, 1)) * 100, 2)
    except Exception:
        return 50.0


def compute_movement(prev_frame, curr_frame: np.ndarray, bbox: tuple) -> float:
   
    if prev_frame is None:
        return 0.0
    x, y, w, h = bbox
    ph, pw = prev_frame.shape[:2]
    y1, y2 = max(y - 10, 0), min(y + h + 10, ph)
    x1, x2 = max(x - 10, 0), min(x + w + 10, pw)
    rp = cv2.resize(cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)[y1:y2, x1:x2], (0, 0), fx=0.5, fy=0.5)
    rc = cv2.resize(cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)[y1:y2, x1:x2], (0, 0), fx=0.5, fy=0.5)
    if rp.shape[0] < 8 or rp.shape[1] < 8:
        return 0.0
    flow = cv2.calcOpticalFlowFarneback(rp, rc, None, 0.5, 3, 15, 3, 5, 1.1, 0)
    return round(float(min(np.mean(cv2.cartToPolar(flow[..., 0], flow[..., 1])[0]) / 5.0, 1.0)) * 100, 2)


def aggregate_persons(all_detections: list) -> list:
    """
    all_detections is a flat list of dicts from previous steps, each containing:
      name, matched, confidence, face_crop, brightness, eye_openness, movement, frame_idx

    Group by name.
    For each person:
      - average the three energy components
      - compute energy_score = brightness*0.35 + eye*0.30 + movement*0.35
      - pick the sharpest face_crop as the profile image
      - encode that crop as 240x240 base64 JPEG

    Return a list matching the "persons" array in identity_energy.json.
    """
    from collections import defaultdict

    groups = defaultdict(list)
    for d in all_detections:
        groups[d["name"]].append(d)

    prefix        = SCHOOL_NAME.replace(" ", "").upper()[:6]
    known_names   = sorted(n for n in groups if not n.startswith("UNKNOWN_"))
    unknown_names = sorted(n for n in groups if     n.startswith("UNKNOWN_"))

    def sharp(c):
        return cv2.Laplacian(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()

    persons = []

    for name in known_names:
        dets   = groups[name]
        br     = float(np.mean([d["brightness"]   for d in dets]))
        eye    = float(np.mean([d["eye_openness"] for d in dets]))
        mov    = float(np.mean([d["movement"]     for d in dets]))
        score  = round(br * 0.35 + eye * 0.30 + mov * 0.35, 2)
        frames = [d["frame_idx"] for d in dets]
        persons.append({
            "person_id":         None,   # assigned after sort below
            "name":              name,
            "matched":           True,
            "match_confidence":  round(float(np.mean([d["confidence"] for d in dets])), 4),
            "profile_image_b64": encode_b64(max(dets, key=lambda d: sharp(d["face_crop"]))["face_crop"]),
            "frames_detected":   len(dets),
            "energy_score":      score,
            "energy_breakdown":  {"face_brightness": round(br, 2), "eye_openness": round(eye, 2),
                                  "movement_activity": round(mov, 2)},
            "verdict":           verdict(score),
            "first_seen_frame":  int(min(frames)),
            "last_seen_frame":   int(max(frames)),
        })

    for name in unknown_names:
        dets   = groups[name]
        br     = float(np.mean([d["brightness"]   for d in dets]))
        eye    = float(np.mean([d["eye_openness"] for d in dets]))
        mov    = float(np.mean([d["movement"]     for d in dets]))
        score  = round(br * 0.35 + eye * 0.30 + mov * 0.35, 2)
        frames = [d["frame_idx"] for d in dets]
        persons.append({
            "person_id":         None,   # assigned after sort below
            "name":              name,
            "matched":           False,
            "match_confidence":  0.0,
            "profile_image_b64": encode_b64(max(dets, key=lambda d: sharp(d["face_crop"]))["face_crop"]),
            "frames_detected":   len(dets),
            "energy_score":      score,
            "energy_breakdown":  {"face_brightness": round(br, 2), "eye_openness": round(eye, 2),
                                  "movement_activity": round(mov, 2)},
            "verdict":           verdict(score),
            "first_seen_frame":  int(min(frames)),
            "last_seen_frame":   int(max(frames)),
        })

    known_out   = sorted([p for p in persons if     p["matched"]], key=lambda p: -p["energy_score"])
    unknown_out = [p for p in persons if not p["matched"]]

    for idx, p in enumerate(known_out + unknown_out, start=1):
        p["person_id"] = f"{prefix}_P{idx:04d}"

    return known_out + unknown_out


def encode_b64(img: np.ndarray, size=(240, 240)) -> str:
    """Resize to size, encode as JPEG, return base64 string."""
    resized = cv2.resize(img, size, interpolation=cv2.INTER_LANCZOS4)
    _, buf  = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return base64.b64encode(buf).decode("utf-8")


def verdict(score: float) -> str:
    """Returns 'high', 'moderate', or 'low'."""
    return "high" if score >= 75 else "moderate" if score >= 50 else "low"


#HTML report
def generate_report(persons: list, output_path: Path):
    """
    Write a self-contained HTML file to output_path.
    For each person include: profile photo (embedded), name, energy bar, breakdown, verdict.
    Inline CSS only - no CDN, no external links, must work offline.
    Keep it clean - school staff will read this, not engineers.
    """
    identified   = [p for p in persons if     p["matched"]]
    unidentified = [p for p in persons if not p["matched"]]

    VERDICT_COLOR = {"high": "#27ae60", "moderate": "#f39c12", "low": "#e74c3c"}

    def person_card(p):
        eb    = p["energy_breakdown"]
        color = VERDICT_COLOR.get(p["verdict"], "#888")
        bar_w = int(p["energy_score"])
        return f"""
        <div class="card">
          <img src="data:image/jpeg;base64,{p['profile_image_b64']}" alt="{p['name']}">
          <div class="info">
            <div class="name">{p['name']}</div>
            <div class="pid">{p['person_id']}</div>
            <div class="bar-wrap">
              <div class="bar" style="width:{bar_w}%;background:{color}"></div>
            </div>
            <div class="score">Energy: <b>{p['energy_score']}</b>
              &nbsp;<span class="verdict" style="color:{color}">{p['verdict'].upper()}</span>
            </div>
            <table class="breakdown">
              <tr><td>Brightness</td><td>{eb['face_brightness']}</td></tr>
              <tr><td>Eye openness</td><td>{eb['eye_openness']}</td></tr>
              <tr><td>Movement</td><td>{eb['movement_activity']}</td></tr>
              <tr><td>Frames seen</td><td>{p['frames_detected']}</td></tr>
            </table>
          </div>
        </div>"""

    identified_html   = "".join(person_card(p) for p in identified)
    unidentified_html = "".join(person_card(p) for p in unidentified)

    unknown_section = f"""
      <h2 class="section-title unknown-title">
        Unidentified Persons ({len(unidentified)})
      </h2>
      <p class="section-note">
        These faces were detected but did not match any reference photo.
      </p>
      <div class="grid">{unidentified_html}</div>
    """ if unidentified else """
      <p class="section-note" style="color:#27ae60;">
        No unidentified persons detected.
      </p>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>{SCHOOL_NAME} - Energy Report</title>
  <style>
    body      {{ font-family: Arial, sans-serif; background: #f4f6f9;
                margin: 0; padding: 24px; color: #333; }}
    h1        {{ color: #2c3e50; margin-bottom: 4px; }}
    .meta     {{ color: #888; font-size: 0.9em; margin-bottom: 24px; }}
    .summary  {{ background: #fff; border-radius: 8px; padding: 14px 20px;
                display: inline-block; margin-bottom: 28px;
                box-shadow: 0 1px 4px rgba(0,0,0,.08); }}
    .section-title  {{ color: #2c3e50; margin: 28px 0 6px; }}
    .unknown-title  {{ color: #c0392b; }}
    .section-note   {{ color: #666; font-size: 0.88em; margin: 0 0 16px; }}
    .grid     {{ display: flex; flex-wrap: wrap; gap: 16px; }}
    .card     {{ background: #fff; border-radius: 10px; padding: 16px;
                display: flex; gap: 16px; width: 340px;
                box-shadow: 0 1px 4px rgba(0,0,0,.08); }}
    .card img {{ width: 80px; height: 80px; border-radius: 50%;
                object-fit: cover; flex-shrink: 0; }}
    .info     {{ flex: 1; min-width: 0; }}
    .name     {{ font-weight: bold; font-size: 1.05em;
                white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
    .pid      {{ font-size: 0.78em; color: #aaa; margin-bottom: 8px; }}
    .bar-wrap {{ background: #eee; border-radius: 4px; height: 8px; margin-bottom: 6px; }}
    .bar      {{ height: 8px; border-radius: 4px; }}
    .score    {{ font-size: 0.9em; margin-bottom: 8px; }}
    .verdict  {{ font-weight: bold; font-size: 0.85em; }}
    .breakdown{{ width: 100%; font-size: 0.8em; border-collapse: collapse; }}
    .breakdown td {{ padding: 2px 0; }}
    .breakdown td:last-child {{ text-align: right; font-weight: bold; }}
  </style>
</head>
<body>
  <h1>{SCHOOL_NAME} - Student Energy Report</h1>
  <div class="meta">Generated: {date.today().isoformat()}</div>

  <div class="summary">
    <b>Total detected:</b> {len(persons)}
    &nbsp;|&nbsp;
    <b style="color:#27ae60;">Identified: {len(identified)}</b>
    &nbsp;|&nbsp;
    <b style="color:#c0392b;">Unidentified: {len(unidentified)}</b>
  </div>

  <h2 class="section-title">Identified Students ({len(identified)})</h2>
  <div class="grid">{identified_html}</div>

  {unknown_section}
</body>
</html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)


#Integration JSON

def write_integration_json(persons: list, output_path: Path,
                            video_name: str, processing_time: float):
    """
    Write integration_output.json following identity_energy.json exactly.
    Do not add or remove top-level keys.
    """
    output = {
        "source": "p1_identity_energy",
        "school": SCHOOL_NAME,
        "date": str(date.today()),
        "video_file": video_name,
        "total_persons_matched": sum(1 for p in persons if p.get("matched")),
        "total_persons_unknown": sum(1 for p in persons if not p.get("matched")),
        "processing_time_sec": processing_time,
        "persons": persons,
    }
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    t0 = time.time()

    print("Step 1 - loading known faces ...")
    known = load_known_faces(KNOWN_FACES_DIR)
    if not known:
        print("  ERROR: no faces loaded. Check known_faces/ has images named like 'Arjun Mehta.jpg'")
        raise SystemExit(1)
    print(f"  {len(known)} persons: {', '.join(list(known.keys())[:6])}")

    print("Step 2 - extracting keyframes ...")
    frames = extract_keyframes(VIDEO_PATH, MAX_KEYFRAMES)
    print(f"  {len(frames)} frames extracted")

    print("Step 3 & 4 - detecting + scoring faces ...")
    all_detections = []
    prev_frame = None
    for frame_idx, frame in frames:
        detections = detect_and_match(frame, known, MATCH_THRESHOLD)
        for d in detections:
            d["frame_idx"]    = frame_idx
            d["brightness"]   = compute_face_brightness(d["face_crop"])
            d["eye_openness"] = compute_eye_openness(d["face_crop"])
            d["movement"]     = compute_movement(prev_frame, frame, d["bbox"])
        all_detections.extend(detections)
        prev_frame = frame

    print("Step 5 - aggregating per-person ...")
    persons = aggregate_persons(all_detections)

    t1 = round(time.time() - t0, 2)

    print("Step 6 - writing report.html ...")
    generate_report(persons, REPORT_HTML_OUT)

    print("Step 7 - writing integration_output.json ...")
    write_integration_json(persons, INTEGRATION_OUT, str(VIDEO_PATH), t1)

    print()
    print("=" * 50)
    print(f"  Finished in {t1}s")
    print(f"  Persons found: {len(persons)}")
    for p in persons:
        print(f"    {p['name']:30s}  energy {p['energy_score']:5.1f}  ({p['verdict']})")
    print(f"  report.html              -> {REPORT_HTML_OUT}")
    print(f"  integration_output.json  -> {INTEGRATION_OUT}")
    print("=" * 50)