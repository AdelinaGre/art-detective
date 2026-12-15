import base64
import json
from html import escape
import shutil
import subprocess
import tempfile
import time
from collections import Counter
import sys
from http.client import HTTPException
from urllib.request import urlopen
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@st.cache_resource
def load_pipeline():
    from src.inference.pipeline import ArtDetectivePipeline

    return ArtDetectivePipeline(root=ROOT), Lock()


@st.cache_data(ttl=86400, show_spinner=False)
def museum_record(object_id):
    url = f"https://collectionapi.metmuseum.org/public/collection/v1/objects/{int(object_id)}"
    with urlopen(url, timeout=4) as response:
        return json.load(response)


def show_artwork_details(panel, object_id):
    oid = int(object_id)
    try:
        record = museum_record(oid)
        if not isinstance(record, dict) or str(record.get("objectID")) != str(oid):
            raise ValueError("Invalid catalogue record")
    except (OSError, ValueError, HTTPException):
        record = {}

    def field(key):
        return escape(str(record.get(key) or "").strip())

    def joined(*keys):
        return " · ".join(field(k) for k in keys if field(k))

    artist = " ".join(field(k) for k in ("artistPrefix", "artistDisplayName", "artistSuffix") if field(k))
    lifespan = "–".join(field(k) for k in ("artistBeginDate", "artistEndDate") if field(k))
    tags = ", ".join(escape(str(t["term"])) for t in record.get("tags") or []
                     if isinstance(t, dict) and t.get("term"))
    details = [
        ("Artist", field("artistDisplayBio") or joined("artistNationality") or lifespan),
        ("Role", field("artistRole")),
        ("Date", field("objectDate")),
        ("Medium", field("medium")),
        ("Dimensions", field("dimensions")),
        ("Period", joined("period", "dynasty", "reign")),
        ("Culture", field("culture")),
        ("Place", joined("city", "region", "country")),
        ("Type", joined("objectName", "classification")),
        ("Subjects", tags),
        ("Department", field("department")),
        ("Gallery", field("GalleryNumber")),
        ("Acquisition", field("accessionYear")),
        ("Credit", field("creditLine")),
        ("Accession no.", field("accessionNumber")),
        ("Rights", field("rightsAndReproduction") or
         ("Public domain" if record.get("isPublicDomain") is True else "")),
    ]
    rows = "".join(f"<dt>{key}</dt><dd>{value}</dd>" for key, value in details if value)
    title = field("title") or f"Artwork #{oid}"
    panel.markdown(f"""
<section class="ad-label">
<small>THE MET &nbsp; / &nbsp; {oid}</small>
<h2>{title}</h2>
<div class="ad-artist">{artist or ("Artist not listed" if record else "Catalogue temporarily unavailable")}</div>
<dl>{rows}</dl>
<a href="https://www.metmuseum.org/art/collection/search/{oid}" target="_blank" rel="noopener noreferrer">Explore at The Met ↗</a>
</section>""", unsafe_allow_html=True)
    if record:
        with panel.expander(f"Full museum record · {oid}"):
            st.json(record, expanded=False)


def icon():
    return """<svg width="37" height="37" viewBox="0 0 40 40" fill="none" stroke="#21543c" stroke-width="1.6" stroke-linecap="round" aria-hidden="true">
<circle cx="20" cy="20" r="18"/><path d="M8 21a12 12 0 0 1 24 0v3M11 27c3-4-1-8 4-12s13-1 13 6l1 7M15 30c3-6-1-12 5-12 5 0 2 7 6 13M20 22l-1 10"/></svg>"""


def gallery_header():
    st.html("""<style>
.stApp, [data-testid="stHeader"]{background:#fbfaf7;color:#172222}
[data-testid="stMainBlockContainer"]{max-width:1340px;padding:3.4rem 5% 2rem}
[data-testid="stMain"]{--text-color:#172222;--primary-color:#21563d;--background-color:#fbfaf7;--secondary-background-color:#efeee9}
.ad-top,.ad-logo,.ad-links,.ad-foot,.ad-line,.ad-number,.ad-bar,.ad-facts,.ad-sample{display:flex;align-items:center}
.ad-top,.ad-foot,.ad-line,.ad-bar{justify-content:space-between}
.ad-top,.ad-foot{padding:14px 0 24px;border-bottom:1px solid #d6d3ca;gap:12px}
.ad-logo{font:normal 29px Georgia,serif;letter-spacing:-.7px;gap:10px}
.ad-links{gap:clamp(16px,4vw,54px);font-size:13px}
.ad-links a,.ad-foot a,.ad-candidates a{color:inherit!important;text-decoration:none!important}
.ad-links a:hover,.ad-foot a:hover{text-decoration:underline!important}
.ad-links small,.ad-line small,.ad-foot,.ad-facts small,.ad-figure small{color:#626762;font:11px/1.5 Arial,sans-serif}
.ad-question{border:1px solid;border-radius:50%;display:inline-grid;place-items:center;width:17px;height:17px}
.ad-hero{text-align:center;padding:clamp(16px,3vw,49px) 0 18px}
.ad-hero small,.ad-line,.ad-section,.ad-figure small,.ad-facts small{font:600 10.5px/1.6 Arial,sans-serif;letter-spacing:1.55px;text-transform:uppercase}
.ad-hero small{color:#566a61;letter-spacing:2.6px}
.ad-hero h1,.ad-figure h2,.ad-label h2{font:400 clamp(36px,4.35vw,70px)/1.07 "Baskerville","Times New Roman",serif;color:#111c19;
letter-spacing:-.038em;margin:14px 0 17px;padding:0!important}
.ad-hero i{color:#174a36;font-weight:400}
.ad-hero p,.ad-figure p{margin:0;color:#505a55;font:14px/1.65 Arial,sans-serif}
.ad-line{min-height:28px}.ad-line small{letter-spacing:0;text-transform:none;font-weight:400}
.ad-number{gap:10px}.ad-number span{border:1px solid #d4d1c9;border-radius:50%;width:21px;height:21px;display:grid;place-items:center;letter-spacing:0}
.st-key-methods [role="radiogroup"]{display:grid!important;grid-template-columns:repeat(3,1fr);gap:0!important;border-bottom:1px solid #cbcfc7}
.st-key-methods [role="radiogroup"] label{margin:0!important;justify-content:center;min-height:48px;cursor:pointer;padding:5px 0;border-bottom:2px solid transparent}
.st-key-methods label:has(input:checked){background:#dcece1;border-color:#1c5239}
.st-key-methods label:focus-within{outline:2px solid #42785e;outline-offset:-3px}
.st-key-methods label>div:first-child{position:absolute;opacity:0;width:1px}
.st-key-methods label p{font-size:13px!important;color:#16392b}
.ad-card{border:1px solid #d6d2c8;border-radius:6px;overflow:hidden;background:white}
.ad-bar{font-size:12px;gap:8px;padding:15px 19px}
.ad-bar b{color:#235e40;font-weight:500}.ad-dot{display:inline-block;background:#49bd69;border-radius:50%;width:7px;height:7px;margin-right:8px}
.ad-mat{background:#eeece7;text-align:center;padding:20px;line-height:0}
.ad-art{position:relative;display:inline-block;max-width:100%}
.ad-art img{display:block;max-height:clamp(225px,21vw,342px);max-width:100%;margin:auto}
.ad-focus{position:absolute;top:15%;left:42%;width:27%;height:31%;border:2px solid #8ccf78;background:#9fee7f18}
.ad-focus span{background:#8ccf78;position:absolute;bottom:100%;left:-2px;white-space:nowrap;font:9px/18px Arial;color:#153622;padding:0 6px}
.ad-figure{padding:18px 22px}.ad-figure small,.ad-facts small{display:block;letter-spacing:1px;font-size:9px}
.ad-figure>small:before{content:"";display:inline-block;width:17px;height:1px;background:#1a5339;vertical-align:middle;margin-right:8px}
.ad-figure h2{font-size:clamp(26px,2.4vw,38px);margin:7px 0 3px}
.ad-facts{margin-top:15px;border-top:1px solid #dad8d1;padding-top:13px;gap:12px;font-size:12px}
.ad-facts div{flex:1}.ad-facts small{margin-bottom:4px}
.ad-candidates{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px;margin:12px 0 22px}
.ad-candidates img{width:100%;aspect-ratio:1.43;object-fit:cover;border-radius:3px}
.ad-candidates a:first-child img{outline:2px solid #265d44;outline-offset:2px}
.ad-candidates b{display:block;font:600 12px/1.3 Georgia,serif;margin:6px 0;overflow-wrap:anywhere}
.ad-candidates small{font-size:11px;color:#466255}
.ad-foot{border-top:1px solid #d6d3ca;border-bottom:0;margin-top:45px;flex-wrap:wrap}
.ad-sample{gap:14px;font:14px Georgia,serif}.ad-sample img{width:52px;height:52px;object-fit:cover;border-radius:3px}
.ad-guide{font-size:14px}.ad-guide h2{font:26px Georgia,serif}.ad-guide li{margin-bottom:10px}
.ad-label{padding:18px;background:#f2efe7;color:#152e23}.ad-label h2{font-size:27px}
.ad-label dt{font-weight:600}.ad-label dd{margin-left:0}.ad-label a{color:#22583b}
[data-testid="stExpander"] details{border:0;border-bottom:1px solid #d6d3ca;border-radius:0}
[data-testid="stExpander"] summary p{font-size:13px}
[data-testid="stBaseButton-primary"]{background:#22563f;border:none;color:white}
@media(max-width:750px){.ad-links small{display:none}.ad-logo{font-size:22px}.ad-top{padding:0 0 15px}
.ad-hero h1{font-size:39px}.ad-hero small{font-size:9px;letter-spacing:1.5px}.ad-candidates{gap:6px}
.ad-candidates b{font-size:10px}.ad-bar{padding:12px;font-size:11px}.st-key-methods label p{font-size:11px!important}
.ad-mat{padding:14px}.ad-figure{padding:14px}}
</style>
<header class="ad-top"><div class="ad-logo">""" + icon() + """Art Detective.</div>
<nav class="ad-links"><small>ART MEETS ARTIFICIAL INTELLIGENCE</small>
<a href="https://www.metmuseum.org/art/collection" target="_blank" rel="noopener">Collection ↗</a>
<a href="#help" target="_self" class="ad-question" aria-label="Help">?</a></nav></header>
<div class="ad-hero"><small>ONE DETAIL CAN TELL A WHOLE STORY</small>
<h1>Every fragment, <i>a discovery.</i></h1>
<p>Find the painting behind a detail. Let curiosity guide you.</p></div>""")


def section(number, title, note=""):
    st.html(f'<div class="ad-line"><div class="ad-number"><span>{number}</span>{title}</div><small>{note}</small></div>')


def commons(name, width):
    import hashlib
    from urllib.parse import quote
    if name.startswith("Van_Gogh_"):
        width = 960
    h = hashlib.md5(name.encode()).hexdigest()
    filename = quote(name)
    return f"https://upload.wikimedia.org/wikipedia/commons/thumb/{h[0]}/{h[:2]}/{filename}/{width}px-{filename}"


EXAMPLES = [
    ("The Starry Night", "Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg", "98.6%"),
    ("The Great Wave", "Great_Wave_off_Kanagawa2.jpg", "42.3%"),
    ("The Kiss", "The_Kiss_-_Gustav_Klimt_-_Google_Cultural_Institute.jpg", "26.5%"),
    ("Girl with a Pearl Earring", "Meisje_met_de_parel.jpg", "18.7%"),
    ("Mona Lisa", "Mona_Lisa,_by_Leonardo_da_Vinci,_from_C2RMF_retouched.jpg", "12.4%"),
]


def result_card(image, title, artist, year, medium, score, example=False):
    marker = '<div class="ad-focus"><span>SAMPLE FRAGMENT</span></div>' if example else ""
    status = "A preview of your result" if example else "Painting identified"
    st.html(f"""<div class="ad-card"><div class="ad-bar"><span><span class="ad-dot"></span>{status}</span>
    <b>✓ &nbsp;{escape(score)}</b></div><div class="ad-mat"><div class="ad-art">
    <img src="{image}" alt="{escape(title)}">{marker}</div></div>
    <div class="ad-figure"><small>{"Illustrative example" if example else "The Met collection"}</small>
    <h2>{escape(title)}</h2><p>{escape(artist)}</p><div class="ad-facts">
    <div><small>Date</small>{escape(year)}</div><div><small>Medium</small>{escape(medium)}</div>
    </div></div></div>""")


def ranking(items, example=False):
    label = "Example ranking" if example else "Geometric ranking"
    cards = "".join(f'<a href="{href}" target="_blank" rel="noopener"><img src="{url}" alt="{escape(title)}">'
                    f'<b>{escape(title)}</b><small>{escape(score)}</small></a>' for title,url,score,href in items)
    st.html(f'<div class="ad-line">Top 5 candidates<small>{label}</small></div><div class="ad-candidates">{cards}</div>')


def example_result():
    result_card(commons(EXAMPLES[0][1],960), "The Starry Night", "Vincent van Gogh",
                "1889", "Oil on canvas", "98.6% example", True)
    ranking([(title, commons(file,250), score, "https://commons.wikimedia.org/wiki/File:"+file)
             for title,file,score in EXAMPLES], True)


PHOTO_STEPS = (
    ("ConvNeXt Tiny + FAISS", "A trained neural network describes the fragment. FAISS finds visually similar regions in the collection."),
    ("CLAHE + SIFT", "Local contrast adjustment helps SIFT find distinctive points in the detail and the original."),
    ("Lowe’s ratio test + RANSAC", "The ratio test filters ambiguous matches. RANSAC estimates a homography that maps the fragment onto the painting."),
)
METHODS = {
    "Upload photo": ("From a saved detail", "Choose a photograph or a crop. Include some texture, such as a brushstroke or the edge of a figure.", PHOTO_STEPS),
    "Use camera": ("From a single snapshot", "Keep the camera steady and avoid glare. The captured image follows the same steps as an uploaded photograph.", PHOTO_STEPS),
    "Record video": ("From a moving detail", "Move slowly across the canvas. Analysis starts after you stop recording. A green outline follows the detail in the finished film.", (
        ("Adaptive sampling + ConvNeXt Tiny", "The engine selects usable frames. A neural network describes them and FAISS retrieves similar painting regions."),
        ("SIFT768 + RANSAC", "Up to 768 descriptors from the frame are matched using Lowe’s ratio test. RANSAC estimates the fragment’s position. Uncertain matches trigger a second pass with all descriptors."),
        ("Temporal fusion + Lucas–Kanade", "Two consistent predictions confirm a match. Optical flow tracks the fragment between predictions. If no stable match appears, up to three original frames are checked separately using photo recognition."),
    )),
}


def method_guide(mode):
    title, tip, steps = METHODS[mode]
    items = "".join(f"<li><div><b>{escape(name)}</b><br>{escape(note)}</div></li>"
                    for name, note in steps)
    st.html(f"""<section id="methods" class="ad-guide">
    <div><small>HOW IT WORKS &nbsp; / &nbsp; {mode.upper()}</small>
    <h2>{title}</h2><p>{tip}</p></div><ol>{items}</ol></section>""")


RECORDER = r"""
export default function({parentElement, setTriggerValue}) {
    const root = parentElement.querySelector('.recorder');
    const find = name => root.querySelector(name);
    const start = find('.start'), stop = find('.stop'), cancel = find('.cancel');
    const preview = find('video'), label = find('output');
    let stream, recorder, timer, aborted = false, disposed = false;
    function release() {
        clearInterval(timer);
        if (stream) stream.getTracks().forEach(t => t.stop());
        stream = null;
        preview.srcObject = null;
        preview.hidden = stop.hidden = cancel.hidden = true;
        start.disabled = false;
    }
    function discard(message) {
        aborted = true;
        if (recorder) {
            recorder.onstop = null;
            if (recorder.state !== 'inactive') recorder.stop();
        }
        release();
        label.textContent = message;
    }
    function finish() {
        if (recorder && recorder.state === 'recording') {
            stop.disabled = true;
            clearInterval(timer);
            recorder.stop();
        }
    }
    stop.onclick = finish;
    cancel.onclick = () => discard('Recording discarded.');
    start.onclick = async () => {
        start.disabled = true;
        aborted = false;
        label.textContent = 'Allow camera access to start recording…';
        try {
            if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder)
                throw Error('Open the app directly in a modern browser over HTTPS or localhost.');
            stream = await navigator.mediaDevices.getUserMedia({
                video: {facingMode:{ideal:'environment'}, width:{ideal:1280},
                        height:{ideal:720}, frameRate:{ideal:30}}, audio:false
            });
            if (disposed || aborted) { release(); return; }
            preview.hidden = false;
            preview.srcObject = stream;
            await preview.play();
            if (disposed || aborted) return;
            const type = ['video/webm;codecs=vp8','video/mp4','video/webm']
                .find(t => MediaRecorder.isTypeSupported(t));
            const chunks = [];
            recorder = new MediaRecorder(stream, { ...(type ? {mimeType:type} : {}),
                                                   videoBitsPerSecond:1800000 });
            recorder.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
            recorder.onerror = () => discard('Recording failed. Please try again.');
            recorder.onstop = () => {
                const blob = new Blob(chunks, {type:recorder.mimeType});
                release();
                if (aborted || disposed) return;
                if (!blob.size || blob.size > 32*1024*1024) {
                    label.textContent = 'Invalid recording. Please record a shorter clip.';
                    return;
                }
                start.disabled = true;
                label.textContent = 'Sending video for analysis…';
                const reader = new FileReader();
                reader.onerror = () => discard('Cannot read the recording.');
                reader.onload = () => {
                    if (!disposed && !aborted) {
                        label.textContent = 'Recording sent.';
                        setTriggerValue('clip', reader.result.split(',')[1]);
                        start.disabled = false;
                    }
                };
                reader.readAsDataURL(blob);
            };
            recorder.start(1000);
            stop.hidden = cancel.hidden = stop.disabled = false;
            const began = performance.now();
            function tick() {
                const sec = Math.floor((performance.now()-began)/1000);
                label.textContent = '● Recording   ' + sec + ' / 60 s';
                if (sec >= 60) finish();
            }
            timer = setInterval(tick,250);
            tick();
        } catch(e) {
            discard(e.name === 'NotAllowedError' ? 'Camera blocked. Allow camera access in browser settings.' : e.message);
        }
    };
    const leave = () => discard('Recording cancelled.');
    window.addEventListener('pagehide',leave);
    return () => {
        disposed = true;
        window.removeEventListener('pagehide',leave);
        leave();
    };
}
"""


def convert_video(source, dest, filters):
    command = ['ffmpeg', '-nostdin', '-loglevel', 'error', '-y',
               '-protocol_whitelist', 'file,pipe', '-i', str(source),
               '-map', '0:v:0', '-an', '-t', '60', *filters,
               '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '19',
               '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(dest)]
    result = subprocess.run(command, capture_output=True, timeout=240)
    if result.returncode:
        raise ValueError('Video conversion failed. ' + result.stderr.decode(errors='replace')[-350:])


def recorded_step(engine, packet, final_frame, audit):
    """Keep the live engine's clock on video time while the worker runs."""
    out = dict(engine.process(packet))
    audit["quality_pass"] += int(bool(out.get("quality_accepted")))
    audit["sampling"][str(out.get("sampling_reason"))] += 1
    if out.get("scene_changed"):
        audit["last"] = -100.
        audit["attempts"] = 0
    sent = bool(out.get("inference_submitted"))
    # A recorded clip has no live latency deadline. Try early frames even
    # when the quality sampler keeps vetoing the entire scene.
    elapsed = packet.timestamp - audit["last"]
    interval = 1.0 if audit["attempts"] < 3 else 3.0
    if (not sent and engine.future is None and out.get("stable_id") is None
            and (elapsed >= interval or (final_frame and elapsed >= .5))):
        sent = bool(engine.submit(packet))
        if sent:
            audit["extra"] += 1
            out["inference_submitted"] = True
    events = [out.get("event")]
    if sent:
        audit["last"] = packet.timestamp
        audit["attempts"] += 1
        audit["sent"] += 1
    if engine.future is not None:
        # Do not let the next frame overtake inference. Normally process()
        # consumes it on the next frame, after checking for a scene change.
        result = engine.future.result()
        if isinstance(result, dict):
            audit["accepted"] += int(bool(result.get("accepted")))
        if final_frame:
            events.append(engine.poll(packet))
            state = engine.fusion.snapshot(packet.timestamp, accepted=engine.fusion.rejected_count == 0)
            for key in ("status", "stable_id", "stable_score", "temporal_top5"):
                if key in state:
                    out[key] = state[key]
            out["confidence"] = (engine.latest_result or {}).get("confidence")
            active = engine.tracker.active
            out.update(tracking_active=active,
                       tracking_id=engine.tracker.object_id if active else None,
                       polygon=engine.tracker.polygon.copy() if active else None)
    out["inference_busy"] = engine.future is not None
    out["_completed"] = 0
    for event in events:
        kind = event.get("event") if isinstance(event, dict) else event
        if kind in ("inference_error", "recognition_error"):
            raise RuntimeError(str(event))
        if kind in ("recognition_completed", "stale_result"):
            out["_completed"] += 1
            audit["done"] += 1
            audit["stale"] += int(kind == "stale_result")
    return out


def check_stills(raw, pipeline, progress):
    """Separate photo evidence. Never insert these IDs into the video track."""
    cap = cv2.VideoCapture(str(raw))
    samples = {}
    try:
        # Decode sequentially because MediaRecorder WebM may lack a seek index.
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not (1 <= fps <= 120):
            fps = 30
        for n in range(int(60 * fps)):
            ok, frame = cap.read()
            if not ok:
                break
            if n % max(1, round(fps / 3)):
                continue
            h, w = frame.shape[:2]
            small = cv2.resize(frame, (320, max(1, round(320*h/w))))
            score = cv2.Laplacian(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var()
            slot = int(n / fps)
            if slot not in samples or samples[slot][0] < score:
                ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 96])
                if ok:
                    samples[slot] = (score, data.tobytes())
    finally:
        cap.release()
    chosen = sorted(samples.values(), key=lambda item: -item[0])[:3]
    found = {}
    tried = 0
    for i, (_, photo) in enumerate(chosen, 1):
        progress.progress(.98, text=f"Checking original photo {i} of {len(chosen)}…")
        prediction = pipeline.predict(photo)
        tried += 1
        if prediction.get("accepted"):
            oid = int(prediction["best_candidate"]["objectID"])
            if oid in found:
                return prediction, tried, 2
            found[oid] = prediction
    if len(found) == 1:
        return next(iter(found.values())), tried, 1
    return None, tried, -1 if found else 0


def capture_localization(captures, regions, image, info, packet, output):
    """Keep all confirmed quadrilaterals in the original painting coordinates."""
    if not info.get("polygon_drawn") or info.get("shown") is None:
        return
    oid = int(info["shown"])
    if not output.get("tracking_active") or str(output.get("tracking_id")) != str(oid):
        return
    points = np.asarray(output["polygon"], dtype=float).reshape(4, 2)
    if not np.isfinite(points).all():
        return
    regions.setdefault(oid, []).append(points.copy())
    if oid in captures:
        return
    ok, png = cv2.imencode(".png", image)
    if ok:
        captures[oid] = (png.tobytes(), packet.frame_id, packet.timestamp)


def coverage_images(original, regions):
    """Union of visible areas, including disconnected parts and interior gaps."""
    from io import BytesIO
    from PIL import Image, ImageChops, ImageDraw, ImageFilter

    def png(image):
        stream = BytesIO()
        image.save(stream, format="PNG")
        return stream.getvalue()

    painting = Image.fromarray(original[:, :, ::-1].copy())
    mask = Image.new("L", painting.size, 0)
    draw = ImageDraw.Draw(mask)
    for polygon in regions:
        draw.polygon([tuple(pt) for pt in np.rint(polygon).astype(int).tolist()], fill=255)
    bounds = mask.getbbox()
    if not bounds:
        return None
    fragment = painting.crop(bounds)
    fragment.putalpha(mask.crop(bounds))
    fraction = mask.histogram()[255] / (painting.width * painting.height)
    green = Image.new("RGB", painting.size, "#39e579")
    marked = Image.composite(Image.blend(painting, green, .21), painting, mask)
    radius = min(7, max(2, max(painting.size) // 500))
    padded = Image.new("L", (mask.width+2*radius, mask.height+2*radius))
    padded.paste(mask, (radius, radius))
    inside = padded.filter(ImageFilter.MinFilter(2*radius+1)).crop(
        (radius, radius, mask.width+radius, mask.height+radius))
    marked.paste(green, mask=ImageChops.subtract(mask, inside))
    return png(marked), png(fragment), fraction, len(regions)


def analyze_recording(encoded):
    from src.video.frame_source import VideoFrameSource
    from src.video.optimized_engine import OptimizedEngineConfig, OptimizedRealTimeEngine
    from src.video.sift768_adapter import make_video_adapter
    from src.video.visualization_12b import Renderer, VisualizationConfig

    class RecordedEngine(OptimizedRealTimeEngine):
        # Waiting for the worker must not cause a retry on every decoded frame.
        def submit(self, packet):
            generation = self.scene_generation
            previous = getattr(self, "_last_request", None)
            if previous and previous[0] == generation and packet.timestamp - previous[1] < .5:
                return False
            submitted = super().submit(packet)
            if submitted:
                self._last_request = (generation, packet.timestamp)
            return submitted

    if len(encoded) > 45_000_000:
        raise ValueError('Please record a shorter clip.')
    config_path = ROOT / 'artifacts/video_v1/evaluation/final_10_12B/sparse_max3_sift768.json'
    if config_path.exists():
        settings = json.loads(config_path.read_text(encoding='utf8'))['engine']
    else:
        settings = json.loads((ROOT / 'artifacts/video_v1/optimization/best_engine_config.json')
                              .read_text(encoding='utf8'))['config']
    cfg = OptimizedEngineConfig(**settings)
    with tempfile.TemporaryDirectory(prefix='art_video_') as folder:
        raw, source, canvas, final = [Path(folder) / name for name in
                                      ('camera.bin', 'source.mp4', 'canvas.mp4', 'result.mp4')]
        raw.write_bytes(base64.b64decode(encoded, validate=True))
        # Normalize variable browser timestamps and phone rotation before optical flow.
        convert_video(raw, source, ['-vf', "fps=15,scale=640:640:force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1"])
        cap = cv2.VideoCapture(str(source))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if count < 1:
            raise ValueError('No video frames. Please record again.')
        pipeline, lock = load_pipeline()
        progress = st.progress(0, text='Preparing recognition…')
        matches = Counter()
        regions = {}
        audit = dict(captures={}, sent=0, done=0, accepted=0, stale=0, extra=0, quality_pass=0,
                     last=-100., attempts=0, sampling=Counter(), stills=0, confirmations=0)
        still = None
        polygons = frames = 0
        viz = VisualizationConfig(width=1280, height=720, count=5, technical=True)
        writer = cv2.VideoWriter(str(canvas), cv2.VideoWriter_fourcc(*'mp4v'), 15, (1280, 720))
        try:
            if not writer.isOpened():
                raise RuntimeError('OpenCV could not start the MP4 encoder.')
            with lock:
                cv2.setNumThreads(2)
                adapter = make_video_adapter(pipeline)
                render = Renderer(pipeline, viz)
                with RecordedEngine(adapter, config=cfg) as engine, VideoFrameSource(source, max_side=640) as src:
                    began = time.perf_counter()
                    for packet in src:
                        output = recorded_step(engine, packet, frames+1==count, audit)
                        if adapter.records:
                            output['_lat'] = adapter.records[-1].get('adapter_ms')
                        speed = (frames+1) / max(time.perf_counter()-began, .001)
                        image, info = render.draw(packet, output, speed)
                        capture_localization(audit["captures"], regions, image, info, packet, output)
                        writer.write(image)
                        frames += 1
                        if info['shown'] is not None:
                            matches[int(info['shown'])] += 1
                        polygons += int(info['polygon_drawn'])
                        if frames % 5 == 0:
                            progress.progress(min(.98, frames/count), text=f'Analyzing frame {frames} of {count}')
                if not matches:
                    still, audit["stills"], audit["confirmations"] = check_stills(raw, pipeline, progress)
                audit["coverage"] = {}
                for oid, areas in regions.items():
                    progress.progress(.99, text="Combining tracked areas…")
                    combined = coverage_images(pipeline.painting(str(oid)), areas)
                    if combined:
                        audit["coverage"][oid] = combined
        finally:
            writer.release()
            progress.empty()
        if frames != count:
            raise ValueError(f'Only {frames} of {count} frames could be decoded.')
        convert_video(canvas, final, [])
        return final.read_bytes(), matches, polygons, frames, audit, still


def video_panel():
    if not hasattr(getattr(st.components, 'v2', None), 'component') or not shutil.which('ffmpeg'):
        st.info('Video mode requires Streamlit with Components v2 and FFmpeg on the server.')
        return
    widget = st.components.v2.component(
        'art_video_recorder', js=RECORDER,
        html="""<div class="recorder">
        <button class="start">Start recording</button>
        <button class="stop" hidden>Stop &amp; Analyze</button>
        <button class="cancel" hidden>Cancel</button>
        <output aria-live="polite"></output>
        <video hidden muted autoplay playsinline></video></div>""",
        css="""button{font:inherit;font-weight:600;background:#182e28;color:white;
        border:0;border-radius:1px;letter-spacing:.05em;padding:14px 24px;cursor:pointer;margin:4px 6px 4px 0}
        button:disabled{opacity:.5;cursor:default}.stop{background:#ae3535}
        .cancel{background:#41505b}output{font:inherit}video{width:100%;max-height:58vh;
        background:#101819;border-radius:12px;margin-top:12px}""")
    st.caption('Record a painting for 10–15 seconds. No audio. Stop to send the clip for analysis. '
               'Recording stops automatically at 60 seconds.')
    event = widget(key='painting_video', on_clip_change=lambda: None)
    if event.clip:
        st.session_state.pop('art_result', None)
        try:
            with st.spinner('Identifying the artwork and rendering the video…'):
                st.session_state.art_result = analyze_recording(event.clip)
        except Exception as exc:
            st.error(f'Video analysis failed. {exc}')


def video_result():
    if 'art_result' in st.session_state:
        movie, matches, polygons, frames, *extra = st.session_state.art_result
        audit, still = extra or (None, None)
        st.subheader('Detection result')
        st.video(movie, format='video/mp4')
        captures = (audit or {}).get("captures", {})
        coverage = (audit or {}).get("coverage", {})
        if coverage:
            st.subheader("Your path across the painting")
            st.caption("Green marks every area located during confirmed tracking. Overlapping areas count once. Untracked frames are excluded.")
            for oid, (marked, fragment, fraction, tracked) in coverage.items():
                st.image(marked, caption=f"The Met #{oid} · {fraction:.1%} of the painting · {tracked} tracked frames",
                         use_container_width=True)
                st.download_button("Download highlighted painting", marked,
                                   f"art_detective_{oid}_coverage.png", "image/png",
                                   key=f"coverage_{oid}", on_click="ignore")
                with st.expander(f"View the combined fragment · #{oid}"):
                    st.image(fragment, caption="Detail extracted from the original artwork")
                    st.download_button("Download fragment (PNG)", fragment,
                                       f"art_detective_{oid}_fragment.png", "image/png",
                                       key=f"fragment_{oid}", on_click="ignore")
        if captures:
            with st.expander("First tracked frame"):
                for oid, (png, frame_id, timestamp) in captures.items():
                    st.image(png, caption=f"The Met #{oid} · Frame {frame_id} · {timestamp:.2f} s",
                             use_container_width=True)
                    st.download_button("Download frame (PNG)", png,
                                       f"art_detective_{oid}_frame_{frame_id}.png", "image/png",
                                       key=f"download_frame_{oid}", on_click="ignore")
        elif matches:
            st.caption("The painting was identified, but no tracked frame with a green outline was available.")
        if matches:
            st.caption(f'Stable identification on {sum(matches.values())}/{frames} frames · '
                       f'Green outline on {polygons}/{frames} frames')
        elif still:
            st.info('No stable video track. Two original frames matched the same painting.'
                    if audit['confirmations']==2 else
                    'Provisional identification from one original frame. No stable video track.')
        elif audit and audit['confirmations']==-1:
            st.warning('Different frames matched different paintings. No consistent identification.')
        elif audit and not audit['done']:
            st.warning('The video engine returned no usable result. The separate photo check found no match.')
        else:
            st.warning('The recording did not produce a confirmed match in the indexed collection.')
        if audit:
            with st.expander("Recognition diagnostics", expanded=not bool(matches)):
                st.write(f"Quality filter passed {audit['quality_pass']} of {frames} frames.")
                st.write(f"Sent {audit['sent']} · Completed {audit['done']} · Accepted by adapter {audit['accepted']}")
                st.write(f"Extra requests {audit['extra']} · Stale results {audit['stale']} · Photo checks {audit['stills']}")
                st.json(dict(audit['sampling']))
        st.download_button('Download detection video', movie, 'art_detective.mp4', 'video/mp4')
        if still:
            st.subheader("Photo evidence from your recording")
            st.image(still["input_image"], channels="BGR", caption="Frame used for photo recognition")
            photo_result(still)
        if matches:
            st.subheader("Artworks in your recording")
            pipeline, lock = load_pipeline()
            for oid, count in matches.most_common():
                image_panel, label_panel = st.columns([2, 3])
                with lock:
                    artwork = pipeline.painting(str(oid)).copy()
                image_panel.image(artwork, channels="BGR",
                                  caption=f"The Met #{oid} · {count} stable frames")
                show_artwork_details(label_panel, oid)
        if st.button('Clear video'):
            del st.session_state.art_result
            st.rerun()


def photo_upload():
    widget = st.components.v2.component("detail_uploader", html="""
<div class="upload">
<div class="drop">
<div class="symbol"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" width="25">
<path d="M14 3H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-8M3 17l5-5 3 3 5-5 5 5M19 1v6m-3-3h6"/><circle cx="8" cy="8" r="1.5"/></svg></div>
<img hidden alt="Your selected fragment">
<strong>A new discovery starts here</strong>
<output aria-live="polite">Drop a photo here or choose one from your device</output>
<input type="file" accept="image/jpeg,image/png,image/webp" hidden>
<button class="choose">↥ &nbsp; Choose photo</button><small>JPG, PNG or WebP · up to 25 MB</small></div>
<label><input type="checkbox"> I agree to send this photo to Art Detective for analysis.</label>
<button class="submit" disabled>⌖ &nbsp; Identify painting <span>→</span></button></div>""",
        css="""
.upload{font:14px Arial,sans-serif;color:#14251e}
.drop{background:#fff;text-align:center;padding:35px 12px;border:1px dashed #c9c7bc;border-radius:6px}
.drop.over{background:#e8f4ec;border-color:#1d603f}
.symbol{margin:0 auto 17px;border-radius:50%;background:#f1f0eb;color:#306246;width:58px;height:58px;display:grid;place-items:center}
[hidden]{display:none!important}strong{font-weight:500;display:block;font-size:16px}
output,small{display:block;color:#656b67;font-size:12px;line-height:1.55;overflow-wrap:anywhere;margin-top:8px}
small{font-size:11px;margin-top:16px}
img{max-width:95%;max-height:160px;margin-bottom:12px}
button{color:#172720;font:500 14px Arial;border:1px solid #d5dad6;background:white;padding:11px 20px;cursor:pointer;border-radius:6px}
.choose{margin-top:20px;box-shadow:0 2px 4px #17272014}
.choose:hover{background:#f1f5f2}
label{display:flex;align-items:center;gap:8px;margin:17px 0;font-size:12px;color:#4b5750;cursor:pointer}
input{accent-color:#22563f;margin:0}
.submit{color:white;background:#22563f;width:100%;text-align:left;border:0;padding:13px 15px}
.submit span{float:right;font-size:19px;line-height:14px}
.submit:disabled{background:#8da497;cursor:default}
""", js=r"""
export default function({parentElement,setTriggerValue}){
 const q=s=>parentElement.querySelector(s),file=q('[type=file]'),ok=q('[type=checkbox]'),
 send=q('.submit'),drop=q('.drop'),note=q('output'),image=q('img');
 let selected,url,closed=false;
 function update(){send.disabled=!(selected&&ok.checked)}
 function choose(f){
   selected=null;
   if(url)URL.revokeObjectURL(url);
   image.hidden=true;q('.symbol').hidden=false;
   if(!f||!['image/jpeg','image/png','image/webp'].includes(f.type)||f.size>25*1024*1024||!f.size){
     note.textContent='Choose a JPG, PNG or WebP file up to 25 MB.';
   }else{
     selected=f;url=URL.createObjectURL(f);image.src=url;image.hidden=false;
     q('.symbol').hidden=true;note.textContent=f.name;
   }
   update();
 }
 q('.choose').onclick=()=>file.click();
 file.onchange=()=>choose(file.files[0]);
 drop.ondragover=e=>{e.preventDefault();drop.classList.add('over')};
 drop.ondragleave=()=>drop.classList.remove('over');
 drop.ondrop=e=>{e.preventDefault();drop.classList.remove('over');choose(e.dataTransfer.files[0])};
 ok.onchange=update;
 send.onclick=()=>{
   const current=selected;
   if(!current||!ok.checked)return;
   send.disabled=true;const r=new FileReader();
   r.onload=()=>{if(!closed&&current===selected&&ok.checked){setTriggerValue('photo',r.result.split(',')[1]);ok.checked=false;}update()};
   r.onerror=()=>{note.textContent='Could not read the file.';update()};
   r.readAsDataURL(current);
 };
 return ()=>{closed=true;if(url)URL.revokeObjectURL(url)};
}
""")
    event = widget(key="detail_upload", on_photo_change=lambda: None)
    if event.photo:
        if len(event.photo)>35_000_000:
            raise ValueError("Photo exceeds 25 MB.")
        return base64.b64decode(event.photo, validate=True)


def jpeg(image, limit=900):
    h,w=image.shape[:2]
    if max(h,w)>limit:
        image=cv2.resize(image,(max(1,round(w*limit/max(h,w))), max(1,round(h*limit/max(h,w)))),interpolation=cv2.INTER_AREA)
    ok, buf=cv2.imencode(".jpg",image)
    if not ok:
        raise ValueError("Could not display the painting.")
    return "data:image/jpeg;base64,"+base64.b64encode(buf).decode("ascii")


def catalogue(oid):
    try:
        record=museum_record(oid)
        if isinstance(record,dict) and str(record.get("objectID"))==str(oid):
            return record
    except (OSError,ValueError,HTTPException):
        pass
    return {}


def photo_result(result):
    if not result["accepted"]:
        st.warning("No reliable match in the indexed collection. Try a wider detail in even light.")
        st.image(result["input_image"],channels="BGR",caption="Your fragment")
        return
    pipeline,lock=load_pipeline()
    best=result["best_candidate"]
    oid=int(best["objectID"])
    with lock:
        original=pipeline.painting(str(oid)).copy()
    located=best.get("valid") and result.get("polygon") is not None
    if located:
        points=np.rint(result["polygon"]).astype(np.int32)
        cv2.polylines(original,[points],True,(60,225,96),max(3,max(original.shape[:2])//180))
    record=catalogue(oid)
    result_card(jpeg(original),record.get("title") or f"The Met #{oid}",
                record.get("artistDisplayName") or "Artist not listed",
                record.get("objectDate") or "—", record.get("medium") or "—",
                f"Confidence score {result['confidence']:.3f}")
    if not located:
        st.caption("The fragment could not be located precisely.")
    items=[]
    for candidate in result["top5"]:
        item=int(candidate["objectID"])
        with lock:
            thumb=jpeg(pipeline.painting(str(item)),250)
        items.append((catalogue(item).get("title") or f"Met #{item}",thumb,
                      f"Score {candidate['confidence']:.3f}",f"https://www.metmuseum.org/art/collection/search/{item}"))
    ranking(items)
    with st.expander("Artwork and artist details"):
        show_artwork_details(st,oid)
    candidates=result["top5"]
    with st.expander("How was this photo processed?"):
        fragment = result["input_image"]
        height, width = fragment.shape[:2]
        size = pipeline.cfg.image_size
        st.markdown(f"**Input image** · {width} × {height} px · no pixel mask")
        cnn, sift_gray, sift_contrast = st.columns(3)
        rgb_preview = cv2.resize(fragment, (size, size), interpolation=cv2.INTER_AREA)
        cnn.image(rgb_preview, channels="BGR", caption=f"CNN · color image, {size} × {size} px")
        cnn.caption("RGB channels are scaled to [0, 1] and normalized by channel mean and standard deviation.")
        gray = cv2.cvtColor(fragment, cv2.COLOR_BGR2GRAY)
        with lock:
            enhanced = pipeline.clahe.apply(gray)
        sift_gray.image(gray, caption="SIFT · grayscale")
        sift_contrast.image(enhanced, caption="SIFT · local contrast after CLAHE")
        st.caption("SIFT · with fewer than 25 keypoints, detection runs again at 2× scale.")
        st.markdown("**Gallery tile search**")
        st.write(f"The CNN encodes the photo as a vector of {pipeline.index.d} values. "
                 f"FAISS searches {pipeline.index.ntotal:,} indexed gallery tiles "
                 "(painting crops), keeping the closest tile for each candidate painting.")
        st.caption(f"Paintings evaluated: {len(result['ranking'])}")
        if best:
            st.text(f"Top candidate’s tile: {best['tile_id']}")
            st.caption(f"RANSAC · {best['inliers']} of {best['matches']} matches "
                       "support the same geometric transformation.")


def main():
    st.set_page_config(page_title="Art Detective",layout="wide")
    gallery_header()
    left,right=st.columns([.47,.53],gap="medium")
    with left:
        section("01","Your fragment")
        icons={"Upload photo":":material/upload: Upload Photo","Use camera":":material/photo_camera: Use Camera",
               "Record video":":material/videocam: Record Video"}
        mode=st.radio("Recognition method",list(METHODS),horizontal=True,key="methods",
                      label_visibility="collapsed",format_func=icons.get)
        if st.session_state.get("last_method")!=mode:
            st.session_state.pop("photo_result",None)
            st.session_state.last_method=mode
        video=mode=="Record video"
        if video:
            video_panel()
        else:
            try:
                payload=None
                if mode=="Upload photo":
                    payload=photo_upload()
                else:
                    snap=st.camera_input("Photograph a detail in even light")
                    consent=st.checkbox("I agree to have this snapshot analyzed.")
                    if st.button("Identify painting →",type="primary",disabled=not (snap and consent),use_container_width=True):
                        payload=snap.getvalue()
                if payload:
                    st.session_state.pop("photo_result",None)
                    with st.spinner("Searching the collection…"):
                        pipeline,lock=load_pipeline()
                        with lock:
                            st.session_state.photo_result=pipeline.predict(payload)
            except Exception as exc:
                st.error(f"Identification failed. {exc}")
        st.html('<div id="help" style="scroll-margin-top:70px"></div>')
        with st.expander("What happens behind the image?"):
            method_guide(mode)
            st.caption("The gallery contains 667 paintings from The Met. A match identifies a catalogue image and cannot establish authenticity.")
        if not video:
            st.html(f'<div class="ad-sample"><img src="{commons(EXAMPLES[0][1],250)}" alt=""><div>No photo at hand?<br><small>Try a detail from the indexed collection.</small></div></div>')
            if st.button("Try a sample fragment ↗",key="sample"):
                st.session_state.pop("photo_result",None)
                try:
                    with st.spinner("Matching the sample…"):
                        pipeline,lock=load_pipeline()
                        with lock:
                            image=pipeline.painting("437652")
                            h,w=image.shape[:2]
                            crop=image[h//4:3*h//4,w//4:3*w//4]
                            ok,buf=cv2.imencode(".jpg",crop)
                            if not ok:
                                raise ValueError("Could not read the sample.")
                            st.session_state.photo_result=pipeline.predict(buf.tobytes())
                except Exception as exc:
                    st.error(f"Sample unavailable. {exc}")
            if "photo_result" in st.session_state:
                if st.button("Clear result"):
                    del st.session_state.photo_result
                    st.rerun()
    with right:
        ready=("art_result" if video else "photo_result") in st.session_state
        section("02","Your discovery","" if ready else "Illustrative example")
        if not ready:
            example_result()
        elif video:
            video_result()
        else:
            photo_result(st.session_state.photo_result)
    st.html('<footer class="ad-foot"><span>◎ &nbsp; Art Detective. &nbsp; / &nbsp; A closer look at art.</span>'
            '<span>667 indexed paintings &nbsp; · &nbsp; <a href="https://commons.wikimedia.org/" target="_blank" rel="noopener">Example images from Wikimedia Commons ↗</a></span></footer>')


if __name__=="__main__":
    main()
