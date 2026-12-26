"""One execution path for images, video files and live camera input."""
from collections import Counter, deque
from pathlib import Path
from time import perf_counter
import json

import cv2 as cv
import numpy as np

from .B1 import DEFAULT_ARABIC_TEMPLATES, DEFAULT_ARABIC_WORDS, load_b1_resources, run_b1
from .T1 import VideoSource, fit_preview, motion_quality, preprocess, save_snapshot
from .T2 import detect_grid
from .T3 import DEFAULT_TEMPLATES, count_holes, format_word_results, load_templates, load_words, prepare_template_bank, run_t3
from .T4 import GridTracker
from .T5 import ArabicWordFont, LiveOcclusion, T5Renderer, fit_preview_size, window_is_open

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_resources(language, words_path=None):
    if language == "ar":
        return load_b1_resources(words_path or PROJECT_ROOT / DEFAULT_ARABIC_WORDS,
                                 PROJECT_ROOT / DEFAULT_ARABIC_TEMPLATES)
    if language != "en":
        raise ValueError(f"Unsupported puzzle language: {language}")
    templates, holes = load_templates(PROJECT_ROOT / DEFAULT_TEMPLATES)
    for letter, variants in templates.items():
        for path in sorted((PROJECT_ROOT / "artifacts/t3/templates" / letter).glob("*.png")):
            image = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_GRAYSCALE)
            if image is not None and image.shape == (32, 32):
                variants[path.stem] = image
                holes[letter][path.stem] = count_holes(image)
    words = load_words(words_path or PROJECT_ROOT / "Examples/English/words_1.txt")
    if any(not word.isascii() or not word.isalpha() for word in words):
        raise ValueError("English word lists must contain letters A-Z only.")
    return dict(language="en", templates=templates, template_holes=holes,
                bank=prepare_template_bank(templates, holes), words=words)


def resources_for(language, words_path=None):
    if language != "auto":
        return {language: load_resources(language, words_path)}
    if words_path:
        words = load_words(words_path)
        languages = {"en" if word.isascii() else "ar" for word in words}
        if len(languages) != 1:
            raise ValueError("Use a single-language word list, or omit --words for automatic sample lists.")
        language = languages.pop()
        return {language: load_resources(language, words_path)}
    return {lang: load_resources(lang) for lang in ("en", "ar")}


def read_grid(warp, grid, resources, language=None, angle=None, search_mode="straight"):
    results = []
    for lang, resource in resources.items():
        if language is not None and lang != language:
            continue
        if lang == "ar":
            result = run_b1(warp, grid, resource, angle=angle, search_mode=search_mode)
        else:
            result = run_t3(warp, grid, resource["words"], resource["templates"],
                            resource["template_holes"], bank=resource["bank"], angle=angle, search_mode=search_mode)
        result["language"] = lang
        results.append(result)
    def rank(result):
        exact = sum(any(m["mismatches"] == 0 for m in word["matches"]) for word in result["word_results"].values())
        found = sum(bool(word["matches"]) for word in result["word_results"].values())
        scores = [score or 0 for row in result["score_grid"] for score in row]
        return exact, found, float(np.mean(scores))
    return max(results, key=rank) if results else None


def process_pipeline(frame, previous_motion_gray=None, *, t3_resources=None, search_mode="straight"):
    start = perf_counter()
    small = fit_preview(frame, 1280, 1280)
    motion_gray, motion, sharpness, motion_blur = motion_quality(small, previous_motion_gray)
    gray, normalized, binary = preprocess(small, motion_blur)
    ready = perf_counter()
    grid = detect_grid(frame, small, binary)
    detected = perf_counter()
    recognition = None
    if grid is not None and t3_resources is not None:
        resources = (t3_resources if "language" not in t3_resources else
                     {t3_resources["language"]: t3_resources})
        # Also accept the original T3 resource dictionary used by notebooks.
        if "templates" in resources:
            resources = {"en": {**resources, "bank": prepare_template_bank(resources["templates"], resources["template_holes"])}}
        recognition = read_grid(grid["dst"], grid, resources, search_mode=search_mode)
    finished = perf_counter()
    return dict(t1=dict(image=frame, small=small, gray=gray, normalized=normalized,
                        binary=binary, motion_gray=motion_gray, motion=motion,
                        sharpness=sharpness, motion_blur=motion_blur), t2=grid, t3=recognition,
                timings_ms=dict(T1=(ready-start)*1000, T2=(detected-ready)*1000,
                                T3=(finished-detected)*1000, Total=(finished-start)*1000))


def select_paths(entries, cycle=0, all_paths=False):
    """Select one occurrence per free-path word unless all paths are requested."""
    if all_paths:
        return entries
    grouped = {}
    for entry in entries:
        grouped.setdefault(entry["word"], []).append(entry)
    selected = []
    for items in grouped.values():
        if any(item["found"] and item.get("direction") is None for item in items):
            selected.append(items[cycle % len(items)])
        else:
            selected.extend(items)
    return selected


def run(source=0, *, language="auto", words_path=None, mirror=False, debug=False,
        headless=False, output=None, metrics=None, search_mode="straight"):
    """Use the same detector, recognizers and renderer for every input type."""
    cv.setNumThreads(2)
    resources = resources_for(language, words_path)
    if search_mode not in ("straight", "free_path"):
        raise ValueError("Invalid search mode.")
    font = ArabicWordFont() if "ar" in resources else None
    occlusion = LiveOcclusion()
    view = T5Renderer(mask_fn=occlusion, word_font=font)
    tracker = GridTracker(
        lambda warp, grid, lang, angle: read_grid(warp, grid, resources, lang, angle, search_mode),
        {lang: value["words"] for lang, value in resources.items()},
        search_mode=search_mode
    )
    media = VideoSource(source)
    window = "AR Word Search"
    if not headless:
        cv.namedWindow(window, cv.WINDOW_NORMAL | cv.WINDOW_KEEPRATIO)
        print("F straight/free path | N next file (straight) / next path (B2) | A all/one path (B2)")
        print("] next file | P previous file | B binary | D debug | M mirror | R reset | Space pause | S snapshot | Q/Esc quit")
    writer = None
    reports = []
    timings, state_counts, found_counts, language_counts = [], Counter(), Counter(), Counter()
    errors = []
    recent = deque(maxlen=30)
    frame = rendered = binary = None
    paused = show_binary = False
    at_end = False
    path_cycle = 0
    all_paths = False
    last_session = tracker.session
    last_reference = None
    image_result = None
    last_size = None
    def reset():
        nonlocal last_reference, last_session, path_cycle
        path_cycle = 0
        tracker.reset()
        view.reset()
        occlusion.reset()
        last_reference, last_session = None, tracker.session
        recent.clear()
    def destination():
        path = Path(output)
        if len(media.files) > 1:
            return path / (Path(media.name).stem + (".png" if media.is_image else ".mp4"))
        return path
    def finish():
        nonlocal writer
        if writer is not None:
            writer.release()
            writer = None
        if timings:
            report = dict(source=media.name, frames=len(timings), median_fps=1000/float(np.median(timings)),
                          states=dict(state_counts), found_counts=dict(found_counts), languages=dict(language_counts),
                          p95_ms=float(np.percentile(timings, 95)),
                          median_tracking_error_px=float(np.median(errors)) if errors else None,
                          full_detections=tracker.full_detections, recognitions=tracker.read_count,
                          paper_changes=tracker.paper_changes)
            if media.is_image and image_result:
                report.update(image_result)
            reports.append(report)
            print(json.dumps({key: value for key, value in report.items() if key not in ("word_results", "character_grid")}, ensure_ascii=False), flush=True)
        timings.clear(); state_counts.clear(); found_counts.clear(); language_counts.clear(); errors.clear()
    try:
        while True:
            if not paused:
                ok, next_frame = media.read()
                if not ok:
                    if frame is None:
                        raise RuntimeError(f"Cannot read {media.name}")
                    if headless:
                        finish()
                        if media.index+1 < len(media.files):
                            media.move(1); reset(); frame = None
                            continue
                        break
                    paused = True
                    at_end = True
                else:
                    at_end = False
                    start = perf_counter()
                    frame = cv.flip(next_frame, 1) if mirror else next_frame
                    if media.is_image:
                        result = process_pipeline(frame, t3_resources=resources, search_mode=search_mode)
                        grid, recognition = result["t2"], result["t3"]
                        binary = result["t1"]["binary"]
                        words = recognition["word_results"] if recognition else {}
                        state = ("PARTIAL" if grid.get("partial") else "IMAGE") if grid is not None else "SEARCH"
                        phase = result["timings_ms"]
                        image_result = dict(language=recognition["language"] if recognition else None,
                                            dimensions=[grid["rows"], grid["cols"]] if grid else None,
                                            found=sum(bool(x["matches"]) for x in words.values()),
                                            rotation=recognition["rotation"]["correction_angle"] if recognition else None,
                                            character_grid=recognition["character_grid"] if recognition else None,
                                            word_results=words)
                    else:
                        grid, words = tracker.step(frame)
                        binary = tracker.binary
                        state, phase = tracker.state, tracker.timings
                        if tracker.session != last_session:
                            view.reset(); occlusion.reset()
                            last_session, last_reference = tracker.session, None
                            path_cycle = 0
                        if tracker.reference_warp is not last_reference:
                            last_reference = tracker.reference_warp
                            occlusion.reference = last_reference
                    all_entries = format_word_results(words)
                    entries = (select_paths(all_entries, path_cycle, all_paths)
                               if search_mode == "free_path" else all_entries)
                    fps = 1000/float(np.median(recent)) if recent else None
                    detail = "  ".join(f"{name} {value:.0f}ms" for name, value in phase.items())
                    # Render at display resolution; the recognition warp came from the full frame.
                    preview = fit_preview(frame, 1280, 1280)
                    scale = np.diag([preview.shape[1]/frame.shape[1], preview.shape[0]/frame.shape[0], 1.])
                    pose = scale @ grid["M_inv"] if grid is not None else None
                    rendered = view.render(preview, grid, entries, M_inv=pose, state=state,
                                           valid=grid is not None, fps=fps, debug=debug, timings=detail, search_mode=search_mode)
                    if grid is None:
                        message = "No grid detected"
                        h, w = rendered.shape[:2]
                        font = cv.FONT_HERSHEY_SIMPLEX
                        scale = min(1.4, w / 350)
                        thickness = 2

                        (text_w, text_h), baseline = cv.getTextSize(
                            message, font, scale, thickness
                        )
                        x = (w - text_w) // 2
                        y = max(text_h + 16, round(0.13 * h))

                        cv.rectangle(
                            rendered,
                            (x - 12, y - text_h - 8),
                            (x + text_w + 12, y + baseline + 8),
                            (25, 25, 25), -1
                        )
                        cv.putText(
                            rendered, message, (x, y), font, scale,
                            (255, 255, 255), thickness, cv.LINE_AA
                        )
                    elapsed = (perf_counter()-start)*1000
                    recent.append(elapsed); timings.append(elapsed)
                    state_counts[state] += 1
                    if media.is_image and recognition:
                        language_counts[recognition["language"]] += 1
                    elif not media.is_image and tracker.language and grid is not None:
                        language_counts[tracker.language] += 1
                        errors.append(tracker.error)
                    found_counts[sum(bool(x["matches"]) for x in words.values())] += 1
                    if output:
                        path = destination(); path.parent.mkdir(parents=True, exist_ok=True)
                        if media.is_image:
                            ok, encoded = cv.imencode(path.suffix or ".png", rendered)
                            if not ok:
                                raise RuntimeError(f"Cannot encode {path}")
                            encoded.tofile(str(path))
                        else:
                            if writer is None:
                                writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"mp4v"), media.fps,
                                                        (rendered.shape[1], rendered.shape[0]))
                                if not writer.isOpened():
                                    raise RuntimeError(f"Cannot write {path}")
                            writer.write(rendered)
                    if media.is_image:
                        paused = True
                        if headless:
                            finish()
                            if media.index+1 < len(media.files):
                                media.move(1); reset(); frame = None; paused = False
                                continue
                            break
            if headless:
                continue
            if rendered is None:
                break
            shown = cv.cvtColor(binary, cv.COLOR_GRAY2BGR) if show_binary and binary is not None else rendered
            size = fit_preview_size(shown, (1280, 900))
            if size != last_size:
                cv.resizeWindow(window, *size)
                last_size = size
            cv.imshow(window, shown)
            delay = 30 if paused or media.is_image else max(1, round(1000/max(media.fps, 1)-recent[-1]))
            key = cv.waitKeyEx(min(delay, 100))
            if key in (27, ord('q'), ord('Q')) or not window_is_open(window):
                break
            if key in (ord('d'), ord('D')):
                debug = not debug
                if paused:
                    rendered = view.render(preview, grid, entries, M_inv=pose, state=state,
                                           valid=grid is not None, fps=fps, debug=debug, timings=detail, search_mode=search_mode)
            if key in (ord('b'), ord('B')): show_binary = not show_binary
            if key in (ord('s'), ord('S')): save_snapshot(rendered)
            if key == ord(' ') and not media.is_image: paused = not paused
            if key in (ord('f'), ord('F')):
                search_mode = "free_path" if search_mode == "straight" else "straight"
                tracker.search_mode = search_mode
                all_paths = False
                reset()
                # Re-read an image, or restart an exhausted video; a running video continues.
                if media.is_image or (not media.is_camera and at_end):
                    media.open_file()
                paused = at_end = False
                print("Search mode:", search_mode)
                continue
            if search_mode == "free_path" and key in (ord('n'), ord('N'), ord('a'), ord('A')):
                if chr(key).lower() == 'n':
                    path_cycle += 1
                    all_paths = False
                else:
                    all_paths = not all_paths
                entries = select_paths(all_entries, path_cycle, all_paths)
                rendered = view.render(preview, grid, entries, M_inv=pose, state=state,
                                       valid=grid is not None, fps=fps, debug=debug, timings=detail,
                                       search_mode=search_mode)
                continue
            next_keys = (ord(']'), ord('n'), ord('N')) if search_mode == "straight" else (ord(']'),)
            if key in (*next_keys, ord('p'), ord('P')) and len(media.files) > 1:
                finish(); media.move(1 if key in next_keys else -1); reset()
                frame = rendered = None; paused = at_end = False
            if key in (ord('m'), ord('M'), ord('r'), ord('R')):
                if chr(key).lower() == 'm': mirror = not mirror
                reset(); paused = False
                if media.is_image or not media.is_camera and media.next_frame >= media.frame_count:
                    media.open_file()
    except KeyboardInterrupt:
        pass
    finally:
        finish()
        media.release()
        if not headless:
            cv.destroyAllWindows()
        if metrics:
            path = Path(metrics); path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
    return reports
