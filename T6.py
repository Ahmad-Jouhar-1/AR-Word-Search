import numpy as np


def normalize_points(points):
    points = np.asarray(points, dtype=float)
    center = points.mean(axis=0)
    shifted = points - center
    distance = np.linalg.norm(shifted, axis=1).mean()
    if distance == 0:
        raise ValueError("The points cannot all be identical.")

    s = np.sqrt(2) / distance
    cx, cy = center
    T = np.array([[s, 0, -s * cx],
                  [0, s, -s * cy],
                  [0, 0,       1]])
    return shifted * s, T


def project_points(points, H):
    points = np.asarray(points, dtype=float)
    homogeneous = np.column_stack((points, np.ones(len(points))))
    mapped = homogeneous @ np.asarray(H).T
    with np.errstate(divide="ignore", invalid="ignore"):
        return mapped[:, :2] / mapped[:, 2:3]


def homography_dlt(src, dst):
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or len(src) < 4:
        raise ValueError("Supply at least four pairs of (x, y) points.")

    source, T_src = normalize_points(src)
    target, T_dst = normalize_points(dst)

    rows = []
    for (x, y), (u, v) in zip(source, target):
        rows.append([x, y, 1, 0, 0, 0, -u*x, -u*y, -u])
        rows.append([0, 0, 0, x, y, 1, -v*x, -v*y, -v])
    A = np.array(rows)

    _, singular_values, Vt = np.linalg.svd(A, full_matrices=(len(src) == 4))
    if singular_values[7] < 1e-12 * singular_values[0]:
        raise ValueError("Degenerate point configuration.")
    H_normal = Vt[-1].reshape(3, 3)
    if np.linalg.matrix_rank(H_normal) < 3:
        raise ValueError("The estimated homography is singular.")

    H = np.linalg.inv(T_dst) @ H_normal @ T_src
    if abs(H[2, 2]) > 1e-12:
        return H / H[2, 2]
    return H / np.linalg.norm(H)


def homography_ransac(src, dst, threshold=3.0, iterations=400, seed=42):
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or len(src) < 4:
        raise ValueError("Supply at least four pairs of (x, y) points.")
    if threshold <= 0 or iterations < 1:
        raise ValueError("Threshold and iteration count must be positive.")

    rng = np.random.default_rng(seed)
    best_mask = None
    best_count = 0
    best_error = np.inf

    for _ in range(iterations):
        sample = rng.choice(len(src), 4, replace=False)
        try:
            H = homography_dlt(src[sample], dst[sample])
        except (ValueError, np.linalg.LinAlgError):
            continue

        errors = np.linalg.norm(project_points(src, H) - dst, axis=1)
        mask = errors <= threshold
        count = mask.sum()
        if count < 4:
            continue
        error = errors[mask].mean()
        if count > best_count or (count == best_count and error < best_error):
            best_mask = mask
            best_count = count
            best_error = error
            if count == len(src):
                break

    if best_mask is None:
        raise ValueError("RANSAC found no valid set of four points.")

    H = homography_dlt(src[best_mask], dst[best_mask])
    errors = np.linalg.norm(project_points(src, H) - dst, axis=1)
    return H, errors <= threshold


def inverse_warp(image, H, output_size):
    image = np.asarray(image)
    width, height = output_size
    if image.ndim not in (2, 3) or min(width, height, *image.shape[:2]) <= 0:
        raise ValueError("Image and output dimensions must be positive.")

    y, x = np.indices((height, width))
    output_points = np.column_stack((x.ravel(), y.ravel()))
    source = project_points(output_points, np.linalg.inv(H))
    source[~np.isfinite(source)] = -2
    sx, sy = source.T

    h, w = image.shape[:2]
    sx = np.clip(sx, -1, w)
    sy = np.clip(sy, -1, h)
    x0 = np.floor(sx).astype(int)
    y0 = np.floor(sy).astype(int)
    dx, dy = sx - x0, sy - y0

    pixels = image.reshape(h, w, -1)
    channels = pixels.shape[2]

    def sample(ix, iy):
        valid = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        values = np.zeros((len(ix), channels), dtype=image.dtype)
        values[valid] = pixels[iy[valid], ix[valid]]
        return values

    dx, dy = dx[:, None], dy[:, None]
    top = (1 - dx) * sample(x0, y0) + dx * sample(x0 + 1, y0)
    bottom = (1 - dx) * sample(x0, y0 + 1) + dx * sample(x0 + 1, y0 + 1)
    result = (1 - dy) * top + dy * bottom

    if np.issubdtype(image.dtype, np.integer):
        result = np.rint(result)
    return result.reshape((height, width) + image.shape[2:]).astype(image.dtype)


def template_matching_ncc(image, template, zero_mean=False):
    image = np.asarray(image, dtype=float)
    template = np.asarray(template, dtype=float)
    if image.ndim != 2 or template.ndim != 2:
        raise ValueError("Use grayscale images for template matching.")

    h, w = template.shape
    if min(h, w) == 0 or h > image.shape[0] or w > image.shape[1]:
        raise ValueError("The template must fit inside the image.")

    windows = np.lib.stride_tricks.sliding_window_view(image, (h, w))
    scores = np.zeros(windows.shape[:2])
    if zero_mean:
        template = template - template.mean()
    template_norm = np.sqrt(np.sum(template ** 2))
    if template_norm == 0:
        return np.ones_like(scores) if zero_mean else scores

    for y, patches in enumerate(windows):
        if zero_mean:
            patches = patches - patches.mean(axis=(1, 2), keepdims=True)
        numerator = (patches * template).sum(axis=(1, 2))
        patch_norms = np.sqrt((patches ** 2).sum(axis=(1, 2)))
        denominator = patch_norms * template_norm
        np.divide(numerator, denominator, out=scores[y], where=denominator > 0)

    return np.clip(scores, -1, 1)


def _morphology(image, kernel, operation):
    image = np.asarray(image)
    kernel = np.asarray(kernel, dtype=bool)
    if image.ndim != 2 or not image.size or kernel.ndim != 2 or not kernel.any():
        raise ValueError("Use a 2D image and a 2D kernel with active entries.")

    h, w = image.shape
    kh, kw = kernel.shape
    cy, cx = kh // 2, kw // 2
    if image.dtype == bool:
        low, high = False, True
    elif np.issubdtype(image.dtype, np.integer):
        low, high = np.iinfo(image.dtype).min, np.iinfo(image.dtype).max
    else:
        low, high = np.finfo(image.dtype).min, np.finfo(image.dtype).max
    neutral = high if operation is np.minimum else low
    padding = ((cy, kh - 1 - cy), (cx, kw - 1 - cx))
    padded = np.pad(image, padding, mode="constant", constant_values=neutral)

    result = np.full_like(image, neutral)
    for row, col in np.argwhere(kernel):
        shifted = padded[row:row + h, col:col + w]
        result = operation(result, shifted)
    return result


def erosion(image, kernel):
    return _morphology(image, kernel, np.minimum)


def dilation(image, kernel):
    return _morphology(image, kernel, np.maximum)


def opening(image, kernel):
    return dilation(erosion(image, kernel), kernel)


def closing(image, kernel):
    return erosion(dilation(image, kernel), kernel)


def connected_components(binary, connectivity=8):
    binary = np.asarray(binary)
    if binary.ndim != 2 or connectivity not in (4, 8):
        raise ValueError("Use a 2D binary image and connectivity 4 or 8.")

    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        neighbors += [(-1, -1), (-1, 1), (1, -1), (1, 1)]

    h, w = binary.shape
    labels = np.zeros((h, w), dtype=np.int32)
    count = 0
    for y, x in np.argwhere(binary != 0):
        if labels[y, x] != 0:
            continue
        count += 1
        labels[y, x] = count
        stack = [(y, x)]
        while stack:
            row, col = stack.pop()
            for dy, dx in neighbors:
                ny, nx = row + dy, col + dx
                if 0 <= ny < h and 0 <= nx < w:
                    if binary[ny, nx] != 0 and labels[ny, nx] == 0:
                        labels[ny, nx] = count
                        stack.append((ny, nx))
    return count + 1, labels


def check(name, passed, details):
    print(f"  {'PASS' if passed else 'FAIL'}  {name:<20} {details}")
    if not passed:
        raise AssertionError(f"{name} failed: {details}")


def compare_with_opencv(image, corners, cells):
    import cv2

    side = cells * 24
    last = side - 1
    square = np.float32([[0, 0], [last, 0], [0, last], [last, last]])
    corners = np.float32(corners)
    H = homography_dlt(corners, square)
    H_cv = cv2.getPerspectiveTransform(corners, square)
    mine = project_points(corners, H)
    reference = cv2.perspectiveTransform(corners[:, None, :], H_cv)[:, 0]
    error = np.linalg.norm(mine - reference, axis=1).max()
    check("Normalized DLT", error < 0.001, f"max corner difference = {error:.6f} px")

    rng = np.random.default_rng(42)
    target = rng.uniform(0, last, (40, 2))
    source = project_points(target, np.linalg.inv(H_cv))
    observed = target + rng.normal(0, 0.15, target.shape)
    observed[:10] += [45, -60]
    expected = np.arange(40) >= 10

    robust_H, mask = homography_ransac(source, observed, threshold=2)
    cv_H, cv_mask = cv2.findHomography(source, observed, cv2.RANSAC, 2)
    if cv_H is None:
        raise RuntimeError("OpenCV could not estimate the reference homography.")
    mine = project_points(source, robust_H)
    reference = project_points(source, cv_H)
    error = np.linalg.norm(mine - reference, axis=1).mean()
    same_inliers = np.array_equal(mask, cv_mask.ravel().astype(bool))
    ok = np.array_equal(mask, expected) and same_inliers and error < 0.5
    check("RANSAC", ok, f"inliers = {mask.sum()}/40, OpenCV = {cv_mask.sum()}/40, "
          f"mean difference = {error:.4f} px")

    grid = inverse_warp(image, H, (side, side))
    cv_grid = cv2.warpPerspective(image, H, (side, side), flags=cv2.INTER_LINEAR)
    diff = np.abs(grid.astype(float) - cv_grid)
    check("Inverse warp", diff.mean() < 1 and diff.max() <= 8,
          f"mean = {diff.mean():.4f}, max = {diff.max():.0f} gray levels")

    template = grid[2:22, 2:22]
    for y in range(2, side, 24):
        for x in range(2, side, 24):
            cell = grid[y:y + 20, x:x + 20]
            if cell.std() > template.std():
                template = cell
    for name, centered, method in [("NCC", False, cv2.TM_CCORR_NORMED),
                                   ("ZNCC", True, cv2.TM_CCOEFF_NORMED)]:
        scores = template_matching_ncc(grid, template, zero_mean=centered)
        cv_scores = cv2.matchTemplate(grid, template, method)
        error = np.abs(scores - cv_scores).max()
        check(name, error < 0.001, f"max score difference = {error:.7f}")

    binary = (grid < 150).astype(np.uint8) * 255
    kernel = np.ones((3, 3), dtype=np.uint8)
    for operation, method in [(erosion, cv2.MORPH_ERODE), (dilation, cv2.MORPH_DILATE),
                              (opening, cv2.MORPH_OPEN), (closing, cv2.MORPH_CLOSE)]:
        result = operation(binary, kernel)
        ref = cv2.morphologyEx(binary, method, kernel)
        different = np.count_nonzero(result != ref)
        check(operation.__name__, different == 0, f"different pixels = {different}")

    for connectivity in (4, 8):
        count, labels = connected_components(binary, connectivity)
        ref_count, ref = cv2.connectedComponents(binary, connectivity=connectivity)
        pairs = np.column_stack((labels.ravel(), ref.ravel()))
        pair_count = len(np.unique(pairs, axis=0))
        same_groups = pair_count == len(np.unique(labels)) == len(np.unique(ref))
        same_background = np.array_equal(labels == 0, ref == 0)
        check(f"Components ({connectivity})", count == ref_count and same_groups and same_background,
              f"foreground = {count - 1}, OpenCV = {ref_count - 1}")


def demo_image():
    image = np.full((240, 240), 245, dtype=np.uint8)
    for y in range(4, 240, 24):
        for x in range(4, 240, 24):
            image[y:y + 16, x:x + 4] = 15
            image[y:y + 4, x:x + 15] = 15
            image[y + 6:y + 10, x:x + 12] = 15
    image[16:20, 4:19] = 15
    return image


THEORY = """
1. لماذا نحتاج إلى أربع نقاط على الأقل لحساب Homography؟
المصفوفة لها ثماني درجات حرية لأن ضربها بثابت غير صفري لا يغيّر الإسقاط.
كل تطابق يعطي معادلتين. عند استخدام أربعة أزواج يجب ألا تقع ثلاث نقاط على
استقامة واحدة في أي من الصورتين.

2. لماذا نطبّع الإحداثيات قبل DLT؟
ننقل مركز النقاط إلى الأصل ونجعل متوسط بعدها عنه يساوي جذر 2.
هذا يحسّن الاستقرار العددي. بعد الحل نلغي التطبيع لاسترجاع إحداثيات الصورة.

3. كيف تعمل RANSAC؟
نختار عشوائياً أربعة تطابقات ونقدّر التحويل ونقيس خطأ إعادة الإسقاط للبقية.
نحتفظ بالتحويل الذي تدعمه أكبر مجموعة من النقاط ضمن العتبة، ثم نعيد تقديره منها.

4. لماذا نستخدم Inverse Warping؟
نزور كل موقع في الصورة الناتجة ونحسب مكانه في المصدر باستخدام معكوس التحويل.
هذا يجنّبنا الفراغات التي قد يتركها تقريب الإحداثيات عند الإسقاط الأمامي.

5. كيف يعمل Bilinear Interpolation؟
نحسب قيمة الموقع الكسري من أقرب أربعة بكسلات محيطة به. نستوفي أفقياً
في الصفين ثم عمودياً بين النتيجتين، ونعامل العينات خارج الصورة كسواد.

6. لماذا يتحمّل NCC تغيّر الإضاءة أكثر من SSD؟
يقيس SSD مجموع مربعات فروق الشدة، فتزيد قيمته عند تغيّر السطوع.
تطبيع NCC يلغي أثر ضرب الشدة بمعامل موجب. طرح المتوسط في ZNCC يلغي أيضاً
أثر إضافة قيمة ثابتة، إذا لم يحدث قصّ للقيم وكان التباين غير صفري.

7. ما الفرق بين العمليات المورفولوجية؟
لأجسام بيضاء على خلفية سوداء، يقلّص Erosion الأجسام ويوسّعها Dilation.
يبدأ Opening بالتآكل ثم التوسيع لإزالة شوائب بيضاء صغيرة.
يبدأ Closing بالتوسيع ثم التآكل لسد فجوات سوداء صغيرة.

8. ما الفرق بين الاتصال الرباعي والثماني؟
يشمل الاتصال الرباعي الجيران الأفقيين والعموديين فقط. يضيف الثماني الأقطار،
لذلك يمكن لبكسلين متلامسين عند زاوية أن يصبحا مكوّناً واحداً فيه.
"""


def main():
    import sys
    from pathlib import Path

    if "--theory" in sys.argv:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        print(THEORY)
        return

    examples = {
        "example_1.png": (1240, 1754, 10, [[99.5, 249.5], [1139.5, 249.5],
                                         [99.5, 1289.5], [1139.5, 1289.5]]),
        "example_2.jpg": (1280, 960, 12, [[448.9, 137.6], [889.5, 204.6],
                                        [361.9, 598.9], [837.9, 674.6]]),
    }
    paths = [Path(arg) for arg in sys.argv[1:]]
    if not paths:
        folder = Path(__file__).resolve().parent
        for name in examples:
            for directory in (folder / "Examples", folder, Path.cwd() / "Examples", Path.cwd()):
                if (directory / name).is_file():
                    paths.append(directory / name)
                    break

    if not paths:
        print("Built-in sample (no project images found)")
        compare_with_opencv(demo_image(), [[2, 4], [234, 2], [4, 236], [237, 233]], 10)

    for path in paths:
        import cv2
        raw = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        image = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE) if raw.size else None
        if image is None:
            raise ValueError(f"Cannot decode image: {path}")
        print(f"\n{path.name}")
        h, w = image.shape
        if path.name.lower() in examples:
            original_w, original_h, cells, points = examples[path.name.lower()]
            corners = np.array(points) * [w / original_w, h / original_h]
        else:
            corners = np.array([[0.08, 0.09], [0.93, 0.05],
                                [0.05, 0.92], [0.89, 0.96]]) * [w - 1, h - 1]
            cells = 10
        compare_with_opencv(image, corners, cells)

    print("\nAll comparisons passed.")


if __name__ == "__main__":
    main()
