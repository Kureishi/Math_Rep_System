"""
Research tools, part 5a: THE PLOT DIGITIZER -- Streamlit-free. Recovers numbers from a picture of a chart (a figure in a paper, a scan, a screenshot).
CALIBRATION. The user marks at least three reference points whose pixel position (u, v; v grows downwards) AND data value (x, y) are known -- typically axis ticks or the corners of the plot area. The map from pixels to data is an AFFINE transformation fitted by least squares, so a slightly rotated or sheared scan is handled; log axes are
handled by fitting in log10 space. The calibration reports its own quality: the residuals of the reference points in pixels and in data units, whether the points are collinear (the fit would be meaningless), and the data size of ONE PIXEL, which is the resolution limit of everything extracted afterwards (a digitized value is uncertain by about half a pixel).
EXTRACTION from an RGB image (any PIL-readable file, transparency composited onto white):
  * CURVE: pixels within a colour tolerance of the target colour, inside the plot area, are collected; for each pixel column the centre of the matching pixels gives one point (the median row, robust to anti-aliasing and to a legend swatch of the same colour, which can be excluded with the plot-area box);
  * MARKERS: connected components of matching pixels, discarding specks below a minimum area; each component's centroid is a point (overlapping markers merge into one component and are reported as such, by area);
  * or points CLICKED by hand, converted by the same calibration.
SELF-TEST. A digitizer that cannot be checked is a guess. `self_test` draws a chart with matplotlib from KNOWN data (a line, markers, a log axis), uses the figure's own transform to say where the axis ticks are in pixels (so the calibration points are exact), runs the extraction on the rendered PNG, and compares with the truth: the error must be about a pixel or less in data units, and the log-axis calibration must recover decades.
"""
import io
import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from math_rep.modules.quantum_common import CheckList


class DigitizeError(ValueError):
    """Bad input to the digitizer; the message says what to change."""


@dataclass
class Calibration:
    matrix: np.ndarray               # (2, 3): [x', y']ᵀ = M [u, v, 1]ᵀ, in (possibly log10) data space
    xlog: bool
    ylog: bool
    residual_px: float
    resolution: tuple[float, float]  # data size of one pixel at the image centre (x, y)
    points: list[tuple[float, float, float, float]]
    checks: CheckList = field(default_factory=CheckList)

    def to_data(self, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pts = np.stack([np.asarray(u, dtype=float), np.asarray(v, dtype=float), np.ones(np.size(u))], axis=0)
        xy = self.matrix @ pts
        x = 10.0 ** xy[0] if self.xlog else xy[0]
        y = 10.0 ** xy[1] if self.ylog else xy[1]
        return x, y

    def to_pixels(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xt = np.log10(x) if self.xlog else np.asarray(x, dtype=float)
        yt = np.log10(y) if self.ylog else np.asarray(y, dtype=float)
        a, off = self.matrix[:, :2], self.matrix[:, 2]
        uv = np.linalg.solve(a, np.stack([xt - off[0], yt - off[1]], axis=0))
        return uv[0], uv[1]


def calibrate(points: list[tuple[float, float, float, float]], xlog: bool = False, ylog: bool = False) -> Calibration:
    """points: (u, v, x, y) — pixel column, pixel row, and the data values there. At least 3 non-collinear points."""
    if len(points) < 3:
        raise DigitizeError("Give at least three reference points (more is better: the residuals then show how well they agree).")
    arr = np.array(points, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise DigitizeError("The reference points must be finite numbers.")
    if xlog and np.any(arr[:, 2] <= 0):
        raise DigitizeError("A logarithmic x axis needs positive x values at the reference points.")
    if ylog and np.any(arr[:, 3] <= 0):
        raise DigitizeError("A logarithmic y axis needs positive y values at the reference points.")
    uv = arr[:, :2]
    xt = np.log10(arr[:, 2]) if xlog else arr[:, 2]
    yt = np.log10(arr[:, 3]) if ylog else arr[:, 3]
    cen = uv - uv.mean(axis=0)
    sv = np.linalg.svd(cen, compute_uv=False)
    if sv[-1] < 1e-6 * max(sv[0], 1.0):
        raise DigitizeError("The reference points lie on a line: the calibration is undetermined. Use points spread over both axes (for example two ticks on each axis, or three corners of the plot area).")
    design = np.concatenate([uv, np.ones((len(uv), 1))], axis=1)
    mx, *_ = np.linalg.lstsq(design, xt, rcond=None)
    my, *_ = np.linalg.lstsq(design, yt, rcond=None)
    m = np.stack([mx, my], axis=0)
    pred = design @ m.T
    res_data = np.hypot(pred[:, 0] - xt, pred[:, 1] - yt)
    jac = np.linalg.inv(m[:, :2])                                           # d(pixel)/d(data-space)
    res_px = float(np.max(np.linalg.norm((jac @ (pred - np.stack([xt, yt], axis=1)).T).T, axis=1)))
    centre = uv.mean(axis=0)
    p0 = m @ np.array([centre[0], centre[1], 1.0])
    p1 = m @ np.array([centre[0] + 1, centre[1], 1.0])
    p2 = m @ np.array([centre[0], centre[1] + 1, 1.0])
    def span(a: np.ndarray, b: np.ndarray, log_x: bool, log_y: bool) -> tuple[float, float]:
        ax_ = (10 ** a[0] if log_x else a[0], 10 ** a[1] if log_y else a[1])
        bx_ = (10 ** b[0] if log_x else b[0], 10 ** b[1] if log_y else b[1])
        return abs(bx_[0] - ax_[0]), abs(bx_[1] - ax_[1])
    rx = max(span(p0, p1, xlog, ylog)[0], span(p0, p2, xlog, ylog)[0])
    ry = max(span(p0, p1, xlog, ylog)[1], span(p0, p2, xlog, ylog)[1])
    cal = Calibration(m, xlog, ylog, res_px, (rx, ry), [tuple(p) for p in arr.tolist()])
    cal.checks.add("the reference points are not collinear (the transformation is determined)", True, f"singular values of the centred pixel coordinates: {np.round(sv, 2).tolist()}")
    cal.checks.add("the fitted transformation reproduces the reference points to within 1.5 pixels", res_px < 1.5, f"largest residual {res_px:.2f} px" + ("" if len(points) > 3 else " (3 points are fitted exactly: the residual says nothing; add a fourth to test the calibration)"))
    det = abs(np.linalg.det(m[:, :2]))
    cal.checks.add("the axes are not degenerate (pixel → data map invertible, no mirror-image ambiguity reported)", det > 0, f"determinant {det:.3g}; one pixel = {rx:.4g} in x, {ry:.4g} in y at the centre of the reference points")
    return cal


def load_image(data: bytes) -> np.ndarray:
    """RGB uint8 array (rows, cols, 3); transparency composited onto white."""
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(data))
        im.load()
    except Exception as exc:  # noqa: BLE001  (not an image, truncated, unsupported)
        raise DigitizeError(f"The file could not be read as an image: {exc}") from None
    if im.size[0] * im.size[1] > 40_000_000:
        raise DigitizeError("The image is larger than 40 megapixels: crop or downscale it first.")
    rgba = im.convert("RGBA")
    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    return np.array(Image.alpha_composite(bg, rgba).convert("RGB"))


def colour_mask(img: np.ndarray, rgb: tuple[int, int, int], tol: float = 60.0, box: tuple[int, int, int, int] | None = None) -> np.ndarray:
    """Boolean mask of pixels within Euclidean colour distance `tol` of rgb, optionally restricted to box = (u_min, v_min, u_max, v_max)."""
    if img.ndim != 3 or img.shape[2] != 3:
        raise DigitizeError("Expected an RGB image.")
    dist = np.sqrt(np.sum((img.astype(float) - np.array(rgb, dtype=float)) ** 2, axis=2))
    mask = dist <= tol
    if box is not None:
        u0, v0, u1, v1 = box
        keep = np.zeros_like(mask)
        keep[max(v0, 0):v1 + 1, max(u0, 0):u1 + 1] = True
        mask &= keep
    return mask


@dataclass
class Extraction:
    x: np.ndarray
    y: np.ndarray
    u: np.ndarray
    v: np.ndarray
    kind: str
    n_pixels: int
    notes: list[str] = field(default_factory=list)
    areas: np.ndarray | None = None


def extract_curve(mask: np.ndarray, cal: Calibration, step: int = 1) -> Extraction:
    if step < 1:
        raise DigitizeError("The column step must be at least 1.")
    cols = np.nonzero(mask.any(axis=0))[0][::step]
    if len(cols) < 3:
        raise DigitizeError("Fewer than 3 pixel columns match that colour: raise the tolerance, pick the colour from the curve itself, or check the plot-area box.")
    v = np.array([np.median(np.nonzero(mask[:, c])[0]) for c in cols], dtype=float)
    u = cols.astype(float)
    x, y = cal.to_data(u, v)
    notes = []
    gaps = np.diff(cols)
    if gaps.size and gaps.max() > 3 * max(1, step):
        notes.append(f"The curve has a gap of {int(gaps.max())} pixel columns (a legend, an occluding marker or a break): points are interpolated across it only if you ask for that.")
    spread = [np.ptp(np.nonzero(mask[:, c])[0]) for c in cols]
    if np.max(spread) > 25:
        notes.append("In some columns the matching pixels span more than 25 rows (a steep part of the curve, or another object of the same colour): the median row is used there, which is the line's centre only if it is a single stroke.")
    return Extraction(x, y, u, v, "curve", int(mask.sum()), notes)


def extract_markers(mask: np.ndarray, cal: Calibration, min_area: int = 6) -> Extraction:
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        raise DigitizeError("No pixels match that colour.")
    idx = np.arange(1, n + 1)
    areas = ndimage.sum(mask, lab, idx)
    keep = areas >= min_area
    if not keep.any():
        raise DigitizeError(f"Every matching blob is smaller than {min_area} pixels: lower the minimum area.")
    cy, cx = np.array(ndimage.center_of_mass(mask, lab, idx[keep])).T
    x, y = cal.to_data(cx, cy)
    a = areas[keep]
    notes = []
    big = a > 2.0 * float(np.median(a))
    if big.any():
        notes.append(f"{int(big.sum())} blob(s) have more than twice the median marker area: overlapping markers merged into one component (their centroids are between the true centres).")
    return Extraction(x, y, cx, cy, "markers", int(mask.sum()), notes, a)


def from_clicks(clicks: list[tuple[float, float]], cal: Calibration) -> Extraction:
    if not clicks:
        raise DigitizeError("No points were given.")
    u, v = np.array(clicks, dtype=float).T
    x, y = cal.to_data(u, v)
    return Extraction(x, y, u, v, "clicked", len(clicks))


def resolution_note(cal: Calibration) -> str:
    return f"One pixel is about {cal.resolution[0]:.3g} in x and {cal.resolution[1]:.3g} in y here, so each digitized value is uncertain by roughly half of that (and more where the curve is steep or the line thick)."


# ------------------------------------------------------------------------------------------ self-test

def _render(kind: str, seed: int = 0) -> tuple[bytes, dict]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)
    fig = plt.figure(figsize=(6, 4), dpi=150)
    ax = fig.add_axes((0.14, 0.14, 0.80, 0.80))
    truth: dict = {}
    if kind == "line":
        x = np.linspace(0.0, 10.0, 400)
        y = 3.0 + 2.0 * np.sin(x / 1.7) + 0.2 * x
        ax.plot(x, y, color="#1f77b4", lw=1.6)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 8)
        truth = {"x": x, "y": y, "colour": (31, 119, 180)}
    elif kind == "markers":
        x = np.array([1.0, 2.2, 3.1, 4.7, 5.5, 7.3, 8.8])
        y = 0.5 * x ** 1.3 + rng.normal(0, 0.1, x.size)
        ax.plot(x, y, "o", color="#d62728", ms=7)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 12)
        truth = {"x": x, "y": y, "colour": (214, 39, 40)}
    elif kind == "loglog":
        x = np.logspace(0, 3, 300)
        y = 5.0 * x ** -0.8
        ax.loglog(x, y, color="#2ca02c", lw=1.6)
        ax.set_xlim(1, 1e3)
        ax.set_ylim(1e-2, 1e1)
        truth = {"x": x, "y": y, "colour": (44, 160, 44)}
    else:
        raise DigitizeError(f"Unknown test chart '{kind}'.")
    fig.canvas.draw()
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    h = fig.canvas.get_width_height()[1]

    def px(xv: float, yv: float) -> tuple[float, float]:
        u, v = ax.transData.transform((xv, yv))
        return float(u), float(h - v)               # image rows grow downwards
    truth["refs"] = [(*px(a, b), a, b) for a, b in ((x0, y0), (x1, y0), (x0, y1), (x1, y1))]
    truth["box"] = (int(px(x0, y1)[0]) + 2, int(px(x0, y1)[1]) + 2, int(px(x1, y0)[0]) - 2, int(px(x1, y0)[1]) - 2)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    return buf.getvalue(), truth


def self_test(seed: int = 0) -> CheckList:
    ck = CheckList()
    # a straight-line / curve chart
    png, tr = _render("line", seed)
    img = load_image(png)
    cal = calibrate(tr["refs"])
    ck.add("the calibration from the four plot-area corners is consistent (residual under half a pixel)", cal.residual_px < 0.5, f"residual {cal.residual_px:.3f} px; {resolution_note(cal)}")
    ex = extract_curve(colour_mask(img, tr["colour"], 60, tr["box"]), cal)
    truth_y = np.interp(ex.x, tr["x"], tr["y"])
    err = np.abs(ex.y - truth_y)
    tol = 2.5 * cal.resolution[1]
    ck.add("a digitized curve is within 2.5 pixels of the true curve everywhere (in data units)", float(np.max(err)) < tol, f"largest error {float(np.max(err)):.4f}, 2.5 px = {tol:.4f}; median error {float(np.median(err)):.4f} ({int(len(ex.x))} points)")
    # markers
    png, tr = _render("markers", seed)
    img = load_image(png)
    cal = calibrate(tr["refs"])
    mk = extract_markers(colour_mask(img, tr["colour"], 60, tr["box"]), cal)
    order = np.argsort(mk.x)
    found = len(mk.x) == len(tr["x"])
    err_m = float(np.max(np.hypot((mk.x[order] - tr["x"]) / cal.resolution[0], (mk.y[order] - tr["y"]) / cal.resolution[1]))) if found else float("inf")
    ck.add("all 7 markers are found and each centroid is within 1.5 pixels of the true point", found and err_m < 1.5, f"found {len(mk.x)} blobs; largest error {err_m:.2f} px")
    # log-log
    png, tr = _render("loglog", seed)
    img = load_image(png)
    cal = calibrate(tr["refs"], xlog=True, ylog=True)
    ex = extract_curve(colour_mask(img, tr["colour"], 60, tr["box"]), cal)
    rel = np.abs(np.log10(ex.y) - np.log10(np.interp(np.log10(ex.x), np.log10(tr["x"]), tr["y"])))
    ck.add("on a log-log chart the calibration recovers the power law: errors are fractions of a decade (< 0.02 decades) and the fitted exponent is −0.8", float(np.max(rel)) < 0.02 and abs(np.polyfit(np.log10(ex.x), np.log10(ex.y), 1)[0] + 0.8) < 0.01,
           f"largest error {float(np.max(rel)):.4f} decades; fitted exponent {np.polyfit(np.log10(ex.x), np.log10(ex.y), 1)[0]:.4f}")
    # the mapping is invertible
    u, v = cal.to_pixels(np.array([10.0, 100.0]), np.array([0.1, 0.01]))
    x2, y2 = cal.to_data(u, v)
    ck.add("pixel → data → pixel round-trips on a log axis", bool(np.allclose(x2, [10, 100]) and np.allclose(y2, [0.1, 0.01])), f"{np.round(x2, 6).tolist()}, {np.round(y2, 6).tolist()}")
    # collinear refs are refused
    try:
        calibrate([(0, 0, 0, 0), (10, 10, 1, 1), (20, 20, 2, 2)])
        refused = False
    except DigitizeError:
        refused = True
    ck.add("collinear reference points are refused", refused, "an undetermined calibration is an error, not a guess")
    return ck
