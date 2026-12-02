"""Plane-induced homography baseline, in GenWarp's own camera convention.

GenWarp warps a source pixel (u, v) (at its 512x512 working resolution) as
    e   = inv(V_src @ P_src) @ [u, v, 0, 1]          (eye-space point on the NDC z = 0 plane)
    X   = [depth * e.x, depth * e.y, depth * e.z, 1]  (ray scaled by the ZoeDepth value)
    p   = V_tar @ P_tar @ M_rel @ X,  (u', v') = p.xy / p.w
with V the viewport matrix, P the projection (fovy from the 19 mm focal / 24 mm sensor, aspect of the
padded image), M_rel = tar_view @ inv(src_view) from camera_lookat / sph2cart, exactly as in
genwarp_runner.py. For a *constant* depth d the map (u, v) -> (u', v') is projective, i.e. the
homography induced by the plane GenWarp would warp if the depth map were flat at d. This equals the
textbook H = K (R - t n^T / d) K^-1 with n = the viewing direction and d the plane depth, expressed in
GenWarp's coordinates (nvdiffrast-style y flip, 512^2 viewport). We obtain H numerically by pushing a
grid of source pixels through the chain above (numpy re-implementation of genwarp.ops) and fitting a
3x3 projective transform by DLT; the fit residual is returned and must be ~0.

H is then transferred to the original image resolution (S^-1 H S with S the original -> 512^2 pixel
scaling, including the pad-to-multiple-of-8 letterbox used before resizing) and applied with
cv2.warpPerspective (bilinear, black outside the frame).
"""
import numpy as np

FOCAL_MM = 19.0
SENSOR_MM = 24.0
NEAR, FAR = 0.01, 100.0
INTERNAL = 512


def _normalize(v):
    return v / np.linalg.norm(v)


def camera_lookat(eye, target, up):
    """numpy port of genwarp.ops.camera_lookat (4x4, world -> camera)."""
    f = _normalize(eye - target)
    l = _normalize(np.cross(up, f))
    u = _normalize(np.cross(f, l))
    R = np.stack((l, u, f), axis=0)
    M = np.eye(4)
    M[:3, :3] = R
    T = np.eye(4)
    T[:3, 3] = -eye
    return M @ T


def sph2cart(azi, ele, r):
    rcos = r * np.cos(ele)
    return np.array([rcos * np.cos(azi), rcos * np.sin(azi), r * np.sin(ele)])


def projection_matrix(fovy, aspect_wh, near=NEAR, far=FAR):
    P = np.zeros((4, 4))
    P[0, 0] = 1.0 / (np.tan(fovy / 2.0) * aspect_wh)
    P[1, 1] = -1.0 / np.tan(fovy / 2.0)       # y flipped, as in genwarp.ops.get_projection_matrix
    P[2, 2] = -(far + near) / (far - near)
    P[2, 3] = -2.0 * far * near / (far - near)
    P[3, 2] = -1.0
    return P


def viewport_matrix(width, height):
    return np.array([[width / 2, 0, 0, width / 2],
                     [0, height / 2, 0, height / 2],
                     [0, 0, 0.5, 0.5],
                     [0, 0, 0, 1.0]])


def fovy_rad():
    return 2 * np.arctan(SENSOR_MM / FOCAL_MM / 2.0)


def relative_view(ele_deg, radius, mean_depth, azi_deg=0.0):
    """M_rel = tar_view @ inv(src_view), exactly as genwarp_runner.py builds it."""
    z_up = np.array([0., 0., 1.])
    src_view = camera_lookat(np.zeros(3), np.array([-1., 0., 0.]), z_up)
    eye = sph2cart(np.deg2rad(azi_deg), np.deg2rad(ele_deg), mean_depth + radius)
    at = np.array([-mean_depth, 0., 0.])
    tar_view = camera_lookat(eye + at, at, z_up)
    return tar_view @ np.linalg.inv(src_view)


def genwarp_pixel_map(uv, depth, aspect_wh, ele_deg, radius, mean_depth, azi_deg=0.0, size=INTERNAL):
    """Map source pixels uv (N, 2) at the 512^2 working resolution to target pixels, GenWarp's chain."""
    P = projection_matrix(fovy_rad(), aspect_wh)
    V = viewport_matrix(size, size)
    src_scr_inv = np.linalg.inv(V @ P)
    scr = np.concatenate([uv, np.zeros((len(uv), 1)), np.ones((len(uv), 1))], axis=1)
    e = scr @ src_scr_inv.T
    X = e * depth
    X[:, 3] = 1.0
    mvp = P @ relative_view(ele_deg, radius, mean_depth, azi_deg)
    pc = X @ mvp.T
    ndc = pc / pc[:, 3:4]
    out = ndc @ V.T
    return out[:, :2]


def fit_homography(src, dst):
    """DLT: 3x3 H with dst ~ H src (both (N, 2)). Returns H and max reprojection residual in pixels."""
    N = len(src)
    A = []
    for (x, y), (xp, yp) in zip(src, dst):
        A.append([-x, -y, -1, 0, 0, 0, x * xp, y * xp, xp])
        A.append([0, 0, 0, -x, -y, -1, x * yp, y * yp, yp])
    _, _, Vt = np.linalg.svd(np.asarray(A))
    H = Vt[-1].reshape(3, 3)
    H /= H[2, 2]
    p = np.concatenate([src, np.ones((N, 1))], 1) @ H.T
    p = p[:, :2] / p[:, 2:3]
    return H, float(np.abs(p - dst).max())


def plane_homography_512(aspect_wh, ele_deg, radius, mean_depth, azi_deg=0.0):
    """H at the 512^2 working resolution for a flat depth map at mean_depth."""
    g = np.linspace(0, INTERNAL - 1, 9)
    uv = np.stack(np.meshgrid(g, g, indexing='xy'), -1).reshape(-1, 2)
    dst = genwarp_pixel_map(uv, mean_depth, aspect_wh, ele_deg, radius, mean_depth, azi_deg)
    return fit_homography(uv, dst)


def homography_for_image(orig_w, orig_h, ele_deg, radius, mean_depth, azi_deg=0.0, mult=8):
    """H in ORIGINAL pixel coordinates (after the same pad-to-multiple-of-8 letterbox GenWarp saw).

    Returns (H_orig, pad, residual). The padded image is what gets warped; crop with `pad` afterwards."""
    pw, ph = int(np.ceil(orig_w / mult) * mult), int(np.ceil(orig_h / mult) * mult)
    left, top = (pw - orig_w) // 2, (ph - orig_h) // 2
    pad = (left, top, pw - orig_w - left, ph - orig_h - top)
    H512, res = plane_homography_512(pw / ph, ele_deg, radius, mean_depth, azi_deg)
    # padded-original pixel -> 512^2 pixel: PIL resize maps pixel centres by scale factors
    S = np.diag([INTERNAL / pw, INTERNAL / ph, 1.0])
    H = np.linalg.inv(S) @ H512 @ S
    return H / H[2, 2], pad, res


def apply_homography(img_rgb, H, pad):
    """Warp a (H, W, 3) uint8 image with the padded-coordinate homography; black outside the frame."""
    import cv2
    h, w = img_rgb.shape[:2]
    left, top, right, bottom = pad
    canvas = np.zeros((h + top + bottom, w + left + right, 3), np.uint8)
    canvas[top:top + h, left:left + w] = img_rgb
    out = cv2.warpPerspective(canvas, H.astype(np.float64), (canvas.shape[1], canvas.shape[0]),
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    return out[top:top + h, left:left + w]
