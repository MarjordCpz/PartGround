#!/usr/bin/env python3
"""Material parameter extraction, texture reduction, and CIEDE2000 scoring."""
from numbers import Real

import numpy as np

try:
    from trimesh.visual.material import PBRMaterial as _PBRMaterial
except Exception:  # pragma: no cover
    _PBRMaterial = ()


def srgb_to_lab(rgb):
    """Convert an sRGB color in [0, 1]^3 to CIE L*a*b* under the D65 white point."""
    rgb = np.asarray(rgb, dtype=float)
    if rgb.ndim != 1 or len(rgb) < 3 or not np.isfinite(rgb[:3]).all():
        raise ValueError("sRGB must contain three finite color channels")
    rgb = np.clip(rgb[:3], 0, 1)
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = M @ lin
    white = np.array([0.95047, 1.0, 1.08883])
    t = xyz / white
    f = np.where(t > 0.008856, t ** (1 / 3), 7.787 * t + 16 / 116)
    L = 116 * f[1] - 16
    a = 500 * (f[0] - f[1])
    b = 200 * (f[1] - f[2])
    return np.array([L, a, b])


def ciede2000_lab(L1, a1, b1, L2, a2, b2):
    """Complete CIEDE2000 color difference (Sharma et al., 2005) with unit parametric factors."""
    L1, a1, b1 = float(L1), float(a1), float(b1)
    L2, a2, b2 = float(L2), float(a2), float(b2)
    if not np.isfinite([L1, a1, b1, L2, a2, b2]).all():
        raise ValueError("CIELAB coordinates must be finite")
    C1_ab = np.hypot(a1, b1)
    C2_ab = np.hypot(a2, b2)
    C_ab_bar = 0.5 * (C1_ab + C2_ab)
    C_ab_bar7 = C_ab_bar ** 7
    G = 0.5 * (1.0 - np.sqrt(C_ab_bar7 / (C_ab_bar7 + 25.0 ** 7)))
    a1_p = (1.0 + G) * a1
    a2_p = (1.0 + G) * a2
    C1_p = np.hypot(a1_p, b1)
    C2_p = np.hypot(a2_p, b2)

    h1_p = 0.0 if (b1 == 0.0 and a1_p == 0.0) else (np.degrees(np.arctan2(b1, a1_p)) % 360.0)
    h2_p = 0.0 if (b2 == 0.0 and a2_p == 0.0) else (np.degrees(np.arctan2(b2, a2_p)) % 360.0)

    dL_p = L2 - L1
    dC_p = C2_p - C1_p
    if C1_p * C2_p == 0.0:
        dh_p = 0.0
    else:
        diff = h2_p - h1_p
        if abs(diff) <= 180.0:
            dh_p = diff
        elif diff > 180.0:
            dh_p = diff - 360.0
        else:
            dh_p = diff + 360.0
    dH_p = 2.0 * np.sqrt(C1_p * C2_p) * np.sin(np.radians(0.5 * dh_p))

    L_bar_p = 0.5 * (L1 + L2)
    C_bar_p = 0.5 * (C1_p + C2_p)
    if C1_p * C2_p == 0.0:
        h_bar_p = h1_p + h2_p
    else:
        abs_diff = abs(h1_p - h2_p)
        s = h1_p + h2_p
        if abs_diff <= 180.0:
            h_bar_p = 0.5 * s
        elif s < 360.0:
            h_bar_p = 0.5 * (s + 360.0)
        else:
            h_bar_p = 0.5 * (s - 360.0)

    T = (1.0
         - 0.17 * np.cos(np.radians(h_bar_p - 30.0))
         + 0.24 * np.cos(np.radians(2.0 * h_bar_p))
         + 0.32 * np.cos(np.radians(3.0 * h_bar_p + 6.0))
         - 0.20 * np.cos(np.radians(4.0 * h_bar_p - 63.0)))
    d_theta = 30.0 * np.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    C_bar_p7 = C_bar_p ** 7
    R_C = 2.0 * np.sqrt(C_bar_p7 / (C_bar_p7 + 25.0 ** 7))
    S_L = 1.0 + (0.015 * ((L_bar_p - 50.0) ** 2)) / np.sqrt(20.0 + ((L_bar_p - 50.0) ** 2))
    S_C = 1.0 + 0.045 * C_bar_p
    S_H = 1.0 + 0.015 * C_bar_p * T
    R_T = -np.sin(np.radians(2.0 * d_theta)) * R_C

    term_L = dL_p / S_L
    term_C = dC_p / S_C
    term_H = dH_p / S_H
    return float(np.sqrt(max(0.0, term_L ** 2 + term_C ** 2 + term_H ** 2 + R_T * term_C * term_H)))


def delta_e_00(rgb1, rgb2):
    """Complete CIEDE2000 color difference between two sRGB triples."""
    L1, a1, b1 = srgb_to_lab(rgb1)
    L2, a2, b2 = srgb_to_lab(rgb2)
    return ciede2000_lab(L1, a1, b1, L2, a2, b2)


def delta_e_00_simplified(rgb1, rgb2):
    """Reference simplified CIELAB color difference formula."""
    L1, a1, b1 = srgb_to_lab(rgb1)
    L2, a2, b2 = srgb_to_lab(rgb2)
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    dL = L1 - L2
    dC = C1 - C2
    da, db = a1 - a2, b1 - b2
    dH2 = max(0.0, da * da + db * db - dC * dC)
    SL = 1 + 0.015 * ((L1 + L2) / 2 - 50) ** 2 / np.sqrt(20 + ((L1 + L2) / 2 - 50) ** 2)
    SC = 1 + 0.045 * (C1 + C2) / 2
    h1 = np.degrees(np.arctan2(b1, a1)) % 360
    h2 = np.degrees(np.arctan2(b2, a2)) % 360
    dh = abs(h1 - h2)
    dh = 360 - dh if dh > 180 else dh
    Hbar = (h1 + h2 + (360 if abs(h1 - h2) > 180 else 0)) / 2
    T = (1 - 0.17 * np.cos(np.radians(Hbar - 30))
         + 0.24 * np.cos(np.radians(2 * Hbar))
         + 0.32 * np.cos(np.radians(3 * Hbar + 6))
         - 0.20 * np.cos(np.radians(4 * Hbar - 63)))
    SH = 1 + 0.015 * (C1 + C2) / 2 * T
    RT = (-2 * np.sqrt((C1 * C2) / (C1 * C2 + 25 ** 2 + 1e-9))
          * np.sin(np.radians(60 * np.exp(-(((Hbar - 275) / 25) ** 2)))))
    return float(np.sqrt((dL / SL) ** 2 + (dC / SC) ** 2 + dH2 / (SH * SH)
                         + RT * (dC / SC) * np.sqrt(dH2) / SH))


def _has_scored_texture(mat):
    """Return whether mat defines a base-color or metallic-roughness texture."""
    return any(getattr(mat, name, None) is not None
               for name in ("baseColorTexture", "metallicRoughnessTexture"))


def _default_pbr_dict():
    return {
        "base_color": [0.5, 0.5, 0.5],
        "metallic": 0.0,
        "roughness": 0.5,
        "has_texture": False,
        "alpha": 1.0,
        "transmission": 0.0,
    }


def params_from_pbr(mat):
    """Extract PBR scalar parameters from a material object following glTF 2.0 defaults."""
    info = _default_pbr_dict()
    if mat is None:
        return info
    is_pbr = isinstance(mat, _PBRMaterial)
    has_tex = _has_scored_texture(mat)
    bc = getattr(mat, "baseColorFactor", None)
    mf = getattr(mat, "metallicFactor", None)
    rf = getattr(mat, "roughnessFactor", None)
    if not is_pbr and bc is None and mf is None and rf is None and not has_tex:
        return info

    if bc is not None and len(bc) >= 3:
        if isinstance(bc, np.ndarray) and np.issubdtype(bc.dtype, np.integer):
            vals = [float(x) / 255.0 for x in bc[:3]]
        else:
            vals = [float(x) for x in list(bc)[:3]]
            if max(vals) > 1.0:
                vals = [x / 255.0 for x in vals]
    else:
        vals = [1.0, 1.0, 1.0]

    info["base_color"] = vals
    info["metallic"] = float(mf) if mf is not None else 1.0
    info["roughness"] = float(rf) if rf is not None else 1.0
    info["has_texture"] = has_tex

    am = getattr(mat, "alphaMode", None)
    if am == "BLEND" and bc is not None and len(bc) >= 4:
        if isinstance(bc, np.ndarray) and np.issubdtype(bc.dtype, np.integer):
            a_val = float(bc[3]) / 255.0
        else:
            a_val = float(bc[3])
            if a_val > 1.0:
                a_val /= 255.0
        info["alpha"] = a_val
    return info


def log2_roughness_err(r_p, r_g):
    """Compute octave roughness error |log2(clip(r_p, 0.02, 1) / clip(r_g, 0.02, 1))|."""
    if not np.isfinite([float(r_p), float(r_g)]).all():
        raise ValueError("Roughness values must be finite")
    r_p = min(1.0, max(0.02, float(r_p)))
    r_g = min(1.0, max(0.02, float(r_g)))
    return float(abs(np.log2(r_p / r_g)))


def normalize(params):
    """Validate and normalize a PBR parameter dictionary, returning None for invalid channels."""
    out = {"base_color": None, "metallic": None, "roughness": None}
    if not params:
        return out
    bc = params.get("base_color")
    if bc is not None and not isinstance(bc, str):
        try:
            vals = np.asarray(bc, dtype=float)
            if vals.ndim == 1 and len(vals) >= 3 and np.isfinite(vals[:3]).all():
                vals = vals[:3]
                if vals.max() > 1.0:
                    vals = vals / 255.0
                out["base_color"] = np.clip(vals, 0.0, 1.0).tolist()
        except (TypeError, ValueError):
            pass
    for k in ("metallic", "roughness"):
        v = params.get(k)
        if isinstance(v, Real) and not isinstance(v, (bool, np.bool_)) and np.isfinite(v):
            out[k] = float(np.clip(v, 0.0, 1.0)) if k == "metallic" else float(v)
    return out


def part_material_score(gen_params, gt_params):
    """Compute single-part material fidelity score and per-attribute errors."""
    g = normalize(gen_params)
    t = normalize(gt_params)
    if g["base_color"] is None or t["base_color"] is None:
        return None
    if g["metallic"] is None or t["metallic"] is None:
        return None
    if g["roughness"] is None or t["roughness"] is None:
        return None
    dE = delta_e_00(g["base_color"], t["base_color"])
    dr = log2_roughness_err(g["roughness"], t["roughness"])
    dm = abs(g["metallic"] - t["metallic"])
    S = 0.5 * min(dE / 5.0, 1.0) + 0.3 * min(dr / 2.0, 1.0) + 0.2 * dm
    return {"score": float(1.0 - S), "dE00": float(dE),
            "dr_oct": float(dr), "dm": float(dm)}


_NONJPEG_PIXEL_CAP = 33_000_000


def _downscale_arr(img, mode="RGB", max_side=128):
    """Downsample a PIL image to at most max_side pixels per side and return float32 array."""
    try:
        from PIL import Image
        fmt = getattr(img, "format", None)
        w, h = img.size
        if fmt != "JPEG" and w * h > _NONJPEG_PIXEL_CAP:
            return None
        try:
            img.draft(mode, (max_side, max_side))
        except Exception:
            pass
        im = img.convert(mode)
        im.thumbnail((max_side, max_side), Image.BILINEAR)
        return np.asarray(im, dtype=np.float32)
    except Exception:
        return None


def effective_params_from_texture(mat):
    """Reduce base-color and metallic-roughness textures of a PBRMaterial to scalar channel means."""
    out = {"base_color": None, "metallic": None, "roughness": None}
    if mat is None:
        return out
    tex = getattr(mat, "baseColorTexture", None)
    if tex is not None:
        arr = _downscale_arr(tex, "RGB")
        if arr is not None and arr.size > 0:
            mean_rgb = arr.reshape(-1, arr.shape[-1]).mean(axis=0)[:3] / 255.0
            del arr
            bc = getattr(mat, "baseColorFactor", None)
            if bc is not None and len(bc) >= 3:
                if isinstance(bc, np.ndarray) and np.issubdtype(bc.dtype, np.integer):
                    f = np.asarray(bc[:3], dtype=float) / 255.0
                else:
                    f = np.asarray(list(bc)[:3], dtype=float)
                    if f.max() > 1.0:
                        f = f / 255.0
                mean_rgb = mean_rgb * f
            if np.isfinite(mean_rgb).all():
                out["base_color"] = np.clip(mean_rgb, 0.0, 1.0).tolist()
    mr = getattr(mat, "metallicRoughnessTexture", None)
    if mr is not None:
        arr = _downscale_arr(mr, "RGB")
        if arr is not None and arr.size > 0:
            rough = float(arr[..., 1].mean() / 255.0)
            metal = float(arr[..., 2].mean() / 255.0)
            del arr
            rf = getattr(mat, "roughnessFactor", None)
            mf = getattr(mat, "metallicFactor", None)
            if rf is not None:
                rough *= float(rf)
            if mf is not None:
                metal *= float(mf)
            if np.isfinite(rough):
                out["roughness"] = float(np.clip(rough, 0.0, 1.0))
            if np.isfinite(metal):
                out["metallic"] = float(np.clip(metal, 0.0, 1.0))
    return out


def select_gt_material(mats, prefer_name=None):
    """Select the representative material, preferring prefer_name, textured, then nondefault."""
    valid = [m for m in (mats or []) if m is not None]
    if not valid:
        return None
    if prefer_name:
        for m in valid:
            if getattr(m, "name", None) == prefer_name:
                return m
    for m in valid:
        if _has_scored_texture(m):
            return m
    defaults = _default_pbr_dict()
    for m in valid:
        p = params_from_pbr(m)
        if any(p[key] != defaults[key] for key in ("base_color", "roughness", "metallic")):
            return m
    return valid[0]


def effective_params_from_mats(mats, prefer_name=None):
    """Reduce texture parameters from the representative material in mats."""
    pick = select_gt_material(mats, prefer_name=prefer_name)
    if pick is None:
        return {"base_color": None, "metallic": None, "roughness": None}
    return effective_params_from_texture(pick)


def dominant_params(mats):
    """Select representative PBR parameters from a list of primitive materials."""
    if not mats:
        return params_from_pbr(None)
    candidates = [params_from_pbr(m) for m in mats]
    for p in candidates:
        if p["has_texture"]:
            return p
    defaults = _default_pbr_dict()
    for p in candidates:
        if any(p[key] != defaults[key] for key in ("base_color", "roughness", "metallic")):
            return p
    return candidates[0]
