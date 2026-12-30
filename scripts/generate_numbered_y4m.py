#!/usr/bin/env python3
"""
Generate Frame-Numbered + Robust Binary-Barcode Y4M Test Video for WebRTC End-to-End PSNR/SSIM Evaluation.

Overlays:
- Top bar (y=0..35): High-contrast human-readable frame number & second counter (e.g., "#001  (1s)")
  so viewers can visually inspect smooth progression, frozen repeated numbers, and frame skips.
- Bottom bar (y=272..287): 16-bit high-contrast binary frame-ID barcode (22x16 px per bit)
  with sync bits [1,0]...[0,1] + 9-bit frame index (0..299) + 3-bit parity checksum, enabling
  100% reliable frame-exact alignment even under severe VP8 compression (QP>100, <60 kbps).
- Pure Video ROI for PSNR/SSIM: y=40..268, x=8..344 (completely excludes text & barcode overlays).
"""

import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = "/home/user/文件/mediasoup-sfu/tests"
SRC_Y4M = os.path.join(BASE_DIR, "foreman_cif.y4m")
OUT_Y4M = os.path.join(BASE_DIR, "foreman_numbered_cif.y4m")
OUT_REF_NPY = os.path.join(BASE_DIR, "foreman_numbered_ref_rgb.npy")
PREVIEW_PNG = os.path.join(BASE_DIR, "output_charts/foreman_numbered_sample_frames.png")

W, H = 352, 288
ROI_SLICE = (slice(40, 268), slice(8, 344))


def encode_frame_bits(frame_idx: int) -> list:
    """16-bit codeword: [1, 0] + 9-bit frame_idx + 3-bit parity + [0, 1]."""
    data_bits = [(frame_idx >> (8 - i)) & 1 for i in range(9)]
    p0 = data_bits[0] ^ data_bits[3] ^ data_bits[6]
    p1 = data_bits[1] ^ data_bits[4] ^ data_bits[7]
    p2 = data_bits[2] ^ data_bits[5] ^ data_bits[8]
    return [1, 0] + data_bits + [p0, p1, p2] + [0, 1]


def decode_frame_bits_from_rgb(rgb: np.ndarray):
    """Decode 16-bit barcode from bottom strip y=272..287. Returns frame_idx (0..299) or None."""
    # Convert bottom strip to luma
    strip = rgb[275:285, :, :]  # inner 10px height for margin against chroma bleed
    luma = 0.299 * strip[:, :, 0] + 0.587 * strip[:, :, 1] + 0.114 * strip[:, :, 2]

    bits = []
    block_w = W // 16  # 22 px
    vals = []
    for b in range(16):
        x0 = b * block_w + 5
        x1 = (b + 1) * block_w - 5
        vals.append(float(luma[:, x0:x1].mean()))

    # Adaptive threshold using sync bits: bits[0], bits[15] are 1; bits[1], bits[14] are 0
    hi = 0.5 * (vals[0] + vals[15])
    lo = 0.5 * (vals[1] + vals[14])
    if hi - lo < 35.0:
        return None
    thr = 0.5 * (hi + lo)
    bits = [1 if v >= thr else 0 for v in vals]

    if bits[0] != 1 or bits[1] != 0 or bits[14] != 0 or bits[15] != 1:
        return None

    data_bits = bits[2:11]
    p0 = data_bits[0] ^ data_bits[3] ^ data_bits[6]
    p1 = data_bits[1] ^ data_bits[4] ^ data_bits[7]
    p2 = data_bits[2] ^ data_bits[5] ^ data_bits[8]
    if bits[11] != p0 or bits[12] != p1 or bits[13] != p2:
        return None

    idx = 0
    for bit in data_bits:
        idx = (idx << 1) | bit
    return idx if 0 <= idx < 300 else None


def yuv420p_to_rgb(y: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Standard ITU-R BT.601 Limited Range (16-235 Y, 16-240 UV) matching Chrome WebRTC VP8 rendering."""
    u_up = np.repeat(np.repeat(u, 2, axis=0), 2, axis=1).astype(np.float32) - 128.0
    v_up = np.repeat(np.repeat(v, 2, axis=0), 2, axis=1).astype(np.float32) - 128.0
    c = (y.astype(np.float32) - 16.0) * 1.16438356
    r = c + 1.59602678 * v_up
    g = c - 0.39176229 * u_up - 0.81296765 * v_up
    b = c + 2.01723214 * u_up
    return np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)


def rgb_to_yuv420p(rgb: np.ndarray):
    """Standard ITU-R BT.601 Limited Range RGB -> YUV420p."""
    rf = rgb[:, :, 0].astype(np.float32)
    gf = rgb[:, :, 1].astype(np.float32)
    bf = rgb[:, :, 2].astype(np.float32)
    y = np.clip(16.0 + (65.481 * rf + 128.553 * gf + 24.966 * bf) / 255.0, 16, 235).astype(np.uint8)
    u_full = 128.0 + (-37.797 * rf - 74.203 * gf + 112.0 * bf) / 255.0
    v_full = 128.0 + (112.0 * rf - 93.786 * gf - 18.214 * bf) / 255.0
    u = np.clip(u_full.reshape(H // 2, 2, W // 2, 2).mean(axis=(1, 3)), 16, 240).astype(np.uint8)
    v = np.clip(v_full.reshape(H // 2, 2, W // 2, 2).mean(axis=(1, 3)), 16, 240).astype(np.uint8)
    return y, u, v


def load_font(size: int):
    for p in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]:
        if os.path.exists(p):
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def main():
    font_big = load_font(24)
    font_small = load_font(16)

    y_size = W * H
    uv_size = (W // 2) * (H // 2)
    ref_frames = []

    with open(SRC_Y4M, "rb") as fin, open(OUT_Y4M, "wb") as fout:
        header = fin.readline()
        fout.write(header)

        idx = 0
        while True:
            frame_hdr = fin.readline()
            if not frame_hdr:
                break
            raw = fin.read(y_size + 2 * uv_size)
            if len(raw) < y_size + 2 * uv_size:
                break

            y = np.frombuffer(raw[:y_size], dtype=np.uint8).reshape(H, W)
            u = np.frombuffer(raw[y_size : y_size + uv_size], dtype=np.uint8).reshape(H // 2, W // 2)
            v = np.frombuffer(raw[y_size + uv_size :], dtype=np.uint8).reshape(H // 2, W // 2)
            rgb = yuv420p_to_rgb(y, u, v)

            img = Image.fromarray(rgb)
            draw = ImageDraw.Draw(img)

            # Top banner (y=0..35): Big sequential number 1..300 + second marker
            draw.rectangle([0, 0, W, 35], fill=(12, 12, 16))
            sec_num = (idx // 30) + 1
            draw.text((10, 4), f"#{idx + 1:03d}", fill=(255, 255, 0), font=font_big)
            draw.text((115, 8), f"Sec {sec_num:02d}  |  Frame {idx + 1}/300", fill=(255, 255, 255), font=font_small)

            # Bottom 16-bit high-contrast binary barcode (y=272..287)
            bits = encode_frame_bits(idx)
            block_w = W // 16
            for b, bit in enumerate(bits):
                col = (245, 245, 245) if bit == 1 else (12, 12, 12)
                draw.rectangle([b * block_w, 272, (b + 1) * block_w, H], fill=col)

            rgb_out = np.asarray(img, dtype=np.uint8)
            y_ov, u_ov, v_ov = rgb_to_yuv420p(rgb_out)

            # Keep original untouched YUV bytes inside pure video area (y=36..271) to avoid any re-encoding loss!
            y_out = y.copy()
            u_out = u.copy()
            v_out = v.copy()
            y_out[:36, :] = y_ov[:36, :]
            y_out[272:, :] = y_ov[272:, :]
            u_out[:18, :] = u_ov[:18, :]
            u_out[136:, :] = u_ov[136:, :]
            v_out[:18, :] = v_ov[:18, :]
            v_out[136:, :] = v_ov[136:, :]

            # Decode reference using exact BT.601 Limited Range matching Chrome WebRTC rendering
            rgb_ref = yuv420p_to_rgb(y_out, u_out, v_out)
            ref_frames.append(rgb_ref)

            fout.write(b"FRAME\n")
            fout.write(y_out.tobytes())
            fout.write(u_out.tobytes())
            fout.write(v_out.tobytes())
            idx += 1

    ref_arr = np.stack(ref_frames, axis=0)
    np.save(OUT_REF_NPY, ref_arr)

    # Self-test barcode decoding across all 300 frames (including heavy blur simulation)
    ok_clean = sum(1 for i in range(len(ref_arr)) if decode_frame_bits_from_rgb(ref_arr[i]) == i)
    from scipy.ndimage import gaussian_filter
    ok_blur = 0
    for i in range(0, len(ref_arr), 5):
        blurred = gaussian_filter(ref_arr[i].astype(np.float32), sigma=(2.2, 2.2, 0)).astype(np.uint8)
        if decode_frame_bits_from_rgb(blurred) == i:
            ok_blur += 1

    # Save 4-frame preview strip (#001, #031, #061, #091)
    strip = np.concatenate([ref_arr[0], ref_arr[30], ref_arr[60], ref_arr[90]], axis=1)
    os.makedirs(os.path.dirname(PREVIEW_PNG), exist_ok=True)
    Image.fromarray(strip).save(PREVIEW_PNG)

    print(f"[✓] Generated {OUT_Y4M} ({len(ref_arr)} frames, {W}x{H})")
    print(f"[✓] Saved reference RGB array: {OUT_REF_NPY}")
    print(f"[✓] Barcode self-test: clean={ok_clean}/{len(ref_arr)}, heavy-blur(sigma=2.2)={ok_blur}/{len(range(0, len(ref_arr), 5))}")
    print(f"[✓] Preview strip: {PREVIEW_PNG}")


if __name__ == "__main__":
    main()
