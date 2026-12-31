#include "ktv_image_codec.hpp"

#include <algorithm>
#include <cmath>
#include <csetjmp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <jpeglib.h>
#include <png.h>
#include <webp/decode.h>

namespace {

constexpr int DS_VIS_PATCH    = 14;
constexpr int DS_VIS_DS_RATIO = 3;
constexpr int DS_VIS_MAX_TOK  = 1024;
constexpr int DS_VIS_MIN_PIX  = 295936;

struct JpegErrMgr {
    jpeg_error_mgr pub;
    jmp_buf jmp;
};

void jpeg_err_exit(j_common_ptr cinfo) {
    JpegErrMgr* mgr = reinterpret_cast<JpegErrMgr*>(cinfo->err);
    longjmp(mgr->jmp, 1);
}

bool decode_png_rgb(const uint8_t* data, size_t len, std::vector<uint8_t>& rgb, int& w, int& h) {
    if (len < 8 || memcmp(data, "\x89PNG\r\n\x1a\n", 8) != 0) return false;
    png_image img;
    memset(&img, 0, sizeof(img));
    img.version = PNG_IMAGE_VERSION;
    if (!png_image_begin_read_from_memory(&img, data, len)) return false;
    img.format = PNG_FORMAT_RGB;
    w = (int)img.width;
    h = (int)img.height;
    if (w <= 0 || h <= 0 || (size_t)w * (size_t)h > 64ULL * 1024ULL * 1024ULL) {
        png_image_free(&img);
        return false;
    }
    rgb.resize((size_t)w * (size_t)h * 3);
    png_color bg = {255, 255, 255};
    int ok = png_image_finish_read(&img, &bg, rgb.data(), 0, nullptr);
    png_image_free(&img);
    return ok != 0;
}

bool decode_jpeg_rgb(const uint8_t* data, size_t len, std::vector<uint8_t>& rgb, int& w, int& h) {
    if (len < 3 || data[0] != 0xFF || data[1] != 0xD8) return false;
    jpeg_decompress_struct cinfo;
    JpegErrMgr jerr;
    cinfo.err = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = jpeg_err_exit;
    if (setjmp(jerr.jmp)) {
        jpeg_destroy_decompress(&cinfo);
        return false;
    }
    jpeg_create_decompress(&cinfo);
    jpeg_mem_src(&cinfo, data, (unsigned long)len);
    if (jpeg_read_header(&cinfo, TRUE) != JPEG_HEADER_OK) {
        jpeg_destroy_decompress(&cinfo);
        return false;
    }
    /* Wave 12K: Pre-allocation dimension guard prevents JPEG decompression memory bombs! */
    if (cinfo.image_width == 0 || cinfo.image_height == 0
        || (size_t)cinfo.image_width * (size_t)cinfo.image_height > 64ULL * 1024ULL * 1024ULL) {
        jpeg_destroy_decompress(&cinfo);
        return false;
    }
    cinfo.out_color_space = JCS_RGB;
    jpeg_start_decompress(&cinfo);
    w = (int)cinfo.output_width;
    h = (int)cinfo.output_height;
    if (w <= 0 || h <= 0 || (size_t)w * (size_t)h > 64ULL * 1024ULL * 1024ULL) {
        jpeg_destroy_decompress(&cinfo);
        return false;
    }
    rgb.resize((size_t)w * (size_t)h * 3);
    size_t row_stride = (size_t)w * 3;
    while (cinfo.output_scanline < cinfo.output_height) {
        uint8_t* row_ptr = rgb.data() + (size_t)cinfo.output_scanline * row_stride;
        jpeg_read_scanlines(&cinfo, &row_ptr, 1);
    }
    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);
    return true;
}

bool decode_webp_rgb(const uint8_t* data, size_t len, std::vector<uint8_t>& rgb, int& w, int& h) {
    if (len < 12 || memcmp(data, "RIFF", 4) != 0 || memcmp(data + 8, "WEBP", 4) != 0) return false;
    /* Wave 12K: Header-first WebPGetInfo guard rejects decompression bombs before allocating RGB buffer! */
    int iw = 0, ih = 0;
    if (!WebPGetInfo(data, len, &iw, &ih) || iw <= 0 || ih <= 0
        || (size_t)iw * (size_t)ih > 64ULL * 1024ULL * 1024ULL) {
        return false;
    }
    uint8_t* decoded = WebPDecodeRGB(data, len, &w, &h);
    if (!decoded) return false;
    if (w <= 0 || h <= 0 || (size_t)w * (size_t)h > 64ULL * 1024ULL * 1024ULL) {
        WebPFree(decoded);
        return false;
    }
    rgb.assign(decoded, decoded + (size_t)w * (size_t)h * 3);
    WebPFree(decoded);
    return true;
}

bool decode_bmp_rgb(const uint8_t* data, size_t len, std::vector<uint8_t>& rgb, int& w, int& h) {
    if (len < 54 || data[0] != 'B' || data[1] != 'M') return false;
    uint32_t pix_off = 0, comp = 0;
    int32_t bw = 0, bh = 0;
    uint16_t bpp = 0;
    memcpy(&pix_off, data + 10, 4);
    memcpy(&bw, data + 18, 4);
    memcpy(&bh, data + 22, 4);
    memcpy(&bpp, data + 28, 2);
    memcpy(&comp, data + 30, 4);
    if (comp != 0 || (bpp != 24 && bpp != 32) || bw <= 0 || bh == 0) return false;
    bool top_down = (bh < 0);
    h = top_down ? -bh : bh;
    w = bw;
    if ((size_t)w * (size_t)h > 64ULL * 1024ULL * 1024ULL) return false;
    size_t src_bpp = bpp / 8;
    size_t src_stride = (((size_t)w * src_bpp) + 3) & ~size_t(3);
    if (pix_off + src_stride * (size_t)h > len) return false;
    rgb.resize((size_t)w * (size_t)h * 3);
    for (int y = 0; y < h; ++y) {
        int sy = top_down ? y : (h - 1 - y);
        const uint8_t* srow = data + pix_off + (size_t)sy * src_stride;
        uint8_t* drow = rgb.data() + (size_t)y * (size_t)w * 3;
        for (int x = 0; x < w; ++x) {
            drow[x * 3 + 0] = srow[x * src_bpp + 2];
            drow[x * 3 + 1] = srow[x * src_bpp + 1];
            drow[x * 3 + 2] = srow[x * src_bpp + 0];
        }
    }
    return true;
}

bool decode_ppm_rgb(const uint8_t* data, size_t len, std::vector<uint8_t>& rgb, int& w, int& h) {
    if (len < 11 || data[0] != 'P' || data[1] != '6') return false;
    size_t p = 2;
    auto skip_ws = [&]() {
        while (p < len) {
            if (data[p] == '#') { while (p < len && data[p] != '\n') ++p; }
            else if (data[p] == ' ' || data[p] == '\t' || data[p] == '\r' || data[p] == '\n') ++p;
            else break;
        }
    };
    auto read_int = [&](int& out) -> bool {
        skip_ws();
        if (p >= len || data[p] < '0' || data[p] > '9') return false;
        int v = 0;
        while (p < len && data[p] >= '0' && data[p] <= '9') { v = v * 10 + (data[p] - '0'); ++p; }
        out = v;
        return true;
    };
    int maxv = 0;
    if (!read_int(w) || !read_int(h) || !read_int(maxv) || maxv != 255 || w <= 0 || h <= 0) return false;
    if (p < len && (data[p] == ' ' || data[p] == '\t' || data[p] == '\r' || data[p] == '\n')) ++p;
    size_t need = (size_t)w * (size_t)h * 3;
    if (p + need > len) return false;
    rgb.assign(data + p, data + p + need);
    return true;
}

static inline float cubic_weight(float t) {
    t = fabsf(t);
    if (t < 1.0f) return (1.5f * t - 2.5f) * t * t + 1.0f;
    if (t < 2.0f) return ((-0.5f * t + 2.5f) * t - 4.0f) * t + 2.0f;
    return 0.0f;
}

/* High-quality bicubic resize (matching PIL ImageOps.pad quality) */
void resize_rgb_bicubic(
    const uint8_t* src, int sw, int sh,
    uint8_t* dst, int dw, int dh, int dst_stride_px, int off_x, int off_y
) {
    float scale_x = (float)sw / (float)dw;
    float scale_y = (float)sh / (float)dh;
    for (int y = 0; y < dh; ++y) {
        float sy = ((float)y + 0.5f) * scale_y - 0.5f;
        int iy = (int)floorf(sy);
        float fy = sy - (float)iy;
        float wy[4];
        for (int j = 0; j < 4; ++j) wy[j] = cubic_weight((float)(j - 1) - fy);
        float wys = wy[0] + wy[1] + wy[2] + wy[3];
        if (wys > 0.0f) for (int j = 0; j < 4; ++j) wy[j] /= wys;

        uint8_t* drow = dst + ((size_t)(off_y + y) * (size_t)dst_stride_px + (size_t)off_x) * 3;
        for (int x = 0; x < dw; ++x) {
            float sx = ((float)x + 0.5f) * scale_x - 0.5f;
            int ix = (int)floorf(sx);
            float fx = sx - (float)ix;
            float wx[4];
            for (int i = 0; i < 4; ++i) wx[i] = cubic_weight((float)(i - 1) - fx);
            float wxs = wx[0] + wx[1] + wx[2] + wx[3];
            if (wxs > 0.0f) for (int i = 0; i < 4; ++i) wx[i] /= wxs;

            float acc[3] = {0.0f, 0.0f, 0.0f};
            for (int j = 0; j < 4; ++j) {
                int cy = std::clamp(iy + j - 1, 0, sh - 1);
                const uint8_t* srow = src + (size_t)cy * (size_t)sw * 3;
                for (int i = 0; i < 4; ++i) {
                    int cx = std::clamp(ix + i - 1, 0, sw - 1);
                    float w = wy[j] * wx[i];
                    acc[0] += w * (float)srow[cx * 3 + 0];
                    acc[1] += w * (float)srow[cx * 3 + 1];
                    acc[2] += w * (float)srow[cx * 3 + 2];
                }
            }
            for (int c = 0; c < 3; ++c) {
                int v = (int)lrintf(acc[c]);
                drow[x * 3 + c] = (uint8_t)std::clamp(v, 0, 255);
            }
        }
    }
}

void plan_ds41_grid(int orig_w, int orig_h, int& n_llm_h, int& n_llm_w, int& best_h, int& best_w) {
    int w = orig_w, h = orig_h;
    if (w > 0 && h > 0 && (int64_t)w * (int64_t)h < DS_VIS_MIN_PIX) {
        double ratio = std::sqrt((double)DS_VIS_MIN_PIX / ((double)w * (double)h));
        w = (int)((double)w * ratio);
        h = (int)((double)h * ratio);
    }
    best_w = ((w + DS_VIS_PATCH - 1) / DS_VIS_PATCH) * DS_VIS_PATCH;
    best_h = ((h + DS_VIS_PATCH - 1) / DS_VIS_PATCH) * DS_VIS_PATCH;
    if (best_w < DS_VIS_PATCH) best_w = DS_VIS_PATCH;
    if (best_h < DS_VIS_PATCH) best_h = DS_VIS_PATCH;

    auto compute_llm = [&](int bh, int bw, int& lh, int& lw) {
        lh = ((bh / DS_VIS_PATCH) + DS_VIS_DS_RATIO - 1) / DS_VIS_DS_RATIO;
        lw = ((bw / DS_VIS_PATCH) + DS_VIS_DS_RATIO - 1) / DS_VIS_DS_RATIO;
    };
    compute_llm(best_h, best_w, n_llm_h, n_llm_w);
    if (n_llm_h * (n_llm_w + 1) + 2 > DS_VIS_MAX_TOK) {
        double r = (double)h / (double)std::max(w, 1);
        double max_w_f = std::sqrt((double)(DS_VIS_MAX_TOK - 2) / r + 0.25) - 0.5;
        double max_h_f = max_w_f * r;
        int cell = DS_VIS_PATCH * DS_VIS_DS_RATIO;
        if (max_w_f < 1.0) {
            best_h = ((DS_VIS_MAX_TOK - 2) / 2) * cell;
            best_w = cell;
        } else if (max_h_f < 1.0) {
            best_h = cell;
            best_w = (DS_VIS_MAX_TOK - 3) * cell;
        } else {
            double beta = std::min(std::floor(max_w_f) * (double)cell / (double)w,
                                   std::floor(max_h_f) * (double)cell / (double)h);
            best_h = std::max(DS_VIS_PATCH, (int)std::floor((double)h * beta / (double)DS_VIS_PATCH) * DS_VIS_PATCH);
            best_w = std::max(DS_VIS_PATCH, (int)std::floor((double)w * beta / (double)DS_VIS_PATCH) * DS_VIS_PATCH);
        }
        compute_llm(best_h, best_w, n_llm_h, n_llm_w);
    }
}

} // namespace

extern "C" {

int ktv_img_decode_and_patchify(
    const uint8_t* raw_bytes,
    size_t raw_len,
    float** out_patches_f32,
    int* out_n_vit_h,
    int* out_n_vit_w,
    int* out_n_llm_h,
    int* out_n_llm_w
) {
    if (!raw_bytes || raw_len < 8 || !out_patches_f32 || !out_n_vit_h || !out_n_vit_w || !out_n_llm_h || !out_n_llm_w) {
        return -1;
    }
    std::vector<uint8_t> rgb;
    int orig_w = 0, orig_h = 0;
    bool ok = decode_png_rgb(raw_bytes, raw_len, rgb, orig_w, orig_h)
           || decode_jpeg_rgb(raw_bytes, raw_len, rgb, orig_w, orig_h)
           || decode_webp_rgb(raw_bytes, raw_len, rgb, orig_w, orig_h)
           || decode_bmp_rgb(raw_bytes, raw_len, rgb, orig_w, orig_h)
           || decode_ppm_rgb(raw_bytes, raw_len, rgb, orig_w, orig_h);
    if (!ok || orig_w <= 0 || orig_h <= 0) return -2;

    int n_llm_h = 0, n_llm_w = 0, best_h = 0, best_w = 0;
    plan_ds41_grid(orig_w, orig_h, n_llm_h, n_llm_w, best_h, best_w);
    int n_vit_h = best_h / DS_VIS_PATCH;
    int n_vit_w = best_w / DS_VIS_PATCH;

    /* ImageOps.pad with RGB (127, 127, 127) */
    std::vector<uint8_t> canvas((size_t)best_w * (size_t)best_h * 3, 127);
    double scale = std::min((double)best_w / (double)orig_w, (double)best_h / (double)orig_h);
    int rw = std::clamp((int)llround((double)orig_w * scale), 1, best_w);
    int rh = std::clamp((int)llround((double)orig_h * scale), 1, best_h);
    int off_x = (best_w - rw) / 2;
    int off_y = (best_h - rh) / 2;
    resize_rgb_bicubic(rgb.data(), orig_w, orig_h, canvas.data(), rw, rh, best_w, off_x, off_y);

    /* Patchify [n_vit_h * n_vit_w, 3, 14, 14] normalized to [-1.0, +1.0] (official image_processor.py!) */
    size_t n_patches = (size_t)n_vit_h * (size_t)n_vit_w;
    size_t patch_dim = 3 * DS_VIS_PATCH * DS_VIS_PATCH; /* 588 */
    float* patches = (float*)malloc(n_patches * patch_dim * sizeof(float));
    if (!patches) return -3;

    for (int ph = 0; ph < n_vit_h; ++ph) {
        for (int pw = 0; pw < n_vit_w; ++pw) {
            float* dst = patches + ((size_t)ph * (size_t)n_vit_w + (size_t)pw) * patch_dim;
            for (int c = 0; c < 3; ++c) {
                for (int dy = 0; dy < DS_VIS_PATCH; ++dy) {
                    int y = ph * DS_VIS_PATCH + dy;
                    const uint8_t* crow = canvas.data() + ((size_t)y * (size_t)best_w + (size_t)(pw * DS_VIS_PATCH)) * 3;
                    for (int dx = 0; dx < DS_VIS_PATCH; ++dx) {
                        float v = ((float)crow[dx * 3 + c] / 255.0f - 0.5f) * 2.0f;
                        dst[(c * DS_VIS_PATCH + dy) * DS_VIS_PATCH + dx] = v;
                    }
                }
            }
        }
    }

    *out_patches_f32 = patches;
    *out_n_vit_h = n_vit_h;
    *out_n_vit_w = n_vit_w;
    *out_n_llm_h = n_llm_h;
    *out_n_llm_w = n_llm_w;
    return 0;
}

void ktv_img_free_patches(float* patches) {
    free(patches);
}

} // extern "C"
