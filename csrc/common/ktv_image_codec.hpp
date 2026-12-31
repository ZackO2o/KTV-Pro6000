#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Decode raw PNG / JPEG / WebP / BMP / PPM image bytes into tightly packed RGB24 (`out_rgb`),
 * then apply exact DeepSeek-V4.1 aspect-preserving resize+pad (RGB 127) and 14x14 patchification
 * into `out_patches_f32` of shape [n_vit_h * n_vit_w, 588] normalized to [-1, +1].
 * Caller frees `out_patches_f32` via `ktv_img_free_patches`. Returns 0 on success. */
int ktv_img_decode_and_patchify(
    const uint8_t* raw_bytes,
    size_t raw_len,
    float** out_patches_f32,
    int* out_n_vit_h,
    int* out_n_vit_w,
    int* out_n_llm_h,
    int* out_n_llm_w
);

void ktv_img_free_patches(float* patches);

#ifdef __cplusplus
}
#endif
