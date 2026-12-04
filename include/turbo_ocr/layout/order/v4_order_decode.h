#pragma once

#include <cstdint>
#include <vector>

#include "turbo_ocr/layout/layout_types.h"

namespace turbo_ocr::layout {

// Decode a V4 detection tensor into the existing LayoutBox representation.
// Rows are [class_id, score, x1,y1,x2,y2,x3,y3,x4,y4] in original-image
// coordinates. The graph has already decoded the quad and coordinate scale;
// this function applies the official half-pixel correction, score filter,
// reading-order decode, and shared legacy postfilter.
[[nodiscard]] std::vector<LayoutBox> decode_v4_layout(
    const float *rows, int count, const int64_t *query_ids,
    const float *rel_logits, const float *roor_logits,
    int orig_h, int orig_w, float score_threshold = 0.5f,
    int matrix_size = 300);

// Decode PP-DocLayoutV4's S2R reading-order outputs. `query_ids` contains
// the query index for each score-filtered detection row. `rel_logits` and
// `roor_logits` are row-major [matrix_size, matrix_size] matrices over the
// model's query slots. The return value contains one zero-based rank per
// input detection row; detections sharing a query share a rank.
[[nodiscard]] std::vector<int> decode_v4_read_order(
    const std::vector<int64_t> &query_ids,
    const float *rel_logits,
    const float *roor_logits,
    int matrix_size = 300);

} // namespace turbo_ocr::layout
