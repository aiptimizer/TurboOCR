# Layout — PP-DocLayoutV4 support

PP-DocLayoutV4 is the layout stage of PaddleOCR-VL-1.8 and the successor to the
PP-DocLayoutV3 model this project has always used. It is an RT-DETR model with
the same `800×800` input, but a different output contract: quadrilaterals
instead of axis-aligned boxes derived from a mask branch, and a reading order
recovered from pairwise relations instead of a per-box `read_order` column.

Both contracts are supported. The adapter picks one at load time from the
model's output tensors, so a V3 engine keeps its existing behaviour and a V4
ONNX is decoded through the new path. Nothing else in the pipeline changes: the
router, table and formula backends, Markdown assembly and the HTTP/gRPC schema
all still receive `LayoutBox` with an axis-aligned `box`.

## Selecting the model

`LAYOUT_ONNX` (or `--layout-onnx`) points at the model file; the contract is
detected from the graph, not from a flag:

```bash
LAYOUT_ONNX=/home/ocr/.cache/turbo-ocr/models/layout_v4.onnx
```

The container entrypoint now fails fast when `LAYOUT_ONNX` names a file that
does not exist, instead of starting healthy and failing on the first request
that needs layout. Leaving it unset keeps the server default
(`models/layout/layout.onnx`).

`docker-compose.v4.yml` is a complete example: V4 model, its own `trt-cache`
volume and separate host ports, so it can run beside the V3 deployment.

## Output contract

| Tensor | Shape | Type | Meaning |
| --- | --- | --- | --- |
| out0 | `[M, 10]` | float32 | `[class_id, score, x1,y1, x2,y2, x3,y3, x4,y4]`, corners in tl/tr/br/bl order |
| out1 | `[B]` | int32 | rows per page |
| out2 | `[B, 300]` | int64 | query index for each detection row |
| out3 | `[B, 300, 300]` | float32 | global precedence (R) logits: `R[i][j] > 0` ⇒ query *i* precedes *j* |
| out4 | `[B, 300, 300]` | float32 | successor (ROOR) logits: `P[i][j] > 0` ⇒ *j* directly follows *i* |
| out5 | `[B, 5]` | float32 | page geometry: roll°, quadrant confidence, shear°, kx, ky |

V3, for comparison, emits `(N, 7)` rows — `[class_id, score, xmin, ymin, xmax,
ymax, read_order]` — a count, and a `(N, 200, 200)` mask tensor. The decoder
therefore dispatches on rank and width: a two-dimensional output whose second
dimension is 10 means V4.

## Decoding

Implemented once in `src/layout/order/v4_order_decode.cpp` and called from both
the GPU (`PaddleLayout`) and CPU (`CpuPaddleLayout`) adapters.

1. **Filter.** Keep rows with `score > 0.5` and `class_id >= 0`, up to 300.
2. **Coordinates.** The graph already applies `im_shape`/`scale_factor`, so the
   corners are in original-image space. The official postprocessing adds a
   half-pixel correction — `x += 0.5·W/800`, `y += 0.5·H/800` — then clips to
   the page.
3. **Quadrilateral.** Corners are stored on `LayoutBox::quad` with
   `has_quad = true`; `LayoutBox::box` receives their axis-aligned bounding box
   so every existing consumer keeps working unchanged.
4. **Reading order.** `decode_v4_read_order` walks the successor graph
   (`sigmoid(P) > 0.5`), breaks cycles by dropping the weakest edge, and orders
   weakly connected components using the precedence votes in `R` to break ties.
   Each detection gets a zero-based rank in `LayoutBox::read_order`, which
   `assign_reading_order()` prefers over XY-cut whenever every box carries one.
5. **Deformation.** `out5` is parsed and exposed, but page rectification is
   **not** applied. Rectifying crops would require transforming every consumer's
   coordinates; that is deliberately left to a follow-up change rather than
   half-done here.

## Preprocessing

V4 consumes **RGB**; the V3 export consumes BGR. `cuda_fused_resize_normalize_layout_rgb`
(and the matching OpenCV branch on the CPU path) keep the two contracts
separate, so the V3 path stays byte-identical to what previous releases shipped.

## Verification status

| Check | State |
| --- | --- |
| Compiles and links (GPU + CPU targets) | yes |
| `tests/layout/test_v4_order_decode_standalone.cpp` (chain, precedence fallback, empty input) | pass |
| Real-page detection quality, quad geometry, reading order | **not yet measured** |
| Page rectification (`out5`) | parsed, not applied |

The model file itself is not part of the repository: like every other bundle it
is fetched at build time, and `models/` is ignored.

## Limits worth knowing

- `LayoutBox::box` remains the AABB for compatibility. Skewed regions are
  therefore routed and cropped by their bounding box unless a consumer is
  changed to use `quad`; figures and tables on a rotated page will include some
  background.
- A V3 model that emits a second dimension of 10 for some other reason would be
  misdetected. The check is structural; it is not a name or metadata match.
- Class ids are unchanged between V3 and V4, so router destinations and the
  table/formula dispatch tables need no edit.
