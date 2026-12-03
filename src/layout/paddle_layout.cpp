#include "turbo_ocr/layout/paddle_layout.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <string>

#include <cuda_runtime.h>

#include "turbo_ocr/common/cuda/cuda_check.h"
#include "turbo_ocr/kernels/kernels.h"
#include "turbo_ocr/layout/layout_postfilter.h"
#include "turbo_ocr/layout/order/v4_order_decode.h"

namespace turbo_ocr::layout {

bool PaddleLayout::discover_tensor_names() {
  // PP-DocLayoutV3 has:
  //   inputs : image (4-D), im_shape (2-D), scale_factor (2-D)
  //   outputs: fetch_name_0 (N, 7), fetch_name_1 (B,), fetch_name_2 (N, 200, 200)
  // paddle2onnx does not guarantee input order, so dispatch by name and rank.
  for (const auto &n : engine_->input_names()) {
    if (n == "image" || n.find("image") != std::string::npos) {
      if (name_image_.empty()) name_image_ = n;
    } else if (n == "im_shape") {
      name_im_shape_ = n;
    } else if (n == "scale_factor") {
      name_scale_factor_ = n;
    }
  }
  if (name_image_.empty() || name_im_shape_.empty() || name_scale_factor_.empty()) {
    std::cerr << "[layout] expected inputs image/im_shape/scale_factor, got: ";
    for (const auto &n : engine_->input_names()) std::cerr << n << " ";
    std::cerr << '\n';
    return false;
  }

  const auto &outs = engine_->output_names();
  if (outs.size() == 6) {
    // PP-DocLayoutV4: [M,10], [B], [B,300], [B,300,300],
    // [B,300,300], [B,5]. Identify by rank/last extent, never name order.
    contract_ = Contract::V4;
    for (const auto &name : outs) {
      const auto dims = engine_->tensor_shape(name);
      if (dims.nbDims == 2 && dims.d[1] == 10) name_v4_out0_ = name;
      else if (dims.nbDims == 2 && dims.d[1] == 300 &&
               engine_->tensor_is_int64(name)) name_v4_out2_ = name;
      else if (dims.nbDims == 3 && dims.d[1] == 300 && dims.d[2] == 300) {
        if (name_v4_out3_.empty()) name_v4_out3_ = name;
        else name_v4_out4_ = name;
      } else if (dims.nbDims == 2 && dims.d[1] == 5) name_v4_out5_ = name;
      else if (dims.nbDims == 1) name_out1_ = name;
    }
    if (name_v4_out0_.empty() || name_out1_.empty() || name_v4_out2_.empty() ||
        name_v4_out3_.empty() || name_v4_out4_.empty() || name_v4_out5_.empty()) {
      std::cerr << "[layout] incomplete PP-DocLayoutV4 output contract\n";
      return false;
    }
    return true;
  }
  if (outs.size() != 3) {
    std::cerr << "[layout] expected 3 PP-DocLayoutV3 outputs or 6 PP-DocLayoutV4 outputs, got "
              << outs.size() << '\n';
    return false;
  }
  // Identify by rank: the (N, 7) detection tensor has nbDims == 2 and last
  // extent 7; the count tensor has nbDims == 1; the mask tensor has nbDims
  // == 3. We query shapes after setting a concrete input shape, so do this
  // once from the engine binding metadata (TRT stores the profile's max
  // dims with the -1 dynamic placeholders stripped to the kMAX profile).
  for (const auto &name : outs) {
    auto dims = engine_->tensor_shape(name);
    if (dims.nbDims == 3 && dims.d[1] == 200 && dims.d[2] == 200) {
      name_out2_ = name;
    } else if (dims.nbDims == 1) {
      name_out1_ = name;
    } else {
      // (-1, 7) — the detection tensor
      name_out0_ = name;
    }
  }
  if (name_out0_.empty() || name_out1_.empty() || name_out2_.empty()) {
    std::cerr << "[layout] could not classify outputs by shape; outs=";
    for (const auto &n : outs) std::cerr << n << " ";
    std::cerr << '\n';
    return false;
  }
  return true;
}

bool PaddleLayout::init_buffers() {
  // Shared inputs: [1, 3, 800, 800] float plus two [1, 2] metadata tensors.
  d_image_.reset(static_cast<size_t>(1) * 3 * kInputSize * kInputSize);
  d_im_shape_.reset(2);
  d_scale_factor_.reset(2);
  h_im_shape_.reset(2);
  h_scale_factor_.reset(2);

  engine_->set_tensor_address(name_image_, d_image_.get());
  engine_->set_tensor_address(name_im_shape_, d_im_shape_.get());
  engine_->set_tensor_address(name_scale_factor_, d_scale_factor_.get());

  if (contract_ == Contract::V4) {
    d_v4_out0_.reset(static_cast<size_t>(kMaxDetections) * 10);
    d_out1_.reset(1); // V4 count tensor
    d_v4_out2_.reset(kMaxDetections);
    d_v4_out3_.reset(static_cast<size_t>(kMaxDetections) * kMaxDetections);
    d_v4_out4_.reset(static_cast<size_t>(kMaxDetections) * kMaxDetections);
    d_v4_out5_.reset(5);
    h_v4_out0_.reset(static_cast<size_t>(kMaxDetections) * 10);
    h_out1_.reset(1);
    h_v4_out2_.reset(kMaxDetections);
    h_v4_out3_.reset(static_cast<size_t>(kMaxDetections) * kMaxDetections);
    h_v4_out4_.reset(static_cast<size_t>(kMaxDetections) * kMaxDetections);
    h_v4_out5_.reset(5);
    engine_->set_tensor_address(name_v4_out0_, d_v4_out0_.get());
    engine_->set_tensor_address(name_out1_, d_out1_.get());
    engine_->set_tensor_address(name_v4_out2_, d_v4_out2_.get());
    engine_->set_tensor_address(name_v4_out3_, d_v4_out3_.get());
    engine_->set_tensor_address(name_v4_out4_, d_v4_out4_.get());
    engine_->set_tensor_address(name_v4_out5_, d_v4_out5_.get());
    return true;
  }

  // V3: detection rows (N, 7), count, and the unused mask output.
  d_out0_.reset(static_cast<size_t>(kMaxDetections) * 7);
  d_out1_.reset(1);
  d_out2_.reset(static_cast<size_t>(kMaxDetections) * 200 * 200);
  h_out0_.reset(static_cast<size_t>(kMaxDetections) * 7);
  h_out1_.reset(1);
  engine_->set_tensor_address(name_out0_, d_out0_.get());
  engine_->set_tensor_address(name_out1_, d_out1_.get());
  engine_->set_tensor_address(name_out2_, d_out2_.get());
  return true;
}

bool PaddleLayout::load_model(const std::string &trt_path) {
  engine_ = std::make_unique<engine::TrtEngine>(trt_path);
  if (!engine_->load()) {
    std::cerr << "[layout] failed to load TRT engine: " << trt_path << '\n';
    return false;
  }
  if (!discover_tensor_names()) return false;
  if (!init_buffers()) return false;
  return true;
}

bool PaddleLayout::enqueue(const GpuImage &gpu_img, int orig_h, int orig_w,
                           cudaStream_t stream) {
  // Cleared up front; only re-armed on full success (step 5 below). collect()
  // treats a null pending_stream_ as "the last enqueue failed" and bails,
  // rather than draining a stream and decoding a stale buffer.
  pending_stream_ = nullptr;
  pending_orig_h_ = orig_h;
  pending_orig_w_ = orig_w;
  if (!engine_) return false;

  // 1. Preprocess: V4's inference.yml is BGR -> RGB, /255, CHW. V3 keeps
  // its historical BGR path for byte compatibility.
  if (contract_ == Contract::V4) {
    kernels::cuda_fused_resize_normalize_layout_rgb(
        gpu_img, d_image_.get(), kInputSize, kInputSize, stream);
  } else {
    kernels::cuda_fused_resize_normalize_layout(
        gpu_img, d_image_.get(), kInputSize, kInputSize, stream);
  }

  // 2. Fill im_shape and scale_factor, then async H2D.
  //    PaddleX convention: im_shape = [resized_h, resized_w] (always 800x800),
  //    scale_factor = [h_scale, w_scale] = [800/orig_h, 800/orig_w].
  h_im_shape_.get()[0] = static_cast<float>(kInputSize);
  h_im_shape_.get()[1] = static_cast<float>(kInputSize);
  h_scale_factor_.get()[0] =
      static_cast<float>(kInputSize) / static_cast<float>(orig_h);
  h_scale_factor_.get()[1] =
      static_cast<float>(kInputSize) / static_cast<float>(orig_w);
  CUDA_CHECK(cudaMemcpyAsync(d_im_shape_.get(), h_im_shape_.get(),
                              sizeof(float) * 2, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_scale_factor_.get(), h_scale_factor_.get(),
                              sizeof(float) * 2, cudaMemcpyHostToDevice, stream));

  // 3. Set per-input shapes (batch=1). Idempotent in TRT, so cheap.
  nvinfer1::Dims4 img_dims{1, 3, kInputSize, kInputSize};
  nvinfer1::Dims2 vec_dims{1, 2};
  if (!engine_->set_input_shape(name_image_, img_dims))        return false;
  if (!engine_->set_input_shape(name_im_shape_, vec_dims))     return false;
  if (!engine_->set_input_shape(name_scale_factor_, vec_dims)) return false;

  // 4. Execute (async). The stream continues without blocking.
  if (!engine_->execute(stream)) {
    std::cerr << "[layout] TRT execute failed\n";
    return false;
  }

  // 5. Publish the stream. The D2H readback is deferred to collect() to keep
  //    enqueue() fully async — and to avoid the implicit GPU sync that
  //    getTensorShape() triggers on DETR models with data-dependent output
  //    shapes. The copies collect() issues on this same stream are ordered
  //    after the execute above, so a single stream sync there suffices.
  pending_stream_ = stream;
  return true;
}

std::vector<LayoutBox> PaddleLayout::collect(float score_threshold) {
  std::vector<LayoutBox> out;
  if (!engine_ || !pending_stream_) return out;
  cudaStream_t stream = pending_stream_;

  if (contract_ == Contract::V4) {
    CUDA_CHECK(cudaMemcpyAsync(h_out1_.get(), d_out1_.get(), sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const int n_rows = std::clamp(h_out1_.get()[0], 0, kMaxDetections);
    if (n_rows <= 0) return out;
    CUDA_CHECK(cudaMemcpyAsync(h_v4_out0_.get(), d_v4_out0_.get(),
                               sizeof(float) * kMaxDetections * 10,
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_v4_out2_.get(), d_v4_out2_.get(),
                               sizeof(int64_t) * kMaxDetections,
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_v4_out3_.get(), d_v4_out3_.get(),
                               sizeof(float) * kMaxDetections * kMaxDetections,
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_v4_out4_.get(), d_v4_out4_.get(),
                               sizeof(float) * kMaxDetections * kMaxDetections,
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_v4_out5_.get(), d_v4_out5_.get(),
                               sizeof(float) * 5, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return decode_v4_layout(h_v4_out0_.get(), n_rows, h_v4_out2_.get(),
                            h_v4_out3_.get(), h_v4_out4_.get(),
                            pending_orig_h_, pending_orig_w_, score_threshold,
                            kMaxDetections);
  }

  CUDA_CHECK(cudaMemcpyAsync(h_out1_.get(), d_out1_.get(), sizeof(int32_t),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(h_out0_.get(), d_out0_.get(),
                             sizeof(float) * kMaxDetections * 7,
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  int n_rows = std::clamp(h_out1_.get()[0], 0, kMaxDetections);
  if (n_rows <= 0) return out;
  const int orig_h = pending_orig_h_;
  const int orig_w = pending_orig_w_;
  out.reserve(static_cast<size_t>(n_rows));
  const float *const rows = h_out0_.get();
  for (int i = 0; i < n_rows; ++i) {
    const float *const row = rows + i * 7;
    if (row[1] < score_threshold) continue;
    const int cls = static_cast<int>(row[0]);
    if (cls < 0 || cls >= static_cast<int>(kLayoutLabels.size())) continue;
    const int x0 = std::clamp(static_cast<int>(row[2]), 0, orig_w - 1);
    const int y0 = std::clamp(static_cast<int>(row[3]), 0, orig_h - 1);
    const int x1 = std::clamp(static_cast<int>(row[4]), 0, orig_w - 1);
    const int y1 = std::clamp(static_cast<int>(row[5]), 0, orig_h - 1);
    if (x1 <= x0 || y1 <= y0) continue;
    LayoutBox lb;
    lb.class_id = cls; lb.score = row[1]; lb.read_order = static_cast<int>(row[6]);
    lb.box[0] = {x0, y0}; lb.box[1] = {x1, y0};
    lb.box[2] = {x1, y1}; lb.box[3] = {x0, y1};
    out.push_back(lb);
  }
  return postfilter_layout_boxes(std::move(out), orig_h, orig_w);
}
} // namespace turbo_ocr::layout