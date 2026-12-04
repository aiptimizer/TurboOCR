#include "turbo_ocr/layout/layout_postfilter.h"
#include "turbo_ocr/layout/order/v4_order_decode.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <unordered_map>
#include <utility>
#include <vector>

namespace turbo_ocr::layout {
namespace {

std::vector<std::pair<int, int>> remove_cycles(
    int n, std::unordered_map<long long, float> edges) {
  for (;;) {
    std::vector<std::vector<int>> graph(static_cast<size_t>(n));
    for (const auto &[key, score] : edges) {
      (void)score;
      graph[static_cast<size_t>(key / n)].push_back(static_cast<int>(key % n));
    }
    std::vector<char> seen(static_cast<size_t>(n), false);
    std::vector<char> active(static_cast<size_t>(n), false);
    std::vector<int> path;
    std::vector<int> cycle;
    const auto dfs = [&](const auto &self, int v) -> bool {
      seen[static_cast<size_t>(v)] = true;
      active[static_cast<size_t>(v)] = true;
      path.push_back(v);
      for (int u : graph[static_cast<size_t>(v)]) {
        if (!seen[static_cast<size_t>(u)]) {
          if (self(self, u)) return true;
        } else if (active[static_cast<size_t>(u)]) {
          const auto it = std::find(path.begin(), path.end(), u);
          cycle.assign(it, path.end());
          return true;
        }
      }
      path.pop_back();
      active[static_cast<size_t>(v)] = false;
      return false;
    };
    for (int v = 0; v < n && cycle.empty(); ++v)
      if (!seen[static_cast<size_t>(v)]) (void)dfs(dfs, v);
    if (cycle.empty()) break;
    float weakest = INFINITY;
    long long weakest_key = -1;
    for (size_t i = 0; i < cycle.size(); ++i) {
      const int a = cycle[i];
      const int b = cycle[(i + 1) % cycle.size()];
      const long long key = static_cast<long long>(a) * n + b;
      auto it = edges.find(key);
      if (it != edges.end() && it->second < weakest) {
        weakest = it->second;
        weakest_key = key;
      }
    }
    if (weakest_key < 0) break;
    edges.erase(weakest_key);
  }
  std::vector<std::pair<int, int>> out;
  out.reserve(edges.size());
  for (const auto &[key, score] : edges) {
    (void)score;
    out.emplace_back(static_cast<int>(key / n), static_cast<int>(key % n));
  }
  return out;
}

} // namespace

std::vector<int> decode_v4_read_order(const std::vector<int64_t> &query_ids,
                                      const float *rel_logits,
                                      const float *roor_logits,
                                      int matrix_size) {
  const size_t count = query_ids.size();
  if (count <= 1 || !rel_logits || !roor_logits || matrix_size <= 0)
    return std::vector<int>(count, 0);

  std::vector<int64_t> unique = query_ids;
  std::sort(unique.begin(), unique.end());
  unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
  const int n = static_cast<int>(unique.size());
  std::unordered_map<int64_t, int> query_to_local;
  for (int i = 0; i < n; ++i) query_to_local.emplace(unique[i], i);

  std::unordered_map<long long, float> edges;
  for (int i = 0; i < n; ++i) {
    const auto qi = unique[static_cast<size_t>(i)];
    if (qi < 0 || qi >= matrix_size) continue;
    for (int j = 0; j < n; ++j) {
      const auto qj = unique[static_cast<size_t>(j)];
      if (i == j || qj < 0 || qj >= matrix_size) continue;
      const float score = roor_logits[qi * matrix_size + qj];
      if (score > 0.0f) edges.emplace(static_cast<long long>(i) * n + j, score);
    }
  }
  const auto dag = remove_cycles(n, std::move(edges));

  std::vector<int> parent(static_cast<size_t>(n));
  std::iota(parent.begin(), parent.end(), 0);
  const auto find = [&](const auto &self, int x) -> int {
    if (parent[static_cast<size_t>(x)] == x) return x;
    return parent[static_cast<size_t>(x)] = self(self, parent[static_cast<size_t>(x)]);
  };
  for (const auto &[a, b] : dag)
    parent[static_cast<size_t>(find(find, a))] = find(find, b);

  std::vector<std::vector<int>> components(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i)
    components[static_cast<size_t>(find(find, i))].push_back(i);

  std::vector<float> votes(static_cast<size_t>(n), 0.0f);
  for (int i = 0; i < n; ++i) {
    const auto qi = unique[static_cast<size_t>(i)];
    if (qi < 0 || qi >= matrix_size) continue;
    for (int j = 0; j < n; ++j) {
      const auto qj = unique[static_cast<size_t>(j)];
      if (i == j || qj < 0 || qj >= matrix_size) continue;
      const float x = rel_logits[qi * matrix_size + qj];
      const float p = x >= 0.0f ? 1.0f / (1.0f + std::exp(-x))
                                : std::exp(x) / (1.0f + std::exp(x));
      votes[static_cast<size_t>(j)] += p;
    }
  }

  std::vector<std::pair<float, std::vector<int>>> sequences;
  for (auto &component : components) {
    if (component.empty()) continue;
    std::vector<int> indegree(static_cast<size_t>(n), 0);
    std::vector<std::vector<int>> graph(static_cast<size_t>(n));
    for (const auto &[a, b] : dag) {
      if (std::find(component.begin(), component.end(), a) == component.end() ||
          std::find(component.begin(), component.end(), b) == component.end()) continue;
      graph[static_cast<size_t>(a)].push_back(b);
      ++indegree[static_cast<size_t>(b)];
    }
    std::vector<int> ready;
    for (int v : component)
      if (indegree[static_cast<size_t>(v)] == 0) ready.push_back(v);
    std::vector<int> sequence;
    while (!ready.empty()) {
      int best = ready.front();
      float best_score = -INFINITY;
      for (int candidate : ready) {
        float score = 0.0f;
        const auto q = unique[static_cast<size_t>(candidate)];
        for (int other : ready) {
          if (other == candidate) continue;
          const auto qo = unique[static_cast<size_t>(other)];
          const float x = rel_logits[q * matrix_size + qo];
          const float p = x >= 0.0f ? 1.0f / (1.0f + std::exp(-x))
                                    : std::exp(x) / (1.0f + std::exp(x));
          score += p;
        }
        if (score > best_score || (score == best_score && candidate < best)) {
          best_score = score;
          best = candidate;
        }
      }
      ready.erase(std::find(ready.begin(), ready.end(), best));
      sequence.push_back(best);
      for (int u : graph[static_cast<size_t>(best)])
        if (--indegree[static_cast<size_t>(u)] == 0) ready.push_back(u);
    }
    if (sequence.size() != component.size()) sequence = component;
    float mean = 0.0f;
    for (int v : component) mean += votes[static_cast<size_t>(v)];
    sequences.emplace_back(mean / static_cast<float>(component.size()), std::move(sequence));
  }
  std::sort(sequences.begin(), sequences.end(),
            [](const auto &a, const auto &b) { return a.first < b.first; });

  std::vector<int> query_rank(static_cast<size_t>(n), 0);
  int rank = 0;
  for (const auto &[mean, sequence] : sequences) {
    (void)mean;
    for (int v : sequence) query_rank[static_cast<size_t>(v)] = rank++;
  }
  std::vector<int> result;
  result.reserve(count);
  for (const auto q : query_ids) {
    const auto it = query_to_local.find(q);
    result.push_back(it == query_to_local.end() ? 0 : query_rank[it->second]);
  }
  return result;
}

std::vector<LayoutBox> decode_v4_layout(const float *rows, int count,
                                        const int64_t *query_ids,
                                        const float *rel_logits,
                                        const float *roor_logits,
                                        int orig_h, int orig_w,
                                        float score_threshold,
                                        int matrix_size) {
  std::vector<LayoutBox> out;
  if (!rows || count <= 0 || orig_h <= 0 || orig_w <= 0) return out;
  std::vector<int64_t> kept_queries;
  std::vector<int> kept_indices;
  for (int i = 0; i < count; ++i) {
    const float *row = rows + static_cast<size_t>(i) * 10;
    if (row[0] < 0.0f || row[0] >= static_cast<float>(kLayoutLabels.size()) ||
        row[1] <= score_threshold) continue;
    kept_indices.push_back(i);
    kept_queries.push_back(query_ids ? query_ids[i] : i);
  }
  if (kept_indices.empty()) return out;
  std::vector<int> ranks;
  if (rel_logits && roor_logits)
    ranks = decode_v4_read_order(kept_queries, rel_logits, roor_logits, matrix_size);
  else
    ranks.resize(kept_queries.size());
  if (ranks.empty()) return out;
  const float sx = 0.5f * static_cast<float>(orig_w) / 800.0f;
  const float sy = 0.5f * static_cast<float>(orig_h) / 800.0f;
  out.reserve(kept_indices.size());
  for (size_t k = 0; k < kept_indices.size(); ++k) {
    const float *row = rows + static_cast<size_t>(kept_indices[k]) * 10;
    LayoutBox lb;
    lb.class_id = static_cast<int>(row[0]);
    lb.score = row[1];
    lb.read_order = ranks[k];
    for (int corner = 0; corner < 4; ++corner) {
      const int x = static_cast<int>(std::lround(row[2 + corner * 2] + sx));
      const int y = static_cast<int>(std::lround(row[3 + corner * 2] + sy));
      lb.quad[corner] = {std::clamp(x, 0, orig_w - 1),
                         std::clamp(y, 0, orig_h - 1)};
    }
    lb.has_quad = true;
    const auto rect = aabb(lb.quad);
    lb.box[0] = {rect[0], rect[1]};
    lb.box[1] = {rect[2], rect[1]};
    lb.box[2] = {rect[2], rect[3]};
    lb.box[3] = {rect[0], rect[3]};
    out.push_back(lb);
  }
  return postfilter_layout_boxes(std::move(out), orig_h, orig_w);
}

} // namespace turbo_ocr::layout
