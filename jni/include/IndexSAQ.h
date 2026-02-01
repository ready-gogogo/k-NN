/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef INDEX_SAQ_H
#define INDEX_SAQ_H

#include <faiss/IndexIVF.h>
#include <memory>
#include <vector>

// Forward declaration of SAQ classes to avoid pulling in all SAQ headers here
namespace saqlib {
struct QuantizeConfig;
class IVF;
} // namespace saqlib

namespace faiss {

struct IndexSAQ : IndexIVF {

  // SAQ Configuration needed for construction
  // We store minimal config or rely on internal implementation details
  // For now, assuming we need to pass basic config params

  std::unique_ptr<saqlib::IVF> saq_ivf;

  // Explicit constructor matching what we see referenced in existing code or
  // needed
  IndexSAQ(int d, int nlist, saqlib::QuantizeConfig cfg,
           faiss::MetricType metric = METRIC_L2);

  ~IndexSAQ() override;

  // Overrides from IndexIVF / Index

  void train(idx_t n, const float *x) override;

  void add(idx_t n, const float *x) override;

  void search(idx_t n, const float *x, idx_t k, float *distances, idx_t *labels,
              const SearchParameters *params = nullptr) const override;

  void reset() override;

  // Serialization
  void save(const char *filename) const;
  void load(const char *filename);

  // We might need to override other methods depending on integration depth
  // e.g., range_search, reconstruct, etc.
};

} // namespace faiss

#endif // INDEX_SAQ_H
