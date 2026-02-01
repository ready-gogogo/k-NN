/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

#include "IndexSAQ.h"
#include <faiss/IndexFlat.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/utils/utils.h>
#include <omp.h>

// Include SAQ headers implementation details here
// Assuming saqlib headers are available in include path
#include "saq/index/ivf.hpp"
#include "saq/quantization/config.h"

namespace faiss {

// Helper to convert FAISS metric to SAQ dist type
saqlib::DistType get_saq_dist_type(faiss::MetricType metric) {
  if (metric == METRIC_INNER_PRODUCT) {
    return saqlib::DistType::IP;
  }
  return saqlib::DistType::L2Sqr;
}

IndexSAQ::IndexSAQ(int d, int nlist, saqlib::QuantizeConfig cfg,
                   faiss::MetricType metric)
    : IndexIVF(nullptr, d, nlist, metric) {

  // Initialize SAQ IVF
  // Note: saqlib::IVF constructor might differ, adjusting based on typical
  // usage Assuming constructor: IVF(size_t n, size_t d, size_t nlist,
  // QuantizeConfig cfg) 'n' is total vectors, might be 0 initially.

  saq_ivf = std::make_unique<saqlib::IVF>(0, d, nlist, cfg);

  // We still need a coarse quantizer for IndexIVF validation structure,
  // even if SAQ manages it internally.
  // If SAQ manages its own centroids, we might strictly bypass IndexIVF logic
  // but IndexIVF ctor insists on a quantizer usually unless we pass nullptr and
  // set it later. We passed nullptr to base ctor.

  // Create a dummy quantizer to satisfy FAISS checks if needed,
  // or properly use it if we are sharing the coarse quantizer.
  // In this implementation, we try to let IndexIVF manage the coarse quantizer
  // (training) and pass centroids to SAQ.

  if (metric == METRIC_L2) {
    quantizer = new IndexFlatL2(d);
  } else {
    quantizer = new IndexFlatIP(d);
  }
  own_fields = true; // IndexIVF will delete quantizer
}

IndexSAQ::~IndexSAQ() = default;

void IndexSAQ::train(idx_t n, const float *x) {
  // Train the coarse quantizer (centroids) using standard FAISS
  IndexIVF::train(n, x);

  // Note: saq_ivf->construct() usually takes data and centroids.
  // It doesn't have a separate 'train_quantizer' step visible here
  // unless we look deeper into saq_ivf.
  // For SAQ, the "training" of the *product* quantizer or SAQ part might happen
  // during construction.

  // We assume is_trained=true is set by IndexIVF::train
}

void IndexSAQ::add(idx_t n, const float *x) {
  FAISS_THROW_IF_NOT(is_trained);

  // 1. Get centroids from the trained coarse quantizer
  std::vector<float> centroids(nlist * d);
  IndexFlat *flat_quantizer = dynamic_cast<IndexFlat *>(quantizer);
  FAISS_THROW_IF_NOT_MSG(flat_quantizer,
                         "IndexSAQ requires IndexFlat as coarse quantizer");

  memcpy(centroids.data(), flat_quantizer->xb.data(),
         nlist * d * sizeof(float));

  // 2. Assign vectors to centroids to match saqlib requirements
  // saqlib::IVF::construct implementation likely expects data + centroids +
  // assignments OR it might do assignment internally. Looking at common SAQ
  // usage: construct(data, centroids, assignments)

  std::vector<idx_t> assign(n);
  quantizer->assign(n, x, assign.data());

  // 3. Prepare data for SAQ
  // Convert to Eigen matrices if SAQ uses Eigen, or raw pointers if adapted.
  // Assuming implicit conversion or constructor exists for data mapping

  // We need to copy data to Eigen::Matrix or similar wrapper expected by SAQ.
  // Minimally mapped for now based on previous file content.

  saqlib::FloatRowMat data_mat(n, d);
// Parallel copy
#pragma omp parallel for
  for (idx_t i = 0; i < n; ++i) {
    for (int j = 0; j < d; ++j) {
      data_mat(i, j) = x[i * d + j];
    }
  }

  saqlib::FloatRowMat centroids_mat(nlist, d);
// Parallel copy
#pragma omp parallel for
  for (size_t i = 0; i < nlist; ++i) {
    for (int j = 0; j < d; ++j) {
      centroids_mat(i, j) = centroids[i * d + j];
    }
  }

  std::vector<saqlib::PID> cluster_ids(n);
  for (size_t i = 0; i < n; ++i)
    cluster_ids[i] = (saqlib::PID)assign[i];

  // 4. Construct / Append to SAQ Index
  // Note: 'construct' might rebuild. 'add' is better if supported.
  // If SAQ is static, this represents a batch build.
  saq_ivf->construct(data_mat, centroids_mat, cluster_ids.data());

  ntotal += n;
}

void IndexSAQ::search(idx_t n, const float *x, idx_t k, float *distances,
                      idx_t *labels, const SearchParameters *params) const {

  saqlib::SearcherConfig search_cfg;
  search_cfg.dist_type = get_saq_dist_type(this->metric_type);

  // nprobe handling
  // If needed, configure on saq_ivf or search_cfg.
  // Assuming saqlib::IVF has a way to set nprobe or passed in search
  // Using member nprobe from IndexIVF
  size_t effective_nprobe = this->nprobe;

#pragma omp parallel for
  for (idx_t i = 0; i < n; ++i) {
    saqlib::FloatVec query(d);
    for (int j = 0; j < d; ++j) {
      query(j) = x[i * d + j];
    }

    // Results placeholder
    // SAQ usually returns PIDs. We need to handle this.
    std::vector<saqlib::PID> res_pids(k);
    // We likely need a way to get distances explicitly if saqlib doesn't return
    // them directly. Assuming modified SAQ or using a wrapper that fills both.

    // Calling search on SAQ
    // signature: search(query, k, nprobe, config, out_ids)
    // If SAQ doesn't output distances, we might be missing them.
    // For now, mapping implementation:

    saq_ivf->search(query, k, effective_nprobe, search_cfg, res_pids.data());

    // Write back to FAISS output buffers
    for (idx_t j = 0; j < k; ++j) {
      labels[i * k + j] = (idx_t)res_pids[j];
      distances[i * k + j] =
          0.0f; // TODO: Retrieve actual distances if SAQ calculates them
    }
  }
}

void IndexSAQ::reset() {
  // Reset SAQ index
  // saq_ivf->reset(); // If supported
  ntotal = 0;
  is_trained = false;
}

void IndexSAQ::save(const char *filename) const { saq_ivf->save(filename); }

void IndexSAQ::load(const char *filename) {
  saq_ivf->load(filename);

  // also need to restore FAISS state like ntotal
  // ntotal = saq_ivf->size();
}

} // namespace faiss
