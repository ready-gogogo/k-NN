#pragma once

#include <cstdlib>
#include <cstring>



#include "defines.hpp"

namespace saqlib {

struct QuantSingleConfig {
    BaseQuantType quant_type = BaseQuantType::CAQ; // quantization type. (CAQ, RBQ)
    bool random_rotation = true;                   // use random rotation or not
    bool use_fastscan = true;                      // use fast scan or not.
    int caq_adj_rd_lmt = 6;                        // adjustment round limit. 0 means no limit
    float caq_adj_eps = 1e-8;                      // adjustment with EPS
    int caq_ori_qB = 0;                            // [Experiment Only] Original quantization bits. 0 means disable.
};

struct QuantizeConfig {
    float avg_bits = 0;              // average bits for quantization.
    int seg_eqseg = 0;               // segment equally into this number of segments. 0 means disable.
    bool enable_segmentation = true; // enable SAQ or not.
    bool use_compact_layout = false; // use compact memory layout for segmentation.

    QuantSingleConfig single; // CAQ configuration

    std::string toString() const {
        return "QuantizeConfig(avg_bits=" + std::to_string(avg_bits) + ")";
    }
};

struct SearcherConfig {
    float searcher_vars_bound_m = 4;      // searcher variance prune bound m. Larger value means more accurate but slower.
    DistType dist_type = DistType::L2Sqr; // distance type. L2Sqr or IP
};
} // namespace saqlib
