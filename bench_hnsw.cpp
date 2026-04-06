#include <iostream>
#include <vector>
#include <faiss/IndexHNSW.h>
#include <faiss/utils/distances.h>
#include "utils.h"

using namespace faiss;

int main() {
    size_t d, n_base, n_query, n_learn;
    float* xb = fvecs_read("sift/sift_base.fvecs", &d, &n_base);
    float* xq = fvecs_read("sift/sift_query.fvecs", &d, &n_query);

    std::cout << "Building Pure HNSW Index (M=32)..." << std::endl;
    
    // Config: HNSW with M=32 links per node (Standard High-Acc setting)
    IndexHNSWFlat index(d, 32); 
    index.hnsw.efConstruction = 200; // Deep build for quality
    
    double t_build_start = elapsed();
    index.add(n_base, xb);
    double t_build_end = elapsed();
    std::cout << "Build Time: " << (t_build_end - t_build_start) << " s" << std::endl;

    // Search
    index.hnsw.efSearch = 128; // Standard search depth
    int k = 10;
    std::vector<long> I(n_query * k);
    std::vector<float> D(n_query * k);

    double t0 = elapsed();
    index.search(n_query, xq, k, D.data(), I.data());
    double t1 = elapsed();

    std::cout << "HNSW Latency: " << (t1 - t0) * 1000.0 / n_query << " ms/query" << std::endl;

    size_t d_gt, n_gt;
    int* gt_int = ivecs_read("sift/sift_groundtruth.ivecs", &d_gt, &n_gt);
    std::cout << "HNSW Recall@10: " << calc_recall(gt_int, I, n_query, 100, 10) << std::endl;

    return 0;
}