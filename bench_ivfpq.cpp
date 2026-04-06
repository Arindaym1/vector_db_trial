#include <iostream>
#include <vector>
#include <faiss/IndexIVFPQ.h>
#include <faiss/IndexFlat.h>
#include <faiss/index_io.h>
#include <faiss/utils/distances.h>
#include "utils.h"

using namespace faiss;

int main() {
    size_t d, n_base, n_query, n_learn;
    float* xb = fvecs_read("sift/sift_base.fvecs", &d, &n_base);
    float* xq = fvecs_read("sift/sift_query.fvecs", &d, &n_query);
    float* xt = fvecs_read("sift/sift_learn.fvecs", &d, &n_learn);

    std::cout << "Building IVF-PQ Index (m=8, nlist=1024)..." << std::endl;
    
    // 1. Create Coarse Quantizer explicitly (Standard L2)
    IndexFlatL2 coarse_quantizer(d);
    
    // 2. Create IVF-PQ
    IndexIVFPQ index(&coarse_quantizer, d, 1024, 8, 8); 
    
    // --- MEASURE TRAINING TIME ---
    std::cout << "Training..." << std::endl;
    double t_train_start = elapsed();
    index.train(n_learn, xt);
    double t_train_end = elapsed();
    std::cout << "Training Time: " << (t_train_end - t_train_start) << " s" << std::endl;
    
    // --- MEASURE INDEXING (ADD) TIME ---
    std::cout << "Adding..." << std::endl;
    double t_add_start = elapsed();
    index.add(n_base, xb);
    double t_add_end = elapsed();
    std::cout << "Indexing Time: " << (t_add_end - t_add_start) << " s" << std::endl;
    
    std::cout << "Total Build Time: " << (t_add_end - t_train_start) << " s" << std::endl;

    // Search
    index.nprobe = 10; // Fair comparison with your method
    int k = 10;
    std::vector<long> I(n_query * k);
    std::vector<float> D(n_query * k);

    double t0 = elapsed();
    index.search(n_query, xq, k, D.data(), I.data());
    double t1 = elapsed();

    std::cout << "IVF-PQ Latency: " << (t1 - t0) * 1000.0 / n_query << " ms/query" << std::endl;

    size_t d_gt, n_gt;
    int* gt_int = ivecs_read("sift/sift_groundtruth.ivecs", &d_gt, &n_gt);
    std::cout << "IVF-PQ Recall@10: " << calc_recall(gt_int, I, n_query, 100, 10) << std::endl;

    return 0;
}