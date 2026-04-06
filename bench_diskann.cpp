#include <iostream>
#include <vector>
#include <faiss/IndexHNSW.h>
#include "utils.h"

using namespace faiss;

int main() {
    size_t d, n_base, n_query, n_learn;
    float* xb = fvecs_read("sift/sift_base.fvecs", &d, &n_base);
    float* xq = fvecs_read("sift/sift_query.fvecs", &d, &n_query);
    float* xt = fvecs_read("sift/sift_learn.fvecs", &d, &n_learn);

    std::cout << "Building HNSW-PQ (DiskANN Proxy)..." << std::endl;
    
    // Config: HNSW Graph (M=32) + PQ Compression (m=16)
    // This mimics DiskANN's "Graph on Compressed Data" approach
    IndexHNSWPQ index(d, 16, 32); 
    
    index.train(n_learn, xt);
    index.add(n_base, xb);

    // Search
    index.hnsw.efSearch = 128;
    int k = 10;
    std::vector<long> I(n_query * k);
    std::vector<float> D(n_query * k);

    double t0 = elapsed();
    index.search(n_query, xq, k, D.data(), I.data());
    double t1 = elapsed();

    std::cout << "DiskANN Proxy Latency: " << (t1 - t0) * 1000.0 / n_query << " ms/query" << std::endl;

    size_t d_gt, n_gt;
    int* gt_int = ivecs_read("sift/sift_groundtruth.ivecs", &d_gt, &n_gt);
    std::cout << "DiskANN Proxy Recall@10: " << calc_recall(gt_int, I, n_query, 100, 10) << std::endl;

    return 0;
}