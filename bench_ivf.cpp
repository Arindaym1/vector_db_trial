#include <iostream>
#include <vector>
#include <faiss/IndexIVFFlat.h>
#include <faiss/IndexFlat.h>
#include <faiss/index_io.h>
#include <faiss/utils/distances.h>
#include "utils.h"

using namespace faiss;

int main() {
    size_t d, n_base, n_query, n_learn;
    
    // 1. Load Data
    float* xb = fvecs_read("sift/sift_base.fvecs", &d, &n_base);
    float* xq = fvecs_read("sift/sift_query.fvecs", &d, &n_query);
    float* xt = fvecs_read("sift/sift_learn.fvecs", &d, &n_learn);

    std::cout << "Building Standard IVF-Flat Index (Uncompressed)..." << std::endl;
    std::cout << "nlist = 1024 (Same as Milvus/Novel Method)" << std::endl;

    // 2. Setup Index
    // Quantizer: Calculates distances to centroids
    IndexFlatL2 quantizer(d); 
    
    // IndexIVFFlat: Stores full vectors in buckets (No PQ compression)
    // METRIC_L2: Standard Euclidean distance
    IndexIVFFlat index(&quantizer, d, 1024, METRIC_L2); 
    
    // 3. Train (Clustering)
    std::cout << "Training..." << std::endl;
    double t_train_start = elapsed();
    index.train(n_learn, xt);
    double t_train_end = elapsed();
    std::cout << "Training Time: " << (t_train_end - t_train_start) << " s" << std::endl;
    
    // 4. Add (Indexing)
    std::cout << "Adding vectors..." << std::endl;
    double t_add_start = elapsed();
    index.add(n_base, xb);
    double t_add_end = elapsed();
    std::cout << "Indexing Time: " << (t_add_end - t_add_start) << " s" << std::endl;
    
    std::cout << "Total Build Time: " << (t_add_end - t_train_start) << " s" << std::endl;

    // 5. Search
    index.nprobe = 10; // Standard fair comparison
    int k = 10;
    std::vector<long> I(n_query * k);
    std::vector<float> D(n_query * k);

    std::cout << "Searching..." << std::endl;
    double t0 = elapsed();
    index.search(n_query, xq, k, D.data(), I.data());
    double t1 = elapsed();

    std::cout << "IVF-Flat Latency: " << (t1 - t0) * 1000.0 / n_query << " ms/query" << std::endl;

    // 6. Recall Calculation
    size_t d_gt, n_gt;
    int* gt_int = ivecs_read("sift/sift_groundtruth.ivecs", &d_gt, &n_gt);
    std::cout << "IVF-Flat Recall@10: " << calc_recall(gt_int, I, n_query, 100, 10) << std::endl;

    delete[] xb; delete[] xq; delete[] xt; delete[] gt_int;
    return 0;
}