#include <iostream>
#include <vector>
#include <algorithm>
#include <sys/time.h>
#include <faiss/IndexFlat.h>       
#include <faiss/IndexIVFPQ.h>
#include <faiss/IndexPreTransform.h> 
#include <faiss/VectorTransform.h>   
#include <faiss/index_io.h>
#include "utils.h"

using namespace faiss;

int main() {
    size_t d, n_base, n_query, n_learn;
    float* xb = fvecs_read("sift/sift_base.fvecs", &d, &n_base);
    float* xq = fvecs_read("sift/sift_query.fvecs", &d, &n_query);
    float* xt = fvecs_read("sift/sift_learn.fvecs", &d, &n_learn);

    // --- CONFIGURATION ---
    int nlist = 1024;  // Number of clusters
    int m = 8;         // Bytes per vector (Compression: 128 floats -> 8 bytes = 64x compression)
    int nbits = 8;     // 256 centroids per sub-quantizer

    std::cout << "Building OPQ + IVF + PQ Index..." << std::endl;
    double t_start = elapsed();

    // 1. Define the Quantizer (Standard Coarse Router)
    IndexFlatL2 quantizer(d);

    // 2. Define the Inner Index (IVF-PQ)
    IndexIVFPQ index_ivf_pq(&quantizer, d, nlist, m, nbits);

    // 3. Define OPQ (The Optimization)
    // d = input dim, m = output sub-spaces (aligned with PQ)
    OPQMatrix opq_matrix(d, m); 
    opq_matrix.niter = 20; 
    opq_matrix.verbose = true;

    // 4. Wrap it all in PreTransform Index (THE FIX)
    // We pass &index_ivf_pq to the constructor so it knows d=128
    IndexPreTransform index_opq(&index_ivf_pq);
    index_opq.prepend_transform(&opq_matrix);

    // 5. TRAIN 
    std::cout << "Training OPQ Matrix & PQ Codebooks (This takes time)..." << std::endl;
    index_opq.train(n_learn, xt);

    // 6. ADD
    std::cout << "Adding vectors to Compressed Storage..." << std::endl;
    index_opq.add(n_base, xb);

    double t_end = elapsed();
    std::cout << "Total Build Time: " << (t_end - t_start) << " s" << std::endl;

    // --- SEARCH ---
    std::cout << "Searching..." << std::endl;
    int k = 10;
    int nprobe = 10; 
    
    // Set nprobe on the inner index
    ((IndexIVFPQ*)index_opq.index)->nprobe = nprobe;

    std::vector<long> I(n_query * k);
    std::vector<float> D(n_query * k);

    double t0 = elapsed();
    index_opq.search(n_query, xq, k, D.data(), I.data());
    double t1 = elapsed();

    std::cout << "OPQ-IVF-PQ Latency: " << (t1 - t0) * 1000.0 / n_query << " ms/query" << std::endl;

    // --- RECALL CALCULATION ---
    size_t d_gt, n_gt;
    int* gt_int = ivecs_read("sift/sift_groundtruth.ivecs", &d_gt, &n_gt);
    float recall = calc_recall(gt_int, I, n_query, 100, 10);
    std::cout << "OPQ-IVF-PQ Recall@10: " << recall << std::endl;

    // --- MEMORY USAGE PRINT ---
    std::cout << "Original Vector Size: " << d * 4 << " bytes" << std::endl;
    std::cout << "Compressed Vector Size: " << m << " bytes" << std::endl;
    std::cout << "Memory Reduction: " << (float)(d*4)/m << "x" << std::endl;

    return 0;
}