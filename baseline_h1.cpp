#include <iostream>
#include <vector>
#include <algorithm>
#include <omp.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/IndexHNSW.h>
#include <faiss/index_io.h>
#include <faiss/utils/distances.h>
#include "utils.h"

using namespace faiss;

int main() {
    size_t d, n_base, n_query, n_learn;
    float* xb = fvecs_read("sift/sift_base.fvecs", &d, &n_base);
    float* xq = fvecs_read("sift/sift_query.fvecs", &d, &n_query);
    float* xt = fvecs_read("sift/sift_learn.fvecs", &d, &n_learn); // Load Learn Set
    
    // 1. Build IVF (Ground)
    std::cout << "Building Standard IVF..." << std::endl;
    IndexFlatL2 quantizer(d);
    IndexIVFFlat index_ivf(&quantizer, d, 1024, METRIC_L2);
    
    // FIX: Train on 'xt' (Learn set), Add 'xb' (Base set)
    index_ivf.train(n_learn, xt); 
    index_ivf.add(n_base, xb);
    
    // 2. Build HNSW Router (Centroids Only)
    std::cout << "Building Centroid HNSW Router..." << std::endl;
    std::vector<float> centroids(1024 * d);
    for(int i=0; i<1024; i++) quantizer.reconstruct(i, centroids.data() + i*d);
    
    IndexHNSWFlat router(d, 32);
    router.add(1024, centroids.data());
    
    // 3. Search Loop
    int k_probe = 1; // Standard Baseline
    std::vector<long> I_out(n_query * 10);
    std::vector<float> D_out(n_query * 10);
    
    double t0 = elapsed();
    
    #pragma omp parallel for
    for (size_t i = 0; i < n_query; i++) {
        // A. Router Search
        float dists_r[k_probe];
        idx_t ids_r[k_probe];
        router.search(1, xq + i*d, k_probe, dists_r, ids_r);
        
        // B. Scan Clusters
        std::vector<std::pair<float, long>> candidates;
        for(int j=0; j<k_probe; j++) {
            idx_t cid = ids_r[j];
            if(cid < 0) continue;
            
            size_t ls = index_ivf.invlists->list_size(cid);
            if (ls == 0) continue;
            
            // Correct Syntax
            const idx_t* ids = index_ivf.invlists->get_ids(cid);
            const float* vecs = (const float*) index_ivf.invlists->get_codes(cid);
            
            for(size_t k=0; k<ls; k++) {
                float dist = fvec_L2sqr(xq + i*d, vecs + k*d, d);
                candidates.push_back({dist, ids[k]});
            }
        }
        
        // C. Sort Top-10
        std::sort(candidates.begin(), candidates.end());
        for(int k=0; k<10; k++) {
            if (k < candidates.size()) I_out[i*10 + k] = candidates[k].second;
            else I_out[i*10 + k] = -1;
        }
    }
    
    double t1 = elapsed();
    std::cout << "Baseline Latency: " << (t1 - t0) * 1000.0 / n_query << " ms/query" << std::endl;
    
    // 4. Recall Calculation
    size_t d_gt, n_gt;
    int* gt_int = ivecs_read("sift/sift_groundtruth.ivecs", &d_gt, &n_gt);
    
    float recall = calc_recall(gt_int, I_out, n_query, 100, 10);
    std::cout << "Baseline Recall@10: " << recall << std::endl;

    return 0;
}