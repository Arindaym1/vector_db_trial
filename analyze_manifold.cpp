#include <iostream>
#include <vector>
#include <cmath>
#include <faiss/IndexIVFFlat.h>
#include <faiss/IndexFlat.h>
#include <faiss/Clustering.h>
#include <faiss/utils/distances.h>
#include "utils.h"

using namespace faiss;

int main() {
    size_t d, n_base, n_learn;
    float* xb = fvecs_read("sift/sift_base.fvecs", &d, &n_base);
    float* xt = fvecs_read("sift/sift_learn.fvecs", &d, &n_learn);

    // 1. Train Standard IVF (1024 clusters)
    IndexFlatL2 quantizer(d);
    IndexIVFFlat index_ivf(&quantizer, d, 1024, METRIC_L2);
    index_ivf.train(n_learn, xt);
    index_ivf.add(n_base, xb);
    
    // 2. Analyze "Centroid Approximation Error"
    double total_err_centroid = 0;
    double total_err_manifold = 0;
    
    int sub_k = 3; // 3 reps per cluster
    
    for (int i = 0; i < 1024; i++) {
        size_t list_size = index_ivf.invlists->list_size(i);
        if (list_size == 0) continue;
        
        // Use correct arrow syntax
        const idx_t* ids = index_ivf.invlists->get_ids(i);
        
        // Get vectors in this cluster
        std::vector<float> cluster_vecs(list_size * d);
        for (size_t j = 0; j < list_size; j++) {
            const float* v = xb + ids[j] * d;
            for (int k = 0; k < d; k++) cluster_vecs[j * d + k] = v[k];
        }
        
        // A. Centroid Error (Distance to Mean)
        std::vector<float> mean(d);
        quantizer.reconstruct(i, mean.data());
        
        for (size_t j = 0; j < list_size; j++) {
            total_err_centroid += fvec_L2sqr(cluster_vecs.data() + j*d, mean.data(), d);
        }
        
        // B. Manifold Error (Distance to nearest Sub-Centroid)
        if (list_size >= sub_k) {
            Clustering clus(d, sub_k);
            clus.niter = 5;
            clus.verbose = false;
            IndexFlatL2 temp_index(d);
            clus.train(list_size, cluster_vecs.data(), temp_index);
            
            std::vector<float> dists(list_size);
            std::vector<idx_t> idxs(list_size);
            temp_index.search(list_size, cluster_vecs.data(), 1, dists.data(), idxs.data());
            
            for(float err : dists) total_err_manifold += err;
        } else {
             for (size_t j = 0; j < list_size; j++) {
                total_err_manifold += fvec_L2sqr(cluster_vecs.data() + j*d, mean.data(), d);
            }
        }
    }
    
    std::cout << "--- Topology Analysis ---" << std::endl;
    std::cout << "Average L2 Error (Centroids): " << total_err_centroid / n_base << std::endl;
    std::cout << "Average L2 Error (Manifold):  " << total_err_manifold / n_base << std::endl;
    std::cout << "Approximation Improvement: " << (1.0 - (total_err_manifold/total_err_centroid)) * 100 << "%" << std::endl;
    
    return 0;
}