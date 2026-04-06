#include <iostream>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <set>
#include <omp.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/IndexHNSW.h>
#include <faiss/utils/distances.h>
#include "utils.h"

using namespace faiss;

// --- Helper: Robust Lloyd's (Density Extraction) ---
void simple_lloyds(
    int k, 
    size_t n, 
    int d, 
    const float* data, 
    std::vector<float>& out_centroids
) {
    std::vector<float> centroids(k * d);
    std::mt19937 rng(12345); 
    std::uniform_int_distribution<int> dist_idx(0, n - 1);
    
    // Random Init
    for(int c=0; c<k; c++) {
        int idx = dist_idx(rng);
        memcpy(centroids.data() + c*d, data + idx*d, d * sizeof(float));
    }

    // Lloyd's Refinement (10 Iters)
    std::vector<int> counts(k);
    std::vector<float> sums(k * d);
    
    for(int iter=0; iter<10; iter++) { 
        std::fill(counts.begin(), counts.end(), 0);
        std::fill(sums.begin(), sums.end(), 0.0f);
        
        for(size_t i=0; i<n; i++) {
            const float* x = data + i*d;
            float min_d = 1e30f;
            int best_c = 0;
            for(int c=0; c<k; c++) {
                float dist = fvec_L2sqr(x, centroids.data() + c*d, d);
                if(dist < min_d) { min_d = dist; best_c = c; }
            }
            counts[best_c]++;
            for(int dim=0; dim<d; dim++) sums[best_c*d + dim] += x[dim];
        }
        
        for(int c=0; c<k; c++) {
            if(counts[c] > 0) {
                for(int dim=0; dim<d; dim++) centroids[c*d + dim] = sums[c*d + dim] / counts[c];
            } else {
                int idx = dist_idx(rng);
                memcpy(centroids.data() + c*d, data + idx*d, d * sizeof(float));
            }
        }
    }
    out_centroids = centroids;
}

int main() {
    size_t d, n_base, n_query, n_learn;
    float* xb = fvecs_read("sift/sift_base.fvecs", &d, &n_base);
    float* xq = fvecs_read("sift/sift_query.fvecs", &d, &n_query);
    float* xt = fvecs_read("sift/sift_learn.fvecs", &d, &n_learn); 
    
    std::cout << "Starting Build Process..." << std::endl;

    // --- START BUILD TIMER ---
    double t_build_start = elapsed();

    // 1. Build Base IVF
    std::cout << "Building Base IVF..." << std::endl;
    IndexFlatL2 quantizer(d); // This acts as our "Baseline Router"
    IndexIVFFlat index_ivf(&quantizer, d, 1024, METRIC_L2);
    index_ivf.train(n_learn, xt);
    index_ivf.add(n_base, xb);
    
    // 2. Extract Manifold Representatives (Pure Density)
    std::cout << "Extracting Manifold Representatives..." << std::endl;
    std::vector<float> reps;
    std::vector<long> rep_map; 
    
    // We use 3 pure sub-centroids. We DO NOT add the mean here.
    int sub_k = 3; 

    #pragma omp parallel 
    {
        std::vector<float> local_reps;
        std::vector<long> local_map;
        
        #pragma omp for
        for (int i = 0; i < 1024; i++) {
            size_t list_size = index_ivf.invlists->list_size(i);
            if (list_size == 0) continue;

            const idx_t* ids = index_ivf.invlists->get_ids(i);
            std::vector<float> cluster_vecs(list_size * d);
            for (size_t j = 0; j < list_size; j++) {
                const float* v = xb + ids[j] * d;
                for (int k = 0; k < d; k++) cluster_vecs[j * d + k] = v[k];
            }
            
            if (list_size < sub_k) {
                // Fallback for tiny clusters: use points
                for(size_t j=0; j<list_size; j++) {
                    local_reps.insert(local_reps.end(), cluster_vecs.begin() + j*d, cluster_vecs.begin() + (j+1)*d);
                    local_map.push_back(i);
                }
            } else {
                // Use Pure Density Sub-Centroids
                std::vector<float> sub_centroids;
                simple_lloyds(sub_k, list_size, d, cluster_vecs.data(), sub_centroids);
                
                for(int k=0; k<sub_k; k++) {
                    local_reps.insert(local_reps.end(), sub_centroids.begin() + k*d, sub_centroids.begin() + (k+1)*d);
                    local_map.push_back(i);
                }
            }
        }
        #pragma omp critical
        {
            reps.insert(reps.end(), local_reps.begin(), local_reps.end());
            rep_map.insert(rep_map.end(), local_map.begin(), local_map.end());
        }
    }
    
    // 3. Build Manifold Router
    std::cout << "Building Manifold HNSW Router (" << reps.size()/d << " vectors)..." << std::endl;
    IndexHNSWFlat router(d, 32); 
    router.hnsw.efConstruction = 100;
    router.add(reps.size()/d, reps.data());
    
    // --- STOP BUILD TIMER ---
    double t_build_end = elapsed();
    std::cout << "Total Build Time: " << (t_build_end - t_build_start) << " s" << std::endl;

    // 4. Search (Dual-Path Logic)
    std::cout << "Searching with Hybrid Dual-Path Routing..." << std::endl;
    router.hnsw.efSearch = 128; // Manifold precision
    
    std::vector<long> I_out(n_query * 10);
    
    double t0 = elapsed();
    
    #pragma omp parallel for
    for (size_t i = 0; i < n_query; i++) {
        // --- PATH A: BASELINE (Global Stabilizer) ---
        float dist_base;
        idx_t id_base;
        quantizer.search(1, xq + i*d, 1, &dist_base, &id_base);
        
        // --- PATH B: NOVEL (Local Refiner) ---
        float dist_novel;
        idx_t id_novel_rep;
        router.search(1, xq + i*d, 1, &dist_novel, &id_novel_rep);
        long id_novel = (id_novel_rep >= 0) ? rep_map[id_novel_rep] : -1;
        
        // --- CONSENSUS ---
        std::vector<long> clusters_to_probe;
        if (id_base >= 0) clusters_to_probe.push_back(id_base);
        if (id_novel >= 0 && id_novel != id_base) clusters_to_probe.push_back(id_novel);
        
        // Scan Candidates
        std::vector<std::pair<float, long>> candidates;
        
        for(long cid : clusters_to_probe) {
            size_t ls = index_ivf.invlists->list_size(cid);
            if (ls == 0) continue;
            
            const idx_t* ids = index_ivf.invlists->get_ids(cid);
            const float* vecs = (const float*) index_ivf.invlists->get_codes(cid);
            
            for(size_t k=0; k<ls; k++) {
                float dist = fvec_L2sqr(xq + i*d, vecs + k*d, d);
                candidates.push_back({dist, ids[k]});
            }
        }
        
        std::sort(candidates.begin(), candidates.end());
        for(int k=0; k<10; k++) {
            if (k < candidates.size()) I_out[i*10 + k] = candidates[k].second;
            else I_out[i*10 + k] = -1;
        }
    }
    
    double t1 = elapsed();
    std::cout << "Novel Method Latency: " << (t1 - t0) * 1000.0 / n_query << " ms/query" << std::endl;
    
    size_t d_gt, n_gt;
    int* gt_int = ivecs_read("sift/sift_groundtruth.ivecs", &d_gt, &n_gt);
    float recall = calc_recall(gt_int, I_out, n_query, 100, 10);
    std::cout << "Novel Method Recall@10: " << recall << std::endl;

    return 0;
}