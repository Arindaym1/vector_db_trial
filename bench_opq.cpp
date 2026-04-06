#include <iostream>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <set>
#include <omp.h>
#include <faiss/IndexIVFPQ.h>
#include <faiss/IndexFlat.h> 
#include <faiss/IndexHNSW.h>
#include <faiss/IndexPreTransform.h> 
#include <faiss/VectorTransform.h>
#include <faiss/index_io.h> 
#include <faiss/utils/distances.h>
#include "utils.h"

using namespace faiss;

// --- Helper: Robust Lloyd's (Clustering for Router) ---
void simple_lloyds(int k, size_t n, int d, const float* data, std::vector<float>& out_centroids) {
    std::vector<float> centroids(k * d);
    std::mt19937 rng(12345); 
    std::uniform_int_distribution<int> dist_idx(0, n - 1);
    for(int c=0; c<k; c++) {
        int idx = dist_idx(rng);
        memcpy(centroids.data() + c*d, data + idx*d, d * sizeof(float));
    }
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
    size_t d, n_base, n_query;
    
    // We still load the RAW base vectors to calculate the "Representatives" for the router.
    // Ideally, you'd save these reps to disk too, but recalculating them takes only 0.3s.
    float* xb = fvecs_read("sift/sift_base.fvecs", &d, &n_base);
    float* xq = fvecs_read("sift/sift_query.fvecs", &d, &n_query);
    
    // NOTE: We do NOT load sift_learn.fvecs anymore. Training is done.

    std::cout << "--- LOADING PRE-TRAINED SYSTEM ---" << std::endl;
    // 1. Load the full index from disk (Instant)
    IndexPreTransform* index_opq = (IndexPreTransform*)read_index("sift_storage.index");
    
    // 2. Unpack layers to access them manually
    IndexIVFPQ* index_ivf_pq = (IndexIVFPQ*)index_opq->index;
    IndexFlatL2* quantizer = (IndexFlatL2*)index_ivf_pq->quantizer;
    VectorTransform* opq_matrix = index_opq->chain[0];

    std::cout << "System Loaded. Code Size: " << index_ivf_pq->code_size << " bytes/vec." << std::endl;

    // --- Build Novel Router ---
    std::cout << "Extracting Router Representatives..." << std::endl;
    
    // START TIMER (Router Construction Only)
    double t_router_start = elapsed();

    std::vector<float> reps;
    std::vector<long> rep_map; 
    int sub_k = 3; 

    #pragma omp parallel 
    {
        std::vector<float> local_reps;
        std::vector<long> local_map;
        #pragma omp for
        for (int i = 0; i < 1024; i++) {
            size_t list_size = index_ivf_pq->invlists->list_size(i);
            if (list_size == 0) continue;
            
            const idx_t* ids = index_ivf_pq->invlists->get_ids(i);
            std::vector<float> cluster_vecs(list_size * d);
            
            // Note: Accessing xb (raw data) here is the only "heavy" part, 
            // but it's very fast in memory (linear scan).
            for (size_t j = 0; j < list_size; j++) {
                const float* v = xb + ids[j] * d;
                for (int k = 0; k < d; k++) cluster_vecs[j * d + k] = v[k];
            }
            
            if (list_size < sub_k) {
                for(size_t j=0; j<list_size; j++) {
                    local_reps.insert(local_reps.end(), cluster_vecs.begin() + j*d, cluster_vecs.begin() + (j+1)*d);
                    local_map.push_back(i);
                }
            } else {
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
    
    std::cout << "Building Router Graph..." << std::endl;
    IndexHNSWFlat router(d, 32); 
    router.hnsw.efConstruction = 100;
    router.add(reps.size()/d, reps.data());
    
    // END TIMER
    double t_router_end = elapsed();
    std::cout << "Router Build Time: " << (t_router_end - t_router_start) << " s" << std::endl;

    // --- Search Loop ---
    std::cout << "Searching " << n_query << " queries..." << std::endl;
    router.hnsw.efSearch = 128; 

    int probe_A = 5; 
    int probe_B = 15; 
    
    std::vector<long> I_out(n_query * 10);
    double t0 = elapsed();
    
    #pragma omp parallel for
    for (size_t i = 0; i < n_query; i++) {
        // Prepare: Rotate Query
        std::vector<float> xq_rot(d);
        opq_matrix->apply_noalloc(1, xq + i*d, xq_rot.data()); 
        
        // Path A: Baseline (Rotated Space)
        float dists_base[probe_A];
        idx_t ids_base[probe_A];
        quantizer->search(1, xq_rot.data(), probe_A, dists_base, ids_base);
        
        // Path B: Novel (Original Space)
        float dists_r[probe_B];
        idx_t ids_r[probe_B];
        router.search(1, xq + i*d, probe_B, dists_r, ids_r);
        
        // Consensus
        std::set<long> clusters_to_probe;
        for(int j=0; j<probe_A; j++) if(ids_base[j] >= 0) clusters_to_probe.insert(ids_base[j]);
        for(int j=0; j<probe_B; j++) {
            if (ids_r[j] >= 0) {
                long cid = rep_map[ids_r[j]];
                if(clusters_to_probe.size() >= 12) break; 
                clusters_to_probe.insert(cid);
            }
        }
        
        // Scan with RESIDUAL RECONSTRUCTION
        std::vector<std::pair<float, long>> candidates;
        for(long cid : clusters_to_probe) {
            size_t ls = index_ivf_pq->invlists->list_size(cid);
            if (ls == 0) continue;
            const idx_t* ids = index_ivf_pq->invlists->get_ids(cid);
            const uint8_t* codes = index_ivf_pq->invlists->get_codes(cid);
            
            // 1. Get the Centroid (in Rotated Space) for this cluster
            std::vector<float> centroid(d);
            quantizer->reconstruct(cid, centroid.data());

            std::vector<float> decoded_residual(d);
            for(size_t k=0; k<ls; k++) {
                // 2. Decode the Residual
                index_ivf_pq->pq.decode(codes + k * index_ivf_pq->code_size, decoded_residual.data());
                
                // 3. Reconstruct Full Vector: Residual + Centroid
                std::vector<float> reconstructed_rot(d);
                for(int dim=0; dim<d; dim++) {
                    reconstructed_rot[dim] = decoded_residual[dim] + centroid[dim];
                }

                // 4. Compare with Rotated Query
                float dist = fvec_L2sqr(xq_rot.data(), reconstructed_rot.data(), d);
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
    std::cout << "Ultimate Method Latency: " << (t1 - t0) * 1000.0 / n_query << " ms/query" << std::endl;
    
    size_t d_gt, n_gt;
    int* gt_int = ivecs_read("sift/sift_groundtruth.ivecs", &d_gt, &n_gt);
    float recall = calc_recall(gt_int, I_out, n_query, 100, 10);
    std::cout << "Ultimate Method Recall@10: " << recall << std::endl;

    return 0;
}