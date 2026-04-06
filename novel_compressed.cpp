#include <iostream>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <set> // Added for std::set
#include <omp.h>
#include <faiss/IndexIVFPQ.h>
#include <faiss/IndexFlat.h> 
#include <faiss/IndexHNSW.h>
#include <faiss/utils/distances.h>
#include "utils.h"

using namespace faiss;

// --- Helper: Calculate MSE ---
double calc_mse(size_t n, int d, const float* original, const float* reconstructed) {
    double error = 0.0;
    for (size_t i = 0; i < n * d; i++) {
        double diff = original[i] - reconstructed[i];
        error += diff * diff;
    }
    return error / n;
}

// --- Helper: Robust Lloyd's ---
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
    size_t d, n_base, n_query, n_learn;
    float* xb = fvecs_read("sift/sift_base.fvecs", &d, &n_base);
    float* xq = fvecs_read("sift/sift_query.fvecs", &d, &n_query);
    float* xt = fvecs_read("sift/sift_learn.fvecs", &d, &n_learn); 

    int nlist = 1024;
    int m = 8;     
    int nbits = 8; 

    std::cout << "Building Hybrid System (Float Router + PQ Storage)..." << std::endl;
    
    // 1. Build Compressed Storage (IVF-PQ)
    IndexFlatL2 quantizer(d);
    IndexIVFPQ index_ivf_pq(&quantizer, d, nlist, m, nbits);
    index_ivf_pq.make_direct_map(true); 

    std::cout << "Training PQ..." << std::endl;
    index_ivf_pq.train(n_learn, xt);
    std::cout << "Adding Data to PQ..." << std::endl;
    index_ivf_pq.add(n_base, xb);

    // 2. MSE
    std::vector<float> reconstructed(100 * d);
    for(int i=0; i<100; i++) index_ivf_pq.reconstruct(i, reconstructed.data() + i*d);
    std::cout << "Reconstruction Error (MSE): " << calc_mse(100, d, xb, reconstructed.data()) << std::endl;

    // 3. Extract Representatives
    std::cout << "Extracting Router Representatives..." << std::endl;
    std::vector<float> reps;
    std::vector<long> rep_map; 
    int sub_k = 3; 

    #pragma omp parallel 
    {
        std::vector<float> local_reps;
        std::vector<long> local_map;
        #pragma omp for
        for (int i = 0; i < 1024; i++) {
            size_t list_size = index_ivf_pq.invlists->list_size(i);
            if (list_size == 0) continue;
            
            const idx_t* ids = index_ivf_pq.invlists->get_ids(i);
            std::vector<float> cluster_vecs(list_size * d);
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
    
    // 4. Build Router
    std::cout << "Building Router..." << std::endl;
    IndexHNSWFlat router(d, 32); 
    router.hnsw.efConstruction = 100;
    router.add(reps.size()/d, reps.data());
    
    // 5. Search (Fair Benchmark: nprobe ~ 10)
    std::cout << "Searching..." << std::endl;
    router.hnsw.efSearch = 128; 

    // CONFIG: Match bench_ivfpq workload
    int probe_A = 5; // Top 5 from Baseline
    int probe_B = 15; // Top 15 from Router (filtering down to unique clusters)
    
    std::vector<long> I_out(n_query * 10);
    double t0 = elapsed();
    
    #pragma omp parallel for
    for (size_t i = 0; i < n_query; i++) {
        // --- Path A: Baseline (Top 5) ---
        float dists_base[probe_A];
        idx_t ids_base[probe_A];
        quantizer.search(1, xq + i*d, probe_A, dists_base, ids_base);
        
        // --- Path B: Novel (Top 15 Router -> Unique Clusters) ---
        float dists_r[probe_B];
        idx_t ids_r[probe_B];
        router.search(1, xq + i*d, probe_B, dists_r, ids_r);
        
        // --- Consensus (Union of Sets) ---
        std::set<long> clusters_to_probe;
        
        // Add Baseline Clusters
        for(int j=0; j<probe_A; j++) {
            if(ids_base[j] >= 0) clusters_to_probe.insert(ids_base[j]);
        }
        
        // Add Router Clusters (Until we hit roughly 10 total probes or run out)
        for(int j=0; j<probe_B; j++) {
            if (ids_r[j] >= 0) {
                long cid = rep_map[ids_r[j]];
                if(clusters_to_probe.size() >= 10) break; // Limit total work
                clusters_to_probe.insert(cid);
            }
        }
        
        // --- Scan ---
        std::vector<std::pair<float, long>> candidates;
        for(long cid : clusters_to_probe) {
            size_t ls = index_ivf_pq.invlists->list_size(cid);
            if (ls == 0) continue;
            const idx_t* ids = index_ivf_pq.invlists->get_ids(cid);
            const uint8_t* codes = index_ivf_pq.invlists->get_codes(cid);
            
            std::vector<float> decoded(d);
            for(size_t k=0; k<ls; k++) {
                index_ivf_pq.pq.decode(codes + k * index_ivf_pq.code_size, decoded.data());
                float dist = fvec_L2sqr(xq + i*d, decoded.data(), d);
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
    std::cout << "Novel Compressed Latency: " << (t1 - t0) * 1000.0 / n_query << " ms/query" << std::endl;
    
    size_t d_gt, n_gt;
    int* gt_int = ivecs_read("sift/sift_groundtruth.ivecs", &d_gt, &n_gt);
    float recall = calc_recall(gt_int, I_out, n_query, 100, 10);
    std::cout << "Novel Compressed Recall@10: " << recall << std::endl;

    return 0;
}