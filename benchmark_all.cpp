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
#include <faiss/index_io.h> 
#include <faiss/utils/distances.h>
#include "utils.h"

using namespace faiss;

// --- Lloyd's Helper for Novel Method ---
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

// --- Helper: Scan Clusters (Used by ALL Algos) ---
void scan_clusters(
    const IndexIVFPQ* index_ivf, 
    const IndexFlatL2* quantizer, 
    size_t d, 
    const std::vector<float>& xq_rot, 
    const std::vector<long>& clusters, 
    std::vector<long>& I_out,
    int query_idx) 
{
    std::vector<std::pair<float, long>> candidates;
    
    for(long cid : clusters) {
        size_t ls = index_ivf->invlists->list_size(cid);
        if (ls == 0) continue;
        const idx_t* ids = index_ivf->invlists->get_ids(cid);
        const uint8_t* codes = index_ivf->invlists->get_codes(cid);
        
        std::vector<float> centroid(d);
        quantizer->reconstruct(cid, centroid.data());
        std::vector<float> decoded_residual(d);
        std::vector<float> reconstructed(d);

        for(size_t k=0; k<ls; k++) {
            index_ivf->pq.decode(codes + k * index_ivf->code_size, decoded_residual.data());
            for(int dim=0; dim<d; dim++) reconstructed[dim] = decoded_residual[dim] + centroid[dim];
            float dist = fvec_L2sqr(xq_rot.data(), reconstructed.data(), d);
            candidates.push_back({dist, ids[k]});
        }
    }
    std::sort(candidates.begin(), candidates.end());
    for(int k=0; k<10; k++) {
        if(k < candidates.size()) I_out[query_idx*10 + k] = candidates[k].second;
        else I_out[query_idx*10 + k] = -1;
    }
}

int main() {
    size_t d, n_query, n_base;
    float* xq = fvecs_read("sift/sift_query.fvecs", &d, &n_query);
    float* xb = fvecs_read("sift/sift_base.fvecs", &d, &n_base); 
    size_t d_gt, n_gt;
    int* gt_int = ivecs_read("sift/sift_groundtruth.ivecs", &d_gt, &n_gt);

    std::cout << "--- LOADING STORAGE ---" << std::endl;
    IndexPreTransform* index_opq = (IndexPreTransform*)read_index("sift_storage.index");
    IndexIVFPQ* index_ivf = (IndexIVFPQ*)index_opq->index;
    IndexFlatL2* quantizer = (IndexFlatL2*)index_ivf->quantizer;
    VectorTransform* opq_matrix = index_opq->chain[0];
    
    std::cout << "Storage Loaded. Compression: " << index_ivf->code_size << " bytes/vec." << std::endl;

    // --- SETUP: BUILD ROUTERS ---
    
    // 1. HNSW Router (Simulation of DiskANN/Graph-Routing)
    std::cout << "\nBuilding HNSW Router (for Algo 2)..." << std::endl;
    
    double t_build_hnsw_start = elapsed(); // START TIMER
    
    std::vector<float> centroids(1024 * d);
    quantizer->reconstruct_n(0, 1024, centroids.data());
    IndexHNSWFlat hnsw_router(d, 32);
    hnsw_router.add(1024, centroids.data());
    
    double t_build_hnsw_end = elapsed(); // END TIMER
    std::cout << "HNSW Router Build Time: " << (t_build_hnsw_end - t_build_hnsw_start) << " s" << std::endl;


    // 2. Novel Router (Your Density Method)
    std::cout << "\nBuilding Novel Router (for Algo 3)..." << std::endl;
    
    double t_build_novel_start = elapsed(); // START TIMER
    
    std::vector<float> reps;
    std::vector<long> rep_map; 
    #pragma omp parallel 
    {
        std::vector<float> local_reps;
        std::vector<long> local_map;
        #pragma omp for
        for (int i = 0; i < 1024; i++) {
            size_t ls = index_ivf->invlists->list_size(i);
            if (ls == 0) continue;
            const idx_t* ids = index_ivf->invlists->get_ids(i);
            std::vector<float> cluster_vecs(ls * d);
            for (size_t j = 0; j < ls; j++) {
                const float* v = xb + ids[j] * d;
                for (int k = 0; k < d; k++) cluster_vecs[j * d + k] = v[k];
            }
            int sub_k = 3;
            if (ls < sub_k) {
                for(size_t j=0; j<ls; j++) {
                    local_reps.insert(local_reps.end(), cluster_vecs.begin() + j*d, cluster_vecs.begin() + (j+1)*d);
                    local_map.push_back(i);
                }
            } else {
                std::vector<float> sub_centroids;
                simple_lloyds(sub_k, ls, d, cluster_vecs.data(), sub_centroids);
                for(int k=0; k<sub_k; k++) {
                    local_reps.insert(local_reps.end(), sub_centroids.begin() + k*d, sub_centroids.begin() + (k+1)*d);
                    local_map.push_back(i);
                }
            }
        }
        #pragma omp critical
        { reps.insert(reps.end(), local_reps.begin(), local_reps.end()); rep_map.insert(rep_map.end(), local_map.begin(), local_map.end()); }
    }
    IndexHNSWFlat novel_router(d, 32);
    novel_router.add(reps.size()/d, reps.data());
    
    double t_build_novel_end = elapsed(); // END TIMER
    std::cout << "Novel Router Build Time: " << (t_build_novel_end - t_build_novel_start) << " s" << std::endl;


    // ==========================================
    // BENCHMARK LOOP
    // ==========================================
    int nprobe = 12; 

    // --- ALGO 1: BASELINE IVF ---
    std::cout << "\n>>> RUNNING BASELINE IVF..." << std::endl;
    std::vector<long> I_base(n_query * 10);
    double t0 = elapsed();
    #pragma omp parallel for
    for(int i=0; i<n_query; i++) {
        std::vector<float> xq_rot(d);
        opq_matrix->apply_noalloc(1, xq + i*d, xq_rot.data());
        
        float dists[nprobe]; idx_t ids[nprobe];
        quantizer->search(1, xq_rot.data(), nprobe, dists, ids);
        
        std::vector<long> targets;
        for(int j=0; j<nprobe; j++) if(ids[j]>=0) targets.push_back(ids[j]);
        scan_clusters(index_ivf, quantizer, d, xq_rot, targets, I_base, i);
    }
    double t1 = elapsed();
    std::cout << "Baseline Recall: " << calc_recall(gt_int, I_base, n_query, 100, 10) << std::endl;
    std::cout << "Baseline Run Time:   " << (t1 - t0) * 1000.0 / n_query << " ms/query" << std::endl;

    // --- ALGO 2: HNSW-ROUTING ---
    std::cout << "\n>>> RUNNING HNSW-ROUTING..." << std::endl;
    std::vector<long> I_hnsw(n_query * 10);
    t0 = elapsed();
    #pragma omp parallel for
    for(int i=0; i<n_query; i++) {
        std::vector<float> xq_rot(d);
        opq_matrix->apply_noalloc(1, xq + i*d, xq_rot.data());
        
        float dists[nprobe]; idx_t ids[nprobe];
        hnsw_router.search(1, xq_rot.data(), nprobe, dists, ids);
        
        std::vector<long> targets;
        for(int j=0; j<nprobe; j++) if(ids[j]>=0) targets.push_back(ids[j]);
        scan_clusters(index_ivf, quantizer, d, xq_rot, targets, I_hnsw, i);
    }
    t1 = elapsed();
    std::cout << "HNSW-Route Recall: " << calc_recall(gt_int, I_hnsw, n_query, 100, 10) << std::endl;
    std::cout << "HNSW-Route Run Time:   " << (t1 - t0) * 1000.0 / n_query << " ms/query" << std::endl;

    // --- ALGO 3: NOVEL HYBRID ---
    std::cout << "\n>>> RUNNING NOVEL HYBRID..." << std::endl;
    std::vector<long> I_novel(n_query * 10);
    t0 = elapsed();
    int probe_A = 4; // Split budget
    int probe_B = 10;
    
    #pragma omp parallel for
    for(int i=0; i<n_query; i++) {
        std::vector<float> xq_rot(d);
        opq_matrix->apply_noalloc(1, xq + i*d, xq_rot.data());

        float dists_a[probe_A]; idx_t ids_a[probe_A];
        quantizer->search(1, xq_rot.data(), probe_A, dists_a, ids_a);
        
        float dists_b[probe_B]; idx_t ids_b[probe_B];
        novel_router.search(1, xq + i*d, probe_B, dists_b, ids_b);

        std::set<long> unique_targets;
        for(int j=0; j<probe_A; j++) if(ids_a[j]>=0) unique_targets.insert(ids_a[j]);
        for(int j=0; j<probe_B; j++) {
            if(ids_b[j]>=0) {
                unique_targets.insert(rep_map[ids_b[j]]);
                if(unique_targets.size() >= nprobe) break; 
            }
        }
        
        std::vector<long> targets(unique_targets.begin(), unique_targets.end());
        scan_clusters(index_ivf, quantizer, d, xq_rot, targets, I_novel, i);
    }
    t1 = elapsed();
    std::cout << "Novel Recall:      " << calc_recall(gt_int, I_novel, n_query, 100, 10) << std::endl;
    std::cout << "Novel Run Time:        " << (t1 - t0) * 1000.0 / n_query << " ms/query" << std::endl;

    return 0;
}