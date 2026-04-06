#include <iostream>
#include <vector>
#include <map>
#include <algorithm>
#include <thread>
#include <chrono> 
#include <random>
#include <omp.h>
#include <mutex> // Added missing mutex include
#include <faiss/IndexIVFPQ.h>
#include <faiss/IndexFlat.h> 
#include <faiss/IndexHNSW.h>
#include <faiss/IndexPreTransform.h> 
#include <faiss/index_io.h> 
#include <faiss/utils/distances.h>
#include "utils.h"

using namespace faiss;

// --- WORKER NODE ---
struct WorkerNode {
    int id;
    bool is_alive;
    int cluster_start;
    int cluster_end;
    IndexPreTransform* index_wrapper;
    IndexIVFPQ* index_ivf;
    IndexFlatL2* quantizer;

    WorkerNode(int id, int start, int end, std::string filename) : id(id), cluster_start(start), cluster_end(end) {
        index_wrapper = (IndexPreTransform*)read_index(filename.c_str());
        index_ivf = (IndexIVFPQ*)index_wrapper->index;
        quantizer = (IndexFlatL2*)index_ivf->quantizer; 
        is_alive = true;
    }

    void search_shard(const std::vector<float>& xq_rot, const std::vector<long>& local_clusters, 
                      std::vector<float>& distances, std::vector<long>& labels, int k) {
        if (!is_alive) return; 

        size_t d = index_ivf->d;
        std::vector<std::pair<float, long>> candidates;

        for(long cid : local_clusters) {
            int relative_cid = cid - cluster_start;
            if(relative_cid < 0 || relative_cid >= (cluster_end - cluster_start)) continue;

            size_t ls = index_ivf->invlists->list_size(relative_cid);
            if (ls == 0) continue;
            
            const idx_t* ids = index_ivf->invlists->get_ids(relative_cid);
            const uint8_t* codes = index_ivf->invlists->get_codes(relative_cid);
            
            std::vector<float> centroid(d);
            quantizer->reconstruct(relative_cid, centroid.data());
            std::vector<float> decoded_residual(d);
            std::vector<float> reconstructed(d);

            for(size_t j=0; j<ls; j++) {
                index_ivf->pq.decode(codes + j * index_ivf->code_size, decoded_residual.data());
                for(int dim=0; dim<d; dim++) reconstructed[dim] = decoded_residual[dim] + centroid[dim];
                float dist = fvec_L2sqr(xq_rot.data(), reconstructed.data(), d);
                candidates.push_back({dist, ids[j]});
            }
        }
        
        std::sort(candidates.begin(), candidates.end());
        for(int i=0; i<std::min((int)candidates.size(), k); i++) {
            distances.push_back(candidates[i].first);
            labels.push_back(candidates[i].second);
        }
    }
};

// --- COORDINATOR ---
class DistributedCoordinator {
    std::vector<WorkerNode*> workers;
    IndexHNSWFlat* global_router;
    std::vector<long> global_rep_map; 
    int d;

public:
    DistributedCoordinator(int d) : d(d) {}

    void register_worker(WorkerNode* w) { workers.push_back(w); }

    void set_router(IndexHNSWFlat* r, std::vector<long> map) {
        global_router = r;
        global_rep_map = map;
    }

    void execute_query_bench(const float* xq_raw, const float* xq_rot, 
                             long* I_out, int k_out) {
        
        // A. ROUTING
        int probe_B = 15;
        float dists_r[probe_B]; idx_t ids_r[probe_B];
        
        // FIX: Search Router with ROTATED query because Router was built on ROTATED centroids
        global_router->search(1, xq_rot, probe_B, dists_r, ids_r);

        std::set<long> target_clusters;
        for(int i=0; i<probe_B; i++) {
            if(ids_r[i] >= 0) target_clusters.insert(global_rep_map[ids_r[i]]);
        }

        // B. DISPATCH
        std::map<int, std::vector<long>> shard_requests;
        for(long cid : target_clusters) {
            int target_shard = cid / 256; 
            shard_requests[target_shard].push_back(cid);
        }

        // C. PARALLEL EXECUTION
        std::vector<std::pair<float, long>> global_candidates;
        std::mutex res_mutex;

        #pragma omp parallel 
        {
            #pragma omp single
            {
                for(auto const& [shard_id, clusters] : shard_requests) {
                    #pragma omp task
                    {
                        std::vector<float> res_d; std::vector<long> res_i;
                        workers[shard_id]->search_shard({xq_rot, xq_rot + d}, clusters, res_d, res_i, k_out);
                        
                        {
                            std::lock_guard<std::mutex> lock(res_mutex);
                            for(size_t i=0; i<res_d.size(); i++) {
                                global_candidates.push_back({res_d[i], res_i[i]});
                            }
                        }
                    }
                }
            }
        }

        // D. FINAL MERGE
        std::sort(global_candidates.begin(), global_candidates.end());
        for(int i=0; i<k_out; i++) {
            if(i < global_candidates.size()) I_out[i] = global_candidates[i].second;
            else I_out[i] = -1;
        }
    }
};

int main() {
    size_t d, n_query, n_base;
    float* xq = fvecs_read("sift/sift_query.fvecs", &d, &n_query);
    size_t d_gt, n_gt;
    int* gt_int = ivecs_read("sift/sift_groundtruth.ivecs", &d_gt, &n_gt);

    std::cout << "--- BOOTING CLUSTER ---" << std::endl;
    DistributedCoordinator coord(d);
    std::vector<WorkerNode*> nodes;
    for(int i=0; i<4; i++) {
        std::string fname = "shard_" + std::to_string(i) + ".index";
        nodes.push_back(new WorkerNode(i, i*256, (i+1)*256, fname));
        coord.register_worker(nodes.back());
    }

    IndexPreTransform* tmp = (IndexPreTransform*)read_index("sift_storage.index");
    IndexIVFPQ* full_ivf = (IndexIVFPQ*)tmp->index;
    VectorTransform* opq = tmp->chain[0];

    std::cout << "Building Global Router (on Rotated Centroids)..." << std::endl;
    std::vector<float> centroids(1024 * d);
    IndexFlatL2* q = (IndexFlatL2*)full_ivf->quantizer;
    q->reconstruct_n(0, 1024, centroids.data());
    
    IndexHNSWFlat* router = new IndexHNSWFlat(d, 32);
    router->add(1024, centroids.data());
    std::vector<long> rep_map(1024);
    for(int i=0;i<1024;i++) rep_map[i] = i;
    
    coord.set_router(router, rep_map);

    std::cout << "\n>>> STARTING DISTRIBUTED BENCHMARK (10k queries)..." << std::endl;
    
    int k = 10;
    std::vector<long> I_final(n_query * k);
    
    double t0 = elapsed();
    
    for(int i=0; i<n_query; i++) {
        std::vector<float> xq_rot(d);
        opq->apply_noalloc(1, xq + i*d, xq_rot.data());
        
        // Note: xq_raw is ignored by execute_query_bench now, 
        // we use xq_rot for both routing and searching to match coordinate systems.
        coord.execute_query_bench(xq + i*d, xq_rot.data(), 
                                  I_final.data() + i*k, k);
        
        if (i % 1000 == 0) std::cout << "Processed " << i << " queries..." << std::endl;
    }
    
    double t1 = elapsed();
    
    float recall = calc_recall(gt_int, I_final, n_query, 100, 10);
    double latency = (t1 - t0) * 1000.0 / n_query;

    std::cout << "\n========================================" << std::endl;
    std::cout << "DISTRIBUTED SYSTEM RESULTS" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "Nodes:      4 Shards" << std::endl;
    std::cout << "Recall@10:  " << recall * 100.0 << " %" << std::endl;
    std::cout << "Latency:    " << latency << " ms/query" << std::endl;
    std::cout << "Throughput: " << 1000.0 / latency << " QPS" << std::endl;
    std::cout << "========================================" << std::endl;

    return 0;
}