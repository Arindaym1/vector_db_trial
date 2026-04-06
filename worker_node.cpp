#include <iostream>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <set>
#include <omp.h>
#include <chrono>

// FAISS Headers
#include <faiss/IndexIVFPQ.h>
#include <faiss/IndexFlat.h> 
#include <faiss/IndexHNSW.h>
#include <faiss/IndexPreTransform.h> 
#include <faiss/VectorTransform.h>
#include <faiss/index_io.h> 
#include <faiss/utils/distances.h>
#include "utils.h"

// gRPC Headers
#include <grpcpp/grpcpp.h>
#include "vector_search.grpc.pb.h"

using grpc::Server;
using grpc::ServerBuilder;
using grpc::ServerContext;
using grpc::Status;
using vectorsearch::SearchRequest;
using vectorsearch::SearchResponse;
using vectorsearch::Neighbor;
using vectorsearch::VectorSearchService;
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

// --- gRPC Service Implementation ---
class VectorSearchServiceImpl final : public VectorSearchService::Service {
private:
    size_t d = 128;
    IndexPreTransform* index_opq;
    IndexIVFPQ* index_ivf_pq;
    IndexFlatL2* quantizer;
    VectorTransform* opq_matrix;
    IndexHNSWFlat* router;
    std::vector<long> rep_map;

public:
    // CONSTRUCTOR: Load Data and Build Router Once on Startup
    VectorSearchServiceImpl(const std::string& index_path, const std::string& base_data_path) {
        std::cout << "--- WORKER NODE STARTING ---" << std::endl;
        
        size_t n_base;
        float* xb = fvecs_read(base_data_path.c_str(), &d, &n_base);

        std::cout << "Loading Storage Index..." << std::endl;
        index_opq = (IndexPreTransform*)read_index(index_path.c_str());
        index_ivf_pq = (IndexIVFPQ*)index_opq->index;
        quantizer = (IndexFlatL2*)index_ivf_pq->quantizer;
        opq_matrix = index_opq->chain[0];

        std::cout << "Extracting Router Representatives..." << std::endl;
        std::vector<float> reps;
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
        router = new IndexHNSWFlat(d, 32); 
        router->hnsw.efConstruction = 100;
        router->add(reps.size()/d, reps.data());
        router->hnsw.efSearch = 128; 

        delete[] xb; // Free raw base vectors from RAM, we only need the index now
        std::cout << "--- WORKER NODE READY TO RECEIVE QUERIES ---" << std::endl;
    }

    // DESTROYER: Cleanup
    ~VectorSearchServiceImpl() {
        delete router;
        delete index_opq;
    }

    // RPC METHOD: Executed every time a query arrives from the Coordinator
    Status Search(ServerContext* context, const SearchRequest* request, SearchResponse* response) override {
        auto start_time = std::chrono::high_resolution_clock::now();

        int num_queries = request->num_queries();
        int top_k = request->top_k();
        const float* xq = request->query_vectors().data();

        int probe_A = 5; 
        int probe_B = 15; 
        
        // Pre-allocate thread-safe storage for the results
        std::vector<std::pair<float, long>> all_candidates(num_queries * top_k, {1e30f, -1});

        // IGNITE OPENMP FOR THE BATCH!
        #pragma omp parallel for
        for (size_t i = 0; i < num_queries; i++) {
            std::vector<float> xq_rot(d);
            opq_matrix->apply_noalloc(1, xq + i*d, xq_rot.data()); 
            
            float dists_base[probe_A]; idx_t ids_base[probe_A];
            quantizer->search(1, xq_rot.data(), probe_A, dists_base, ids_base);
            
            float dists_r[probe_B]; idx_t ids_r[probe_B];
            router->search(1, xq + i*d, probe_B, dists_r, ids_r);
            
            std::set<long> clusters_to_probe;
            for(int j=0; j<probe_A; j++) if(ids_base[j] >= 0) clusters_to_probe.insert(ids_base[j]);
            for(int j=0; j<probe_B; j++) {
                if (ids_r[j] >= 0) {
                    long cid = rep_map[ids_r[j]];
                    if(clusters_to_probe.size() >= 12) break; 
                    clusters_to_probe.insert(cid);
                }
            }
            
            std::vector<std::pair<float, long>> candidates;
            for(long cid : clusters_to_probe) {
                size_t ls = index_ivf_pq->invlists->list_size(cid);
                if (ls == 0) continue;
                const idx_t* ids = index_ivf_pq->invlists->get_ids(cid);
                const uint8_t* codes = index_ivf_pq->invlists->get_codes(cid);
                
                std::vector<float> centroid(d);
                quantizer->reconstruct(cid, centroid.data());
                std::vector<float> decoded_residual(d);
                
                for(size_t k=0; k<ls; k++) {
                    index_ivf_pq->pq.decode(codes + k * index_ivf_pq->code_size, decoded_residual.data());
                    std::vector<float> reconstructed_rot(d);
                    for(int dim=0; dim<d; dim++) {
                        reconstructed_rot[dim] = decoded_residual[dim] + centroid[dim];
                    }
                    float dist = fvec_L2sqr(xq_rot.data(), reconstructed_rot.data(), d);
                    candidates.push_back({dist, ids[k]});
                }
            }
            
            std::sort(candidates.begin(), candidates.end());
            for(int k = 0; k < top_k; k++) {
                if (k < candidates.size()) all_candidates[i * top_k + k] = candidates[k];
            }
        }

        // Sequential push to Protobuf (gRPC arrays aren't thread-safe)
        for(size_t i = 0; i < all_candidates.size(); i++) {
            Neighbor* n = response->add_neighbors();
            n->set_distance(all_candidates[i].first);
            n->set_id(all_candidates[i].second);
        }

        auto end_time = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> elapsed = end_time - start_time;
        response->set_worker_latency_ms(elapsed.count());

        std::cout << "[Telemetry] Batched " << num_queries << " Queries processed in " 
                  << elapsed.count() << " ms. (Avg: " << elapsed.count() / num_queries << " ms/query)" << std::endl;

        return Status::OK;
    }
};

void RunServer(const std::string& port) {
    std::string server_address("0.0.0.0:" + port); 
    VectorSearchServiceImpl service("sift_storage.index", "sift/sift_base.fvecs");

    ServerBuilder builder;
    builder.SetMaxReceiveMessageSize(-1); // NEW: Allow unlimited batch sizes!
    builder.AddListeningPort(server_address, grpc::InsecureServerCredentials());
    builder.RegisterService(&service);
    
    std::unique_ptr<Server> server(builder.BuildAndStart());
    std::cout << "Server listening on " << server_address << std::endl;
    server->Wait();
}

int main(int argc, char** argv) {
    std::string port = "50051"; // Default port
    if (argc > 1) {
        port = argv[1]; // Override with the port you type in the terminal
    }
    RunServer(port);
    return 0;
}