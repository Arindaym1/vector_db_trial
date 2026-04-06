#include <iostream>
#include <vector>
#include <string>
#include <queue>
#include <thread>
#include <future>
#include <chrono>

#include <faiss/index_io.h> 
#include "utils.h" 

#include <grpcpp/grpcpp.h>
#include "vector_search.grpc.pb.h"

using grpc::Channel;
using grpc::ClientContext;
using grpc::Status;
using vectorsearch::SearchRequest;
using vectorsearch::SearchResponse;
using vectorsearch::VectorSearchService;

struct GlobalNeighbor {
    int64_t id;
    float distance;
    bool operator<(const GlobalNeighbor& other) const {
        return distance < other.distance; 
    }
};

class CoordinatorNode {
private:
    std::vector<std::unique_ptr<VectorSearchService::Stub>> stubs_;

public:
    CoordinatorNode(const std::vector<std::string>& worker_addresses) {
        grpc::ChannelArguments ch_args;
        ch_args.SetMaxReceiveMessageSize(-1); // Allow large batch responses

        for (const auto& addr : worker_addresses) {
            stubs_.push_back(VectorSearchService::NewStub(
                grpc::CreateCustomChannel(addr, grpc::InsecureChannelCredentials(), ch_args)));
        }
    }

    std::pair<std::vector<long>, double> SearchGlobalBatched(const float* xq, size_t num_queries, size_t d, int top_k) {
        SearchRequest request;
        request.set_num_queries(num_queries);
        request.set_top_k(top_k);
        
        // Pack all 1.28 million floats into one message
        for (size_t i = 0; i < num_queries * d; i++) {
            request.add_query_vectors(xq[i]); // Plural!
        }

        std::vector<std::future<SearchResponse>> futures;

        // SCATTER BATCH
        for (auto& stub : stubs_) {
            futures.push_back(std::async(std::launch::async, [&stub, &request]() {
                SearchResponse response;
                ClientContext context;
                context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(60)); 
                Status status = stub->Search(&context, request, &response);
                if (!status.ok()) {
                    std::cerr << "RPC failed: " << status.error_message() << std::endl;
                }
                return response;
            }));
        }

        // GATHER BATCH
        std::vector<SearchResponse> responses;
        double max_worker_latency = 0.0;
        for (auto& f : futures) {
            SearchResponse resp = f.get();
            responses.push_back(resp);
            if (resp.worker_latency_ms() > max_worker_latency) {
                max_worker_latency = resp.worker_latency_ms();
            }
        }

        // MERGE BATCHED RESULTS
        std::vector<long> final_I_out(num_queries * top_k, -1);
        
        #pragma omp parallel for
        for (size_t i = 0; i < num_queries; i++) {
            std::priority_queue<GlobalNeighbor> heap;
            for (const auto& resp : responses) {
                for (int k = 0; k < top_k; k++) {
                    int idx = i * top_k + k;
                    const auto& n = resp.neighbors(idx);
                    if (n.id() != -1) {
                        heap.push({n.id(), n.distance()});
                        if (heap.size() > top_k) heap.pop();
                    }
                }
            }
            
            std::vector<GlobalNeighbor> merged(heap.size());
            for(int j = heap.size() - 1; j >= 0; j--) {
                merged[j] = heap.top(); 
                heap.pop();
            }
            for(int j = 0; j < top_k; j++) {
                if (j < merged.size()) final_I_out[i * top_k + j] = merged[j].id;
            }
        }

        return {final_I_out, max_worker_latency};
    }
};

int main() {
    std::vector<std::string> workers = {"localhost:50051", "localhost:50052"};
    CoordinatorNode coordinator(workers);

    std::cout << "--- LOADING QUERIES AND GROUND TRUTH ---" << std::endl;
    size_t d = 128, n_query, d_gt, n_gt;
    float* xq = fvecs_read("sift/sift_query.fvecs", &d, &n_query);
    int* gt_int = ivecs_read("sift/sift_groundtruth.ivecs", &d_gt, &n_gt);

    std::cout << "Coordinator ready. Sending ONE MASSIVE BATCH of " << n_query << " queries..." << std::endl;

    auto start = std::chrono::high_resolution_clock::now();
    
    // THE MAGIC HAPPENS HERE: ONE CALL!
    auto result_pair = coordinator.SearchGlobalBatched(xq, n_query, d, 10);
    std::vector<long> I_out = result_pair.first;
    double total_compute_ms = result_pair.second; 

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> total_elapsed = end - start;

    double avg_e2e_latency = total_elapsed.count() / n_query;
    double avg_compute_latency = total_compute_ms / n_query;
    double avg_network_overhead = avg_e2e_latency - avg_compute_latency;

    std::cout << "\n=========================================" << std::endl;
    std::cout << "[TELEMETRY PROOF]" << std::endl;
    std::cout << "1. Algorithmic Search Time : " << avg_compute_latency << " ms/query" << std::endl;
    std::cout << "2. Network/Socket Overhead : " << avg_network_overhead << " ms/query" << std::endl;
    std::cout << "-----------------------------------------" << std::endl;
    std::cout << "TOTAL End-to-End Latency   : " << avg_e2e_latency << " ms/query" << std::endl;
    std::cout << "=========================================" << std::endl;
    
    float recall = calc_recall(gt_int, I_out, n_query, 100, 10);
    std::cout << "Global Distributed Recall@10: " << recall << std::endl;

    delete[] xq;
    delete[] gt_int;
    return 0;
}