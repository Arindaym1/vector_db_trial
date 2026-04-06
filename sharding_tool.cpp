#include <iostream>
#include <vector>
#include <string>
#include <sys/stat.h>
#include <faiss/IndexFlat.h>       
#include <faiss/IndexIVFPQ.h>
#include <faiss/IndexPreTransform.h> 
#include <faiss/index_io.h> 

using namespace faiss;

int main() {
    std::cout << "Loading Full Index..." << std::endl;
    // Load the monolithic index
    IndexPreTransform* full_index = (IndexPreTransform*)read_index("sift_storage.index");
    IndexIVFPQ* full_ivf = (IndexIVFPQ*)full_index->index;
    IndexFlatL2* full_quantizer = (IndexFlatL2*)full_ivf->quantizer; 
    
    int nlist = full_ivf->nlist; // 1024
    int n_shards = 4;
    int clusters_per_shard = nlist / n_shards; // 256

    std::cout << "Splitting " << nlist << " clusters into " << n_shards << " shards..." << std::endl;

    for (int s = 0; s < n_shards; s++) {
        std::cout << "Creating Shard " << s << "..." << std::endl;
        
        // 1. Create & Populate Shard Quantizer (Centroids)
        IndexFlatL2* quantizer_shard = new IndexFlatL2(full_ivf->d);
        int start_id = s * clusters_per_shard;
        std::vector<float> centroids_subset(clusters_per_shard * full_ivf->d);
        full_quantizer->reconstruct_n(start_id, clusters_per_shard, centroids_subset.data());
        quantizer_shard->add(clusters_per_shard, centroids_subset.data());

        // 2. Create Shard Index
        IndexIVFPQ* ivf_shard = new IndexIVFPQ(quantizer_shard, full_ivf->d, clusters_per_shard, full_ivf->code_size, 8);
        
        // --- CRITICAL FIX: COPY PQ CODEBOOKS ---
        // This copies the trained compression tables so the shard can decode the data.
        ivf_shard->pq = full_ivf->pq; 
        ivf_shard->is_trained = true; // Mark as trained
        // ---------------------------------------

        // 3. Copy Inverted Lists (The Data)
        int end_id = (s + 1) * clusters_per_shard;
        for (int i = start_id; i < end_id; i++) {
            int relative_id = i - start_id;
            size_t list_size = full_ivf->invlists->list_size(i);
            const idx_t* ids = full_ivf->invlists->get_ids(i);
            const uint8_t* codes = full_ivf->invlists->get_codes(i);
            ivf_shard->invlists->add_entries(relative_id, list_size, ids, codes);
        }

        // 4. Wrap in PreTransform (OPQ)
        IndexPreTransform* shard_wrapper = new IndexPreTransform(ivf_shard);
        VectorTransform* original_opq = full_index->chain[0];
        shard_wrapper->prepend_transform(original_opq);

        // 5. Save
        std::string filename = "shard_" + std::to_string(s) + ".index";
        write_index(shard_wrapper, filename.c_str());
        std::cout << "Saved " << filename << " (Centroids: " << quantizer_shard->ntotal << ")" << std::endl;
    }
    
    std::cout << "Sharding Complete." << std::endl;
    return 0;
}