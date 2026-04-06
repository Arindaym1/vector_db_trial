#include <iostream>
#include <vector>
#include <faiss/IndexIVFPQ.h>
#include <faiss/IndexFlat.h> 
#include <faiss/IndexPreTransform.h> 
#include <faiss/index_io.h> 
#include "utils.h"

using namespace faiss;

int main() {
    size_t d, n_base, n_learn;
    float* xb = fvecs_read("sift/sift_base.fvecs", &d, &n_base);
    float* xt = fvecs_read("sift/sift_learn.fvecs", &d, &n_learn);

    // --- CONFIGURATION ---
    int nlist = 1024;
    int m = 32;        // 16x Compression (High Quality)
    int nbits = 8; 

    std::cout << "--- STEP 1: TRAINING ---" << std::endl;
    // 1. Setup OPQ + IVF-PQ
    IndexFlatL2 quantizer(d); 
    IndexIVFPQ index_ivf_pq(&quantizer, d, nlist, m, nbits);
    
    // OPQ Matrix (The Aligner)
    OPQMatrix opq_matrix(d, m); 
    opq_matrix.niter = 20; 
    opq_matrix.verbose = true;

    // Wrap in PreTransform
    IndexPreTransform index_opq(&index_ivf_pq);
    index_opq.prepend_transform(&opq_matrix);

    std::cout << "Training OPQ & PQ..." << std::endl;
    index_opq.train(n_learn, xt);
    
    std::cout << "--- STEP 2: INDEXING ---" << std::endl;
    std::cout << "Adding 1M vectors..." << std::endl;
    index_opq.add(n_base, xb);

    // --- STEP 3: SAVING ---
    std::cout << "--- STEP 3: SAVING TO DISK ---" << std::endl;
    write_index(&index_opq, "sift_storage.index");
    std::cout << "Success! Saved 'sift_storage.index' (" << m << " bytes/vec)" << std::endl;

    delete[] xb; delete[] xt;
    return 0;
}