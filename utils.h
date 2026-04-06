#ifndef UTILS_H
#define UTILS_H

#include <iostream>
#include <fstream>
#include <vector>
#include <set>
#include <sys/time.h>
#include <faiss/Index.h>

// Load .fvecs file (Float vectors)
float* fvecs_read(const char* fname, size_t* d_out, size_t* n_out) {
    std::ifstream f(fname, std::ios::binary);
    if (!f.is_open()) {
        std::cerr << "Error: could not open " << fname << std::endl;
        exit(1);
    }
    int d;
    f.read((char*)&d, 4);
    if (f.eof()) return nullptr;
    f.seekg(0, std::ios::end);
    size_t n = f.tellg() / (4 * (d + 1));
    f.seekg(0, std::ios::beg);
    float* x = new float[n * d];
    *d_out = d;
    *n_out = n;
    for (size_t i = 0; i < n; i++) {
        int temp_d;
        f.read((char*)&temp_d, 4);
        f.read((char*)(x + i * d), d * 4);
    }
    return x;
}

// Load .ivecs file (Integer vectors - for Ground Truth)
int* ivecs_read(const char* fname, size_t* d_out, size_t* n_out) {
    std::ifstream f(fname, std::ios::binary);
    if (!f.is_open()) {
        std::cerr << "Error: could not open " << fname << std::endl;
        exit(1);
    }
    int d;
    f.read((char*)&d, 4);
    if (f.eof()) return nullptr;
    f.seekg(0, std::ios::end);
    size_t n = f.tellg() / (4 * (d + 1));
    f.seekg(0, std::ios::beg);
    int* x = new int[n * d];
    *d_out = d;
    *n_out = n;
    for (size_t i = 0; i < n; i++) {
        int temp_d;
        f.read((char*)&temp_d, 4);
        f.read((char*)(x + i * d), d * 4);
    }
    return x;
}

// Calculate Recall@K
float calc_recall(int* I_gt, const std::vector<long>& I_pred, size_t nq, int k_gt, int k_pred) {
    int hits = 0;
    for (size_t i = 0; i < nq; i++) {
        std::set<int> gt;
        // Ground truth usually has 100 neighbors
        for (int j = 0; j < k_gt; j++) gt.insert(I_gt[i * k_gt + j]);
        
        for (int j = 0; j < k_pred; j++) {
            if (gt.count((int)I_pred[i * 10 + j])) {
                hits++;
            }
        }
    }
    return (float)hits / (nq * k_pred);
}

// Timer
double elapsed() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}

#endif