cmake_minimum_required(VERSION 3.15)
project(VectorSearch_FYP)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# --- 1. FIND REQUIRED PACKAGES ---
find_package(OpenMP REQUIRED)
find_package(faiss REQUIRED)

# Force Protobuf to be compatible with gRPC
set(protobuf_MODULE_COMPATIBLE TRUE)
find_package(Protobuf CONFIG REQUIRED)
find_package(gRPC CONFIG REQUIRED)

# NEW: Find Google's Abseil library (which gRPC needs for logging)
find_package(absl REQUIRED)

# --- 2. INCLUDE DIRECTORIES ---
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

# --- 3. WORKER NODE ---
add_executable(worker_node 
    worker_node.cpp 
    vector_search.pb.cc 
    vector_search.grpc.pb.cc
)

# NEW: Explicitly link the missing Abseil logging libraries
target_link_libraries(worker_node PRIVATE 
    faiss 
    OpenMP::OpenMP_CXX 
    gRPC::grpc++ 
    protobuf::libprotobuf
    absl::log_internal_check_op
    absl::log_internal_message
)

# --- 4. COORDINATOR NODE ---
add_executable(coordinator_node 
    coordinator_node.cpp 
    vector_search.pb.cc 
    vector_search.grpc.pb.cc
)

# NEW: Explicitly link the missing Abseil logging libraries
target_link_libraries(coordinator_node PRIVATE 
    faiss 
    OpenMP::OpenMP_CXX 
    gRPC::grpc++ 
    protobuf::libprotobuf
    absl::log_internal_check_op
    absl::log_internal_message
)