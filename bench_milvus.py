import time
import numpy as np
import struct
from pymilvus import MilvusClient

# --- CONFIGURATION ---
DB_NAME = "./milvus_benchmark.db"
COLLECTION_NAME = "sift_benchmark"
DIM = 128

# --- Helper to read fvecs/ivecs ---
def read_fvecs(filename):
    with open(filename, 'rb') as f:
        d = struct.unpack('i', f.read(4))[0]
        n = f.seek(0, 2) // (4 + 4 * d)
        f.seek(0)
        x = np.fromfile(f, dtype='int32')
        x = x.reshape(n, d + 1)
        return x[:, 1:].view('float32')

def read_ivecs(filename):
    with open(filename, 'rb') as f:
        d = struct.unpack('i', f.read(4))[0]
        n = f.seek(0, 2) // (4 + 4 * d)
        f.seek(0)
        x = np.fromfile(f, dtype='int32')
        x = x.reshape(n, d + 1)
        return x[:, 1:]

# --- 1. SETUP MILVUS ---
print(f"Initializing Milvus Lite ({DB_NAME})...")
client = MilvusClient(DB_NAME)

if client.has_collection(COLLECTION_NAME):
    client.drop_collection(COLLECTION_NAME)

# Create Collection
client.create_collection(
    collection_name=COLLECTION_NAME,
    dimension=DIM,
    metric_type="L2",
    consistency_level="Strong"
)

# --- 2. UPLOAD DATA ---
print("Loading SIFT Data from disk...")
xb = read_fvecs("sift/sift_base.fvecs")
xq = read_fvecs("sift/sift_query.fvecs")
gt = read_ivecs("sift/sift_groundtruth.ivecs")

print("Uploading 1M vectors...")
data = [
    {"id": i, "vector": xb[i]}
    for i in range(len(xb))
]

# Insert in batches
BATCH_SIZE = 10000
total = len(data)
for i in range(0, total, BATCH_SIZE):
    batch = data[i:i+BATCH_SIZE]
    client.insert(collection_name=COLLECTION_NAME, data=batch)
    if i % 100000 == 0:
        print(f"Inserted {i}/{total}...")

# --- 3. BUILD INDEX (IVF_FLAT) ---
print("Building Index (IVF_FLAT)...")
index_params = client.prepare_index_params()

# FIX: Use IVF_FLAT instead of HNSW
index_params.add_index(
    field_name="vector",
    index_type="IVF_FLAT",  # <--- CHANGED FROM HNSW
    metric_type="L2",
    params={
        "nlist": 1024       # <--- MATCHING YOUR THESIS CLUSTERS
    }
)

client.create_index(
    collection_name=COLLECTION_NAME,
    index_params=index_params
)

print("Index Built. Loading to Memory...")
client.load_collection(COLLECTION_NAME)

# --- 4. BENCHMARK ---
print("\n>>> STARTING MILVUS BENCHMARK")
k = 10
latencies = []
recall_hits = 0

# Warmup
client.search(
    collection_name=COLLECTION_NAME,
    data=[xq[0]],
    limit=k,
    search_params={"metric_type": "L2", "params": {"nprobe": 10}}
)

t_start_total = time.time()

for i in range(len(xq)):
    query = [xq[i]]
    
    t0 = time.time()
    results = client.search(
        collection_name=COLLECTION_NAME,
        data=query,
        limit=k,
        # SEARCH PARAM: nprobe=10 (Matches your settings)
        search_params={"metric_type": "L2", "params": {"nprobe": 10}} 
    )
    t1 = time.time()
    latencies.append((t1 - t0) * 1000.0)

    # Calculate Recall
    ground_truth = set(gt[i][:k])
    found_ids = [res['id'] for res in results[0]] 
    hits = len(ground_truth.intersection(found_ids))
    recall_hits += hits
    
    if i % 1000 == 0:
        print(f"Processed {i} queries...")

t_end_total = time.time()

avg_latency = np.mean(latencies)
total_recall = recall_hits / (len(xq) * k)
qps = len(xq) / (t_end_total - t_start_total)

print("========================================")
print("MILVUS LITE RESULTS (IVF_FLAT)")
print("========================================")
print(f"Recall@10:  {total_recall * 100:.2f} %")
print(f"Latency:    {avg_latency:.4f} ms/query")
print(f"QPS:        {qps:.2f}")
print("========================================")