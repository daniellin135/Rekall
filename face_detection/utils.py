import os
import lmdb
import hnswlib
import numpy as np
import tempfile


DB_PATH = "face_db.lmdb"
IDX_PATH = "faces.idx"
DIM = 512   # Embedding size
MAX_ELEMENTS = 1000  # adjust

# open LMDB env
_env = lmdb.open(DB_PATH, map_size=1 << 30)

def _get_txn(write=False):
    return _env.begin(write=write)

_index = hnswlib.Index(space='cosine', dim=DIM)
if os.path.exists(IDX_PATH):
    _index.load_index(IDX_PATH)
else:
    _index.init_index(max_elements=MAX_ELEMENTS, ef_construction=100, M=8)
    _index.set_ef(50)

def save_index():
    _index.save_index(IDX_PATH)

# def enroll_embedding(person_id: str, emb: np.ndarray):
#     # Add a new embedding under person_id.
#     # Assign the next available integer ID in the index,
#     # then store the reverse map in LMDB
#     idx = _index.get_current_count()
#     _index.add_items(emb.reshape(1, -1), ids=[idx])
#     save_index()
#     with _get_txn(write=True) as txn:
#         txn.put(str(idx).encode(), person_id.encode())

def enroll_embedding(person_id: str, emb: np.ndarray):
    idx = _index.get_current_count()

    emb = emb.astype(np.float32).reshape(1, -1)  # Ensure float32 and 2D
    _index.add_items(emb, ids=np.array([idx], dtype=np.int64))  # Ensure correct label type

    save_index()
    with _get_txn(write=True) as txn:
        txn.put(str(idx).encode(), person_id.encode())


def query_embedding(emb: np.ndarray, k=1):
    # Returns list of tuples (person_id, distance).
    # If no entries exist yet, returns [].
    count = _index.get_current_count()
    if count == 0:
        return []
    
    k_query = min(k, count)
    _index.set_ef(k_query)
    labels, distances = _index.knn_query(emb.reshape(1, -1), k=k_query)
    # print(f"[Query] distances: {distances}, labels: {labels}")


    results = []
    with _get_txn(write=False) as txn:
        for lbl, dist in zip(labels[0], distances[0]):
            # pid = txn.get(str(int(lbl)).encode())
            key = str(lbl).encode()  # HNSW returns int64 label as int or numpy.int64
            pid = txn.get(key)
            if pid is not None:
                results.append((pid.decode(), dist))
            else:
                print(f"[WARN] No LMDB entry found for label {lbl} → treating as Unknown")
                results.append(("Unknown", dist))
    return results

def get_all_person_ids():
    # Returns a list of all distinct person_ids in the DB.
    with _get_txn(write=False) as txn:
        cursor = txn.cursor()
        return list({raw_val.decode() for _, raw_val in cursor})
    
def get_person_indices(person_id: str) -> list[int]:
    # Return the list of HNSW index IDs that map to this person_id
    # by scanning through LMDB’s key→value pairs.
    idxs: list[int] = []
    with _get_txn(write=False) as txn:
        cursor = txn.cursor()
        for raw_key, raw_val in cursor:
            if raw_val.decode() == person_id:
                idxs.append(int(raw_key.decode()))
    return idxs

def receive_user_id(user_id):
    print(user_id)

def send_user_id(user_id):
    receive_user_id(user_id)

# Pick prompt path based on environment (Pi vs local)
TEXT_PATH_PI = "/home/rekall/Desktop/text.txt"
TEXT_PATH_LOCAL = "/Users/nehanmohammed/Desktop/text.txt"

def _text_path() -> str:
    # Prefer Pi path if its directory exists, otherwise local
    if os.path.exists(os.path.dirname(TEXT_PATH_PI)):
        return TEXT_PATH_PI
    return TEXT_PATH_LOCAL

def atomic_text_write(path: str, text: str) -> None:
    dir_ = os.path.dirname(path) or "."
    os.makedirs(dir_, exist_ok=True)

    fd, tmp_path = tempfile.mkstemp(dir=dir_, prefix=".text.", suffix=".txt")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp_path, path)  # atomic on POSIX
    except Exception:
        try:
            os.remove(tmp_path)
        except Exception:
            pass
        raise

def send_enroll_prompt() -> None:
    msg = "Would you like to enroll this unknown user? Press button if YES"
    atomic_text_write(_text_path(), msg)
    print(msg)

def clear_enroll_prompt() -> None:
    atomic_text_write(_text_path(), "")

def crop_with_padding(frame, box, pad=0.35):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = (x2 - x1), (y2 - y1)

    px = int(bw * pad)
    py = int(bh * pad)

    x1p = max(0, x1 - px)
    y1p = max(0, y1 - py)
    x2p = min(w, x2 + px)
    y2p = min(h, y2 + py)

    crop = frame[y1p:y2p, x1p:x2p]
    return crop