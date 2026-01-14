from face_detection.camera import get_camera_stream
from face_detection.detection import FaceDetector
from face_detection.recognition import FaceEmbedder
from face_detection.matcher import match_embedding, cosine_similarity, is_consistent
from face_detection.utils  import enroll_embedding, get_all_person_ids, _index, get_person_indices, send_enroll_prompt, clear_enroll_prompt, crop_with_padding
from face_detection.document_pipeline import DocumentProcessor
# from context_memory_engine.start_session import start_session
# from context_memory_engine.overlay import clear_context_to_overlay
import cv2
import multiprocessing as mp
import time
from multiprocessing.managers import BaseManager
from collections import deque
from face_detection.utils import query_embedding  # add this import (see note below)
import numpy as np  # NEW: for averaging embeddings

ACCEPT_T = 0.4   # distance <= accept
REJECT_T = 0.5   # distance >= reject (definitely unknown)
VOTE_N   = 7      # window size
VOTE_K   = 4      # needed votes to commit

import sys, tty, termios, select

class IdentitySmoother:
    def __init__(self):
        self.last_id = "Unknown"
        self.hist = deque(maxlen=VOTE_N)
        self.last_dist = None

    def update(self, emb):
        # get best match + distance
        res = query_embedding(emb, k=1)
        if not res:
            cand, dist = "Unknown", 1.0
        else:
            cand, dist = res[0]  # (person_id, distance)

        self.last_dist = dist

        # hysteresis decision: keep last_id in ambiguous band
        if dist <= ACCEPT_T and cand != "Unknown":
            decided = cand
        elif dist >= REJECT_T:
            decided = "Unknown"
        else:
            decided = self.last_id  # ambiguous → stick

        self.hist.append(decided)

        # majority vote over window
        counts = {}
        for x in self.hist:
            counts[x] = counts.get(x, 0) + 1
        best, cnt = max(counts.items(), key=lambda kv: kv[1])

        stable = best if cnt >= VOTE_K else "Unknown"
        self.last_id = stable
        return stable, dist

class KeyPoller:
    def __enter__(self):
        self.fd = sys.stdin.fileno()
        self.old = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        return self

    def __exit__(self, type, value, traceback):
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)

    def poll(self):
        dr, _, _ = select.select([sys.stdin], [], [], 0)
        if dr:
            return sys.stdin.read(1)
        return None


# class KeyManager(BaseManager): pass 
# KeyManager.register('get_key_event')
# manager = KeyManager(address=('localhost',50000), authkey=b'abc')
# manager.connect()
# key_event = manager.get_key_event()

UNKNOWN_THRESHOLD = 3  # Must be unknown for X frames in a row
PROCESS_EVERY = 3 # Process one every N frames
MISSING_THRESHOLD = 3  # Must be no face for X frames in a row
REJECT_TIMEOUT = 5.0

# Pending enrollment embedding (set when prompting unknown face)
pending_enroll_emb = None
enroll_prompt_sent = False
consecutive_unknown_count = 0
prompt_sent_time = None

def receive_enroll_response(confirm: bool):
    # From AR overlay module when user clicks 'Yes' or 'No' on enroll prompt.
    # If confirmed, enroll the previously pending embedding.
    global pending_enroll_emb, enroll_prompt_sent, consecutive_unknown_count
    if confirm and pending_enroll_emb is not None:
        # Generate next user ID
        all_ids = get_all_person_ids()
        nums = [int(pid.split('_')[1]) for pid in all_ids if pid.startswith('user_')]
        next_id = max(nums, default=-1) + 1
        name = f"user_{next_id}"
        enroll_embedding(name, pending_enroll_emb)
        print(f"[receive_enroll_response] Enrolled pending user as: {name}")
    else:
        print("[receive_enroll_response] Enrollment canceled or no pending user.")
    if enroll_prompt_sent: 
        clear_enroll_prompt()
        enroll_prompt_sent = False
    pending_enroll_emb = None
    consecutive_unknown_count = 0



def run_face_loop():
    global pending_enroll_emb, enroll_prompt_sent, consecutive_unknown_count, prompt_sent_time
    pending_emb = None
    pending_unknown = False
    frame_id = 0
    last_sent_user = None  # Track last ID sent
    missing_user_count = 0 # Counter for frames without known user
    last_faces = [] 

    # NEW: recent embedding buffer + reuse-last-embedding to reduce jitter
    recent_embeddings = deque(maxlen=20)
    last_emb = None

    # Set up face detector and embedder
    stream = get_camera_stream()
    detector = FaceDetector()
    embedder = FaceEmbedder()
    id_smoother = IdentitySmoother()
    doc_processor = DocumentProcessor()

    active_session = None
    stop_event = None

    with KeyPoller() as key_poller:
        while True:
            ret, frame = stream.read()
            if not ret:
                break

            frame_id += 1
            # Only process 1/N of the frames
            if frame_id % PROCESS_EVERY == 0:
                last_faces = detector.detect(frame)

            faces = last_faces
            if faces: 
                names_seen = []
                missing_user_count = 0 # Reset missing_user_count when any face seen

                # TODO: if no faces in frame, there could be a document?
                # Iterate through bounding boxes for faces in current frame
                for box in faces:
                    x1, y1, x2, y2 = map(int, box)
                    if x1 >= x2 or y1 >= y2:
                        continue

                    # Crop the face in the frame for embedding
                    crop = crop_with_padding(frame, [x1,y1,x2,y2], pad=0.25)
                    if crop.size == 0:
                        continue

                    # Get the embedding of the cropped face and store it in pending_emb for the option to enroll it
                    # NEW: compute embedding less often + reuse last_emb to reduce frame-to-frame noise
                    if last_emb is None or frame_id % 3 == 0:
                        emb = embedder.get_embedding(crop)
                        last_emb = emb
                    else:
                        emb = last_emb

                    recent_embeddings.append(emb)  # NEW: keep recent embs for averaging on enroll

                    # name = match_embedding(emb) # Try to match face to any saved faces
                    # print("→ Match result:", name)
                    name, dist = id_smoother.update(emb)
                    # print(f"Match result: {name} (dist={dist:.3f})")  

                    # --- ALWAYS DRAW (independent of session/enrollment logic) ---
                    if name != "Unknown":
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(frame, name, (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    else:
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                        cv2.putText(frame, "Unknown", (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    # --- END ALWAYS DRAW ---


                    # New face, start new contetx session
                    # global enroll_prompt_sent
                    if name != "Unknown" and name != last_sent_user:
                        if enroll_prompt_sent: 
                            clear_enroll_prompt()
                            enroll_prompt_sent = False

                        # Terminate existing session
                        if active_session:
                            stop_event.set()
                            active_session.join(timeout=1.0)
                            active_session = None
                            stop_event = None

                        # 2) start the new user’s session
                        # user_num = int(name.split('_')[1])
                        # stop_event = mp.Event()
                        # print(f"=== Starting session for face_id={user_num} ===")
                        # active_session = mp.Process(
                        #     target=start_session,
                        #     args=(user_num, stop_event),
                        #     daemon=True
                        # )
                        # active_session.start()
                        # last_sent_user = name
                        last_sent_user = name

                        consecutive_unknown_count = 0
                        pending_emb = None
                        pending_unknown = False

                    elif name == "Unknown" and (id_smoother.last_dist is not None and id_smoother.last_dist >= REJECT_T):
                        similarity_to_prev = cosine_similarity(emb, pending_emb) if pending_emb is not None else 0

                        if similarity_to_prev < 0.5:
                            # Completely new face, reset prev_emb
                            pending_emb = emb
                            consecutive_unknown_count = 1

                        if pending_emb is None or similarity_to_prev > 0.6:
                            consecutive_unknown_count += 1
                            pending_emb = emb

                        pending_unknown = True
                        # print("this is unkown, before thresh")

                        if consecutive_unknown_count >= UNKNOWN_THRESHOLD:
                            # print("this is unkown, over thresh")
                            pending_enroll_emb = pending_emb

                            if active_session:
                                # print("this is unkown, clearing old active session")
                                stop_event.set()
                                active_session.join(timeout=1.0)
                                active_session = None
                                stop_event = None

                            if not enroll_prompt_sent:
                                send_enroll_prompt()
                                prompt_sent_time = time.time()
                                enroll_prompt_sent = True

                            last_sent_user = None

                    else:
                        consecutive_unknown_count = 0
                        pending_emb = None
                        pending_unknown = False
                        if enroll_prompt_sent: 
                            clear_enroll_prompt()
                            enroll_prompt_sent = False

                        # Automatic new view registration
                        # If face is recognized, but the embedding is slightly different (different angles), add it to list for future identification
                        idxs = get_person_indices(name)
                        if idxs:
                            # Get the embeddings from the indices
                            ref_embs = _index.get_items(idxs)  # shape=(len(idxs), DIM)

                            # Get the saved embedding/similarity that is the closest match to the current embedding
                            sims = [cosine_similarity(emb, ref) for ref in ref_embs]
                            max_sim = max(sims)

                            # Add embedding if it's a new view of the same person, but not completely mismatched
                            if 0.65 < max_sim < 0.85 and is_consistent(emb, ref_embs):
                                enroll_embedding(name, emb)
                                # print(f"Added new angle for {name}")

            else:
                missing_user_count += 1
                if missing_user_count >= MISSING_THRESHOLD and last_sent_user:
                    if active_session:
                        stop_event.set()
                        active_session.join(timeout=1.0)
                        active_session = None
                        stop_event = None

                    last_sent_user = None
                    missing_user_count = 0


                # TODO:
                # no faces → try document pipeline
                if enroll_prompt_sent: 
                    clear_enroll_prompt()
                    enroll_prompt_sent = False

                result = doc_processor.process_document_pipeline(frame)
                if result and not result.get("llm_pending"):
                    print("OCR Text:", result["text"])
                    print("Structured events:", result["structured_events"])
                    if result.get("qa"):
                        print("Q&A:")
                        for qa in result["qa"]:
                            print(f"  Q: {qa['question']}")
                            print(f"  A: {qa['answer']} (conf {qa['confidence']})")

            cv2.imshow("Rekall View", frame)
            key = cv2.waitKey(10) & 0xFF

            # TODO: FIX THIS so that if they reject the face, we don't immediately ask to add them again since theyre still unkown
            # if enroll_prompt_sent and prompt_sent_time is not None:
            #     if time.time() - prompt_sent_time > REJECT_TIMEOUT:
            #         receive_enroll_response(False)
            #         pending_unknown = False
            #         pending_emb     = None

            # Keyboard input: q to quit, e to enroll
            if key == ord('q'):
                break
            elif key == ord('y') and pending_unknown:
                # NEW: multi-sample enrollment (average last K embeddings)
                K = 10
                if len(recent_embeddings) >= 1:
                    k_eff = min(K, len(recent_embeddings))
                    avg_emb = np.mean(np.stack(list(recent_embeddings)[-k_eff:], axis=0), axis=0)
                    avg_emb = avg_emb / (np.linalg.norm(avg_emb) + 1e-9)
                    pending_enroll_emb = avg_emb

                receive_enroll_response(True)
                pending_unknown = False
                pending_emb = None

            # # Terminal-based key input (non-blocking)
            # key = key_poller.poll()
            # if key == 'q':
            #     break
            # elif key == 'y' and pending_unknown and pending_emb is not None:
            #     receive_enroll_response(True)
            #     pending_unknown = False
            #     pending_emb = None

    if active_session:
        stop_event.set()
        active_session.join(timeout=1.0)

    # clear_context_to_overlay()

    # Clean up
    stream.release()
    cv2.destroyAllWindows()