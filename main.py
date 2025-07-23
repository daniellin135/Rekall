import multiprocessing as mp
from face_detection.loop import run_face_loop

# # Before creating any mp.Event or mp.Process, set the start method:
mp.set_start_method("spawn", force=True)

if __name__ == "__main__":
    run_face_loop()
