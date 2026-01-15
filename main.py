import multiprocessing as mp
# from face_detection.loop import run_face_loop
from face_detection_server.loop import run_face_loop

if __name__ == "__main__":
    # # Before creating any mp.Event or mp.Process, set the start method:
    mp.set_start_method("spawn", force=True)
    run_face_loop()
