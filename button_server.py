from multiprocessing.managers import BaseManager
from multiprocessing import Event
from pynput import keyboard

class KeyManager(BaseManager): ...
key_event = Event()

def keypress_handler(key):
    # key is a pynput Key/KeyCode object
    try:
        if key.char == 'y':
            print("[Key listener] key 'y' pressed.")
            key_event.set()
    except AttributeError:
        pass  # special keys (shift, etc.)

KeyManager.register('get_key_event', callable=lambda: key_event)

def main():
    listener = keyboard.Listener(on_press=keypress_handler)
    listener.start()  # non-blocking

    manager = KeyManager(address=('', 50000), authkey=b'abc')
    server = manager.get_server()
    print("keyboard manager running on port 50000...")
    server.serve_forever()

if __name__ == "__main__":
    main()
