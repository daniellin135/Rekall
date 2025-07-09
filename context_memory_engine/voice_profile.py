import json, sqlite3, sys
from datetime import datetime, timezone
from pathlib import Path

import torch, torchaudio
from speechbrain.pretrained import EncoderClassifier

DB = Path("context.db")
classifier = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb")

def wav_to_embed(path: str):
    sig, sr = torchaudio.load(path)
    if sr != 16000:
        sig = torchaudio.functional.resample(sig, sr, 16000)
    with torch.no_grad():
        return classifier.encode_batch(sig).squeeze().tolist()

def save(face_id, emb):
    with sqlite3.connect(DB) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS voice_prints
                        (face_id TEXT PRIMARY KEY, embedding_json TEXT, ts TEXT)""")
        conn.execute("""INSERT OR REPLACE INTO voice_prints
                        VALUES (?,?,?)""",
                     (face_id, json.dumps(emb), datetime.now(timezone.utc).isoformat()))
        conn.commit()

if __name__ == "__main__":
    wav, fid = sys.argv[1], sys.argv[2]
    save(fid, wav_to_embed(wav))
    print("Saved voice-print for", fid)
