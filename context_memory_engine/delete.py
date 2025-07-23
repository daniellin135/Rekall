# # print_context.py
# import json
# from context_engine import ContextEngine

# ce = ContextEngine()
# ctx = ce.get_context(1)          # 1 is the face_id
# print(json.dumps(ctx, indent=2, ensure_ascii=False))
# ce.close()

from context_engine import ContextEngine
db = "/Users/thiendanbalsdon/Documents/UW/capstone-1/context_memory_engine/context.db" 
ce = ContextEngine(db_path=db)

# ce.add_conversation_session(1, "This is a test conversation having multiple sentences. It should show up in recent summary.")

import json, pprint, os
pprint.pprint(ce.get_context(0))

