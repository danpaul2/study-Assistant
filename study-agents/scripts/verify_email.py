"""Stand-alone receipt check, independent of n8n AND of the backend's own poller.
   python scripts/verify_email.py <job_id>     (needs the backend DB to know token/recipient/hash)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import db, delivery  # noqa: E402

jid = sys.argv[1]
d = db.latest_delivery(jid)
if not d:
    sys.exit("no delivery recorded for this job")
res = delivery.verify_once(jid, d["token"])
print(res)
sys.exit(0 if res["verified"] else 1)
