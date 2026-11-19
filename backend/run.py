"""Start the API (and the built React app, if frontend/dist exists):  python run.py"""

import os

from app import create_app

app = create_app()

if __name__ == "__main__":
    # Bound to localhost only: this is a local teaching tool, not an internet-facing service.
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=False)
