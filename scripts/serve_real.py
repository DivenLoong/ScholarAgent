"""Launch the loopback backend with a transient, hidden API key prompt."""

import argparse
import getpass
import os

import uvicorn


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not os.environ.get("SCHOLAR_API_KEY"):
        os.environ["SCHOLAR_API_KEY"] = getpass.getpass("API key (hidden): ")
    os.environ["SCHOLAR_MODE"] = "real"
    uvicorn.run("scholaragent.api:app", host="127.0.0.1", port=args.port)
