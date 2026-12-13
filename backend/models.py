"""
NVIDIA NIM model settings, shared by every module that calls the API.

NVIDIA retires models without notice (a retired model answers 410 Gone), so
the names live here and can be overridden without a code change:

    ENGRAM_CHAT_MODEL       chat / tool-calling model
    ENGRAM_EMBEDDING_MODEL  embedding model

Nemotron models think before answering by default, which burns the token
budget and can leave the reply empty. CHAT_EXTRA_BODY turns thinking off; it
is sent with every chat request. Set ENGRAM_CHAT_THINKING=on to keep it.
"""

import os

from dotenv import load_dotenv

load_dotenv()

CHAT_MODEL: str = os.getenv("ENGRAM_CHAT_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b")
EMBEDDING_MODEL: str = os.getenv("ENGRAM_EMBEDDING_MODEL", "nvidia/nemotron-3.5-embed-1b")

CHAT_EXTRA_BODY: dict = (
    {}
    if os.getenv("ENGRAM_CHAT_THINKING", "off").lower() == "on"
    else {"chat_template_kwargs": {"enable_thinking": False}}
)
